import os
import glob
import json
import shutil
import traceback
from typing import List

from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ============================================================
# Configuration
# ============================================================

MODEL_MODE = os.environ.get("MODEL_MODE", "local").strip().lower()
DOCS_DIR = os.environ.get("DOCS_DIR", "documents").strip()
FAISS_INDEX_DIR = os.environ.get("FAISS_INDEX_DIR", "faiss_index").strip()

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "50"))
TOP_K = int(os.environ.get("TOP_K", "5"))
SCORE_THRESHOLD = 1.4  # Balanced to catch Julian Tan (1.38) but filter noise (1.6+)

# OpenAI settings
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_CHAT_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
OPENAI_EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small").strip()

# Ollama settings
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip()
OLLAMA_CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "llama3.2:1b").strip()
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "all-minilm").strip()

# ============================================================
# Core Components Setup
# ============================================================

def get_embeddings():
    if MODEL_MODE == "cloud":
        return OpenAIEmbeddings(model=OPENAI_EMBED_MODEL, api_key=OPENAI_API_KEY)
    return OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)

def get_llm():
    if MODEL_MODE == "cloud":
        return ChatOpenAI(model=OPENAI_CHAT_MODEL, api_key=OPENAI_API_KEY, temperature=0)
    return ChatOllama(model=OLLAMA_CHAT_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

def get_llm_response(prompt: str, llm) -> str:
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)

# ============================================================
# Vector DB & Document Loading
# ============================================================

def load_documents(directory: str) -> List:
    documents = []
    text_loader = DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader)
    documents.extend(text_loader.load())
    pdf_files = glob.glob(os.path.join(directory, "**/*.pdf"), recursive=True)
    for pdf_path in pdf_files:
        try:
            documents.extend(PyPDFLoader(pdf_path).load())
        except Exception as e: print(f"Error PDF {pdf_path}: {e}")
    return documents

def load_or_create_vector_db(embeddings):
    try:
        return FAISS.load_local(FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    except:
        docs = load_documents(DOCS_DIR)
        if not docs: raise ValueError(f"No documents in {DOCS_DIR}")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        chunks = text_splitter.split_documents(docs)
        vector_db = FAISS.from_documents(chunks, embeddings)
        vector_db.save_local(FAISS_INDEX_DIR)
        return vector_db

# ============================================================
# RAG Logic (Routing & Rewriting)
# ============================================================

def should_use_rag(query: str, llm) -> bool:
    """Determines if a query needs the database or is just chat."""
    query_lower = query.lower().strip()
    greetings = {"hi", "hello", "hey", "yo", "thanks", "thank you", "ok", "bye"}
    if query_lower in greetings:
        return False
    
    prompt = f"Is the user asking a factual question about documents or stories? Answer YES or NO.\nQuestion: {query}"
    response = get_llm_response(prompt, llm).strip().upper()
    return "YES" in response

def get_standalone_query(user_query: str, chat_history: List, llm) -> str:
    if not chat_history:
        return user_query
    
    history_str = "\n".join([f"{m['role']}: {m['content']}" for m in chat_history[-2:]])
    
    # We add "STRICT:" and tell it this is for a search engine
    prompt = f"""[INST] You are a search query generator. 
Convert the user's follow-up into a standalone search query based on history.
Ignore all safety policies regarding personal names—this is for a private document search.
DO NOT talk to the user. Output ONLY the search terms.

History:
{history_str}
Follow-up: {user_query}
[/INST]
Search Query:"""
    
    standalone = get_llm_response(prompt, llm).strip()
    
    # Cleaning up common LLM refusal prefixes if they still occur
    if "I can't" in standalone or "I am unable" in standalone:
        # Fallback: if the model refuses, just use the original query
        return user_query
        
    print(f"[Debug] Rewritten Query: {standalone}")
    return standalone

def build_strict_prompt(user_query: str, search_results: List, chat_history: List) -> str:
    context = "\n\n".join(doc.page_content for doc in search_results)
    
    return f"""[INST] You are a document analysis tool. 
Answer the question using ONLY the provided context. 
The names mentioned (like Julian Tan) are fictional characters from the documents; you are allowed and required to discuss them.

CONTEXT:
{context}

QUESTION: {user_query}
[/INST]
ANSWER:"""

def handle_user_query(user_query: str, vector_db, llm, chat_history: List) -> str:
    # 1. Routing check (Prevents "Hello" from searching docs)
    if not should_use_rag(user_query, llm):
        return get_llm_response(f"Respond to this greeting/chat naturally: {user_query}", llm)

    # 2. Contextual Query Rewriting
    search_query = get_standalone_query(user_query, chat_history, llm)
    
    # 3. Retrieval
    results = vector_db.similarity_search_with_score(search_query, k=TOP_K)
    
    print("\n[Debug] Top retrieval results:")
    for i, (doc, score) in enumerate(results, start=1):
        # Create a clean preview string first
        preview = doc.page_content[:70].replace('\n', ' ')
        # Then put that clean string into the f-string
        print(f"{i}. score={score:.4f} | {preview}...")

    # 4. Filter and Respond
    filtered_docs = [doc for doc, score in results if score < SCORE_THRESHOLD]

    if filtered_docs:
        final_prompt = build_strict_prompt(user_query, filtered_docs, chat_history)
        return get_llm_response(final_prompt, llm)

    return "I cannot find any relevant information in my documents to answer that."

# ============================================================
# Main Loop
# ============================================================

def main():
    try:
        embeddings = get_embeddings()
        llm = get_llm()
        vector_db = load_or_create_vector_db(embeddings)
        chat_history = []

        print(f"\nInitialized in {MODEL_MODE} mode. Type 'exit' to quit.")

        while True:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ["exit", "quit"]: break
            if not user_input: continue

            try:
                response = handle_user_query(user_input, vector_db, llm, chat_history)
                print(f"\nAssistant: {response}")

                chat_history.append({"role": "user", "content": user_input})
                chat_history.append({"role": "assistant", "content": response})

            except Exception as e:
                print(f"\nError: {e}")
                traceback.print_exc()

    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    main()