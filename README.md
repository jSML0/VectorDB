# 📚 VectorDB RAG Assistant (Local + Cloud LLM)

A lightweight **Retrieval-Augmented Generation (RAG)** application that allows you to query your own documents using either:

- 🧠 **Local LLM (Ollama)** — fully offline
- ☁️ **Cloud LLM (OpenAI)** — higher accuracy

The system automatically routes queries between:

- 💬 General LLM responses
- 📄 Document-based (RAG) answers using FAISS vector search

---

# 🚀 Features

- ✅ Local LLM support via Ollama (`llama3`, `mistral`, etc.)
- ✅ Cloud LLM support via OpenAI
- ✅ Local embeddings (Ollama) or cloud embeddings
- ✅ FAISS vector database for fast retrieval
- ✅ Automatic document ingestion (PDF + TXT)
- ✅ Hybrid query routing (RAG vs normal LLM)
- ✅ Hallucination control (no fallback for missing data)
- ✅ Debug mode with retrieval scores

---

# 🧠 Architecture

```
User Query
    ↓
Query Router (Hybrid: Rules + LLM)
    ↓
 ┌───────────────┬───────────────┐
 │               │               │
 ▼               ▼               ▼
LLM only      RAG Pipeline     No Answer
              (FAISS + LLM)
```

---

# 📂 Project Structure

```
VectorDB/
│
├── app.py                # Main application
├── requirements.txt     # Dependencies
├── .env                 # Configuration
│
├── documents/           # Your PDF/TXT files
│   ├── file1.pdf
│   ├── file2.pdf
│
└── faiss_index/         # Auto-generated vector DB
```

---

# ⚙️ Setup

## 1️⃣ Create Virtual Environment

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash)
# OR
.venv\Scripts\activate          # PowerShell
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3️⃣ Install Ollama (for local mode)

Download and install:

👉 https://ollama.com

Then pull required models:

```bash
ollama pull llama3.2:1b
ollama pull all-minilm
```

---

## 4️⃣ Configure `.env`

### 🔹 Local Mode (Fully Offline)

```env
MODEL_MODE=local

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CHAT_MODEL=llama3.2:1b
OLLAMA_EMBED_MODEL=all-minilm
```

---

### 🔹 Cloud Mode (OpenAI)

```env
MODEL_MODE=cloud

OPENAI_API_KEY=your_api_key
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBED_MODEL=text-embedding-3-small
```

---

## 5️⃣ Add Documents

Place your files in:

```
documents/
```

Supported:

- `.pdf`
- `.txt`

---

## 6️⃣ Run the App

```bash
python app.py
```

---

# 💬 Example Usage

### General Chat (LLM)

```
You: tell me a joke
Assistant: Why did the computer go to therapy...
```

---

### Document Query (RAG)

```
You: summarize the charnel ground contemplation
Assistant: (Answer based on PDF content)
```

---

### Database-specific Query

```
You: tell me about Julian Tan from your database
Assistant: (Answer grounded from your document)
```

---

# 🔍 How It Works

## 1. Document Processing

- PDFs are split into chunks
- Each chunk is embedded into vectors

## 2. Vector Storage

- Stored locally using FAISS

## 3. Query Routing

Hybrid approach:

- Rule-based (keywords)
- LLM-based classification

## 4. Retrieval

Top-K chunks retrieved using vector similarity

## 5. Answer Generation

- RAG → grounded answers
- LLM → general knowledge

---

# ⚠️ Important Notes

## 🧠 Embedding Consistency

If you change embedding model:

👉 DELETE `faiss_index/`

```bash
rm -rf faiss_index
```

---

## 💾 Memory Limits (Local Mode)

Large models may fail:

```
Error: requires more system memory
```

👉 Use smaller models:

- `llama3.2:1b` ✅
- `qwen2.5:1.5b` ✅
- `mistral` ❌ (heavy)

---

## 🎯 Retrieval Tuning

FAISS returns **distance**, not similarity:

| Score | Meaning       |
| ----- | ------------- |
| Low   | more relevant |
| High  | less relevant |

Typical threshold:

```python
SCORE_THRESHOLD = 2.0
```

---

# 🛠️ Troubleshooting

## ❌ No module found

```bash
pip install -r requirements.txt
```

---

## ❌ Ollama not responding

```bash
ollama serve
```

---

## ❌ Wrong answers / hallucination

- Ensure RAG is triggered
- Check retrieval debug output
- Improve routing logic

---

# 🚀 Future Improvements

- [ ] Streamlit / Web UI
- [ ] Hybrid search (keyword + vector)
- [ ] Multi-document comparison
- [ ] Answer citations
- [ ] Conversation memory

---

# 📖 Tech Stack

- Python
- LangChain
- FAISS
- Ollama
- OpenAI API
- PyPDF

---

# 👨‍💻 Author

Built as a learning project for:

- RAG systems
- Local LLM deployment
- AI-assisted document search

---

# ⭐ License

MIT License (or your preferred license)
