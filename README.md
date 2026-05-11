<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=28&duration=3000&pause=1000&color=A78BFA&center=true&vCenter=true&width=600&lines=PDF+Q%26A+Bot+%F0%9F%93%9A;RAG+%2B+FAISS+%2B+LangChain;Ask+Anything+from+your+PDFs+%E2%9C%A8" alt="Typing SVG" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-RAG_Pipeline-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-00A67E?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-LLaMA_3.3_Free-6E40C9?style=for-the-badge&logoColor=white)](https://openrouter.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

<br/>

> **Upload any PDF → Ask questions in natural language → Get cited, accurate answers**
> powered by RAG (Retrieval-Augmented Generation) with FAISS vector search and LLaMA 3.3 70B (free).

<br/>

[🚀 Quick Start](#-quick-start) • [🧠 How It Works](#-how-it-works) • [📂 Project Structure](#-project-structure) • [📊 Demo](#-demo) • [🛠️ Tech Stack](#️-tech-stack)

</div>

---

## ✨ What Is This?

**PDF Q&A Bot** is a production-ready **RAG (Retrieval-Augmented Generation)** application that lets you have a conversation with any PDF document. Upload one or multiple PDFs, and ask questions in plain English — the bot retrieves the most relevant passages from your documents and generates a grounded, cited answer.

**Zero hallucinations** — the LLM only answers from what's in your documents.

---

## 🧠 How It Works

### RAG Pipeline Architecture

```mermaid
flowchart TD
    classDef inputNode  fill:#1e1b4b,stroke:#a78bfa,color:#c4b5fd,stroke-width:2px
    classDef procNode   fill:#052e16,stroke:#34d399,color:#a7f3d0,stroke-width:2px
    classDef storeNode  fill:#1e3a5f,stroke:#60a5fa,color:#bfdbfe,stroke-width:2px
    classDef llmNode    fill:#2d1b4e,stroke:#c084fc,color:#e9d5ff,stroke-width:2px
    classDef outNode    fill:#14532d,stroke:#4ade80,color:#bbf7d0,stroke-width:3px
    classDef toolNode   fill:#0c1821,stroke:#60a5fa,color:#93c5fd,stroke-width:1px,stroke-dasharray:5 5

    PDF[/"📄 PDF Files\n(one or many)"/]:::inputNode

    subgraph ING["📥  INGESTION — On Upload"]
        L["📖 PyPDF Loader\nLoads pages + metadata"]:::procNode
        C["✂️ RecursiveCharacterTextSplitter\nchunk_size=1000 · overlap=200"]:::procNode
        E["🤗 MiniLM-L6-v2 Embeddings\nHuggingFace · runs locally · free"]:::procNode
        F[("🗄️ FAISS\nVector Index\nlocal · in-memory")]:::storeNode
        L --> C --> E --> F
    end

    subgraph QA["💬  QUERY — On Question"]
        Q[/"❓ User Question"/]:::inputNode
        HR["🔄 History-Aware Retriever\nrephrases follow-ups\nusing chat history"]:::procNode
        R["🔍 Similarity Search\nTop-4 relevant chunks"]:::procNode
        LLM["🧠 LLaMA 3.3-70B (free)\nvia OpenRouter API"]:::llmNode
        ANS[/"✅ Answer + Source Citations"/]:::outNode
        Q --> HR --> R --> LLM --> ANS
    end

    PDF --> L
    F -->|retrieve chunks| R
    ANS -->|stored in| MEM["💬 Chat Memory\nconversation history"]:::toolNode
    MEM --> HR

    style ING fill:#0f172a,stroke:#334155,color:#e2e8f0
    style QA  fill:#0f172a,stroke:#334155,color:#e2e8f0
```

### Step-by-Step Flow

| Step | What Happens |
|---|---|
| **1. Upload** | User uploads one or more PDF files via the Streamlit sidebar |
| **2. Load** | `PyPDFLoader` extracts text from each page with metadata (filename, page number) |
| **3. Chunk** | Text split into 1000-char chunks with 200-char overlap to preserve context |
| **4. Embed** | Each chunk converted to a 384-dim vector using `all-MiniLM-L6-v2` (runs locally, free) |
| **5. Index** | All vectors stored in a **FAISS** index for millisecond similarity search |
| **6. Ask** | User types a question — history-aware retriever reformulates it as a standalone query |
| **7. Retrieve** | Top-4 most similar chunks fetched from FAISS |
| **8. Generate** | LLaMA 3.3-70B receives chunks + question → generates a grounded answer |
| **9. Cite** | Sources (filename + page) returned alongside the answer |

---

## 📂 Project Structure

```
rag-pdf-qa-bot/
│
├── app.py                         # 🖥️  Streamlit UI — entry point
│
├── rag/                           # 🧠  Core RAG pipeline
│   ├── __init__.py
│   ├── document_processor.py      #     PDF loading + text chunking
│   ├── vector_store.py            #     FAISS index + HuggingFace embeddings
│   └── chain.py                   #     LangChain RAG chain + chat memory
│
├── data/
│   └── generate_sample_pdf.py     # 📄  Run once to create a sample PDF
│
├── .env.example                   # 🔑  API key template
├── .gitignore
└── requirements.txt
```

---

## 🚀 Quick Start

### Prerequisites
- Python **3.10+**
- A free [OpenRouter API Key](https://openrouter.ai/keys)

### Step 1 — Clone

```bash
git clone https://github.com/ShreyashPatil530/rag-pdf-qa-bot.git
cd rag-pdf-qa-bot
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Add API Key

```bash
cp .env.example .env
```

Edit `.env`:
```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

> **Free!** The app uses `meta-llama/llama-3.3-70b-instruct:free` via OpenRouter — no credit card needed.

### Step 4 — Generate Sample PDF *(optional)*

```bash
python data/generate_sample_pdf.py
```

This creates `data/sample_ai_overview.pdf` — a 3-page AI reference document to test with.

### Step 5 — Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Demo

### What You Can Ask

Upload the sample PDF (`sample_ai_overview.pdf`) and try:

```
"What is RAG and how does it work?"
"Which vector databases are mentioned?"
"What does the document say about AI ethics?"
"Who invented the Transformer architecture?"
"Compare FAISS vs Pinecone based on the document"
```

### Terminal Output on Processing

```
✅ Loaded 3 pages from: sample_ai_overview.pdf
✂️  Split into 42 chunks (chunk_size=1000, overlap=200)
🔢  Embedding 42 chunks with MiniLM-L6-v2...
🗄️  FAISS index built — 42 vectors (384-dim)
✅  Ready to answer questions!
```

### Sample Answer

```
Q: What is FAISS?

A: FAISS (Facebook AI Similarity Search) is an open-source vector database
   developed by Meta. It stores and indexes embeddings — dense numerical
   representations of text — enabling fast semantic similarity search.
   It is ideal for prototyping RAG applications as it runs entirely locally.

📎 Sources:
   📄 sample_ai_overview.pdf · Page 2
```

---

## 🛠️ Tech Stack

<div align="center">

| Technology | Role | Notes |
|:---:|:---:|:---:|
| ![LangChain](https://img.shields.io/badge/-LangChain-1C3C3C?style=flat&logo=chainlink&logoColor=white) | RAG orchestration | `create_retrieval_chain` + `create_history_aware_retriever` |
| ![FAISS](https://img.shields.io/badge/-FAISS-00A67E?style=flat&logo=meta&logoColor=white) | Vector database | Local, in-memory, no API needed |
| ![HuggingFace](https://img.shields.io/badge/-MiniLM--L6--v2-FFD21E?style=flat&logo=huggingface&logoColor=black) | Embeddings | 384-dim, runs locally, completely free |
| ![OpenRouter](https://img.shields.io/badge/-LLaMA%203.3%2070B-6E40C9?style=flat&logoColor=white) | LLM | Free tier via OpenRouter |
| ![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white) | Web UI | Dark theme, chat bubbles, source citations |
| ![pypdf](https://img.shields.io/badge/-PyPDF-3776AB?style=flat&logo=python&logoColor=white) | PDF parsing | Extracts text + page metadata |

</div>

---

## 💡 Key Features

- **Multi-PDF support** — upload and query multiple documents simultaneously
- **Cited answers** — every response shows which file and page it came from
- **Conversation memory** — follow-up questions understand prior context
- **History-aware retrieval** — reformulates follow-ups into standalone queries before searching
- **100% free** — MiniLM embeddings run locally, LLaMA 3.3 70B is free via OpenRouter
- **Modern dark UI** — gradient chat bubbles, source chips, metric cards

---

## 📈 Future Enhancements

- [ ] **Persistent FAISS index** — save/load vector store to disk between sessions
- [ ] **Multi-format support** — Word (.docx), PowerPoint (.pptx), plain text
- [ ] **Hybrid search** — combine semantic + keyword (BM25) retrieval
- [ ] **Re-ranking** — Cohere or cross-encoder re-ranking for better precision
- [ ] **Export chat** — download conversation as PDF or Markdown

---

<div align="center">

**Built with ❤️ using [LangChain](https://langchain.com) · [FAISS](https://github.com/facebookresearch/faiss) · [OpenRouter](https://openrouter.ai)**

⭐ If this project helped you, please give it a star!

[![GitHub stars](https://img.shields.io/github/stars/ShreyashPatil530/rag-pdf-qa-bot?style=social)](https://github.com/ShreyashPatil530/rag-pdf-qa-bot)

---

### 👨‍💻 Author

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=16&duration=3000&pause=1000&color=A78BFA&center=true&vCenter=true&width=400&lines=Shreyash+Patil;AI+%26+ML+Developer;LangChain+%7C+RAG+%7C+LLM+Agents" alt="Author" />

[![Portfolio](https://img.shields.io/badge/Portfolio-shreyash--orpin.vercel.app-6E40C9?style=for-the-badge&logo=vercel&logoColor=white)](https://shreyash-orpin.vercel.app/)
[![GitHub](https://img.shields.io/badge/GitHub-ShreyashPatil530-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/ShreyashPatil530)

</div>
