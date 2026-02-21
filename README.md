# DocuMind-RAG

Multi-Document Retrieval-Augmented Generation (RAG) System with Cross-Encoder Reranking.

## 🚀 Overview

DocuMind-RAG is a multi-document semantic search system that combines:

- ChromaDB vector search
- Sentence-Transformers (all-MiniLM-L6-v2) embeddings
- Cross-Encoder reranking (MS MARCO MiniLM)
- Strict grounding prompt strategy
- Streamlit UI

The system retrieves relevant document chunks, reranks them using a cross-encoder for higher precision, and generates grounded answers using a local LLM (Ollama).

---

## 🧠 Architecture

1. **Ingestion**
   - PDF loading
   - Text normalization
   - Recursive chunking
   - Vector embedding
   - ChromaDB storage

2. **Retrieval**
   - Similarity search (top-k)
   - Cross-encoder reranking
   - Deduplication

3. **Generation**
   - Strict grounding prompt
   - Temperature-controlled inference
   - No external knowledge allowed

---

## 🛠 Tech Stack

- Python
- Streamlit
- ChromaDB
- SentenceTransformers
- CrossEncoder (MS MARCO)
- Ollama (Llama 3.2)

---

## 🔎 Key Features

- Multi-PDF ingestion
- Cross-encoder reranking for improved retrieval precision
- Strict hallucination control
- Modular architecture (ingestion / retriever / generator separation)
- Clean session-based lifecycle

---

## 📦 Installation

```bash
git clone <your-repo-url>
cd documind-rag
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
streamlit run app.py