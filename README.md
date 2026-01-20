# RAG AI Application

A modular Retrieval-Augmented Generation (RAG) application using Google Gemini 2.0 Flash and FAISS vector store. Features a Streamlit frontend for interactive Q&A.

## Features

- 🚀 **Gemini 2.0 Flash** for intelligent responses
- 📄 **PDF ingestion** with automatic metadata extraction
- 🔍 **FAISS vector search** for fast similarity matching
- 🏗️ **Modular backend** with clean separation of concerns
- 🎨 **Streamlit frontend** for interactive Q&A
- ⚙️ **Environment-based configuration** for secure API key management

## Project Structure

```
RAG-Application/
├── backend/                   # Backend module
│   ├── __init__.py           # Package exports
│   ├── config/               # Configuration
│   │   ├── __init__.py
│   │   └── settings.py       # Centralized settings
│   ├── core/                 # Core abstractions
│   │   ├── __init__.py
│   │   ├── embeddings.py     # FastEmbed embeddings
│   │   ├── llm.py            # Gemini LLM
│   │   ├── vector_store.py   # FAISS operations
│   │   ├── document_processor.py  # PDF processing
│   │   └── chain_builder.py  # RAG chain construction
│   ├── utils/                # Utility functions
│   │   ├── __init__.py
│   │   └── helpers.py
│   ├── ingestion/            # Document ingestion
│   │   ├── ingest.py         # Single PDF
│   │   └── ingest_multi.py   # Multiple PDFs
│   ├── rag_chain/            # CLI RAG interface
│   │   └── ask.py
│   └── search/               # Search utilities
│       └── faiss_compare.py
├── frontend/                  # Streamlit frontend
│   ├── __init__.py
│   ├── app.py                # Main Streamlit app
│   ├── components/           # Reusable UI components
│   └── pages/                # Multi-page app pages
├── data/                      # PDF documents
├── vector_db/                 # FAISS index storage
├── .env.example              # Environment variable template
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

Copy the example environment file and add your API key:

```bash
cp .env.example .env
```

Edit `.env` and set your Gemini API key:

```
GEMINI_API_KEY=your_api_key_here
```

### 3. Add your PDF documents

Place your PDF files in the `data/` folder.

### 4. Ingest documents

```bash
# From project root
python -m backend.ingestion.ingest
```

Or for multiple PDFs:

```bash
python -m backend.ingestion.ingest_multi
```

### 5. Run the Application

**Option A: Streamlit Frontend (Recommended)**

```bash
streamlit run frontend/app.py
```

**Option B: CLI Interface**

```bash
python -m backend.rag_chain.ask
```

## How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   PDF       │────▶│  Chunking &  │────▶│   FAISS     │
│   Files     │     │  Embedding   │     │  Index      │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Answer    │◀────│   Gemini     │◀────│  Retrieval  │
│             │     │   2.0 Flash  │     │   (Top K)   │
└─────────────┘     └──────────────┘     └─────────────┘
```

1. **Ingestion**: PDFs are split into chunks, enriched with metadata, and embedded into FAISS.
2. **Retrieval**: At query time, the most relevant chunks are found using vector similarity.
3. **Generation**: Retrieved chunks are passed as context to Gemini 2.0 Flash.

## Usage Examples

### Using the Backend Directly

```python
from backend import get_llm, get_vector_store, build_retrieval_chain, process_pdf

# Ingest a document
chunks = process_pdf("document.pdf")
from backend.core.vector_store import create_vector_store
create_vector_store(chunks, save_path="vector_db/faiss_index")

# Query
llm = get_llm()
vector_store = get_vector_store()
chain, _ = build_retrieval_chain(vector_store, llm)

result = chain.invoke({"input": "What is machine learning?"})
print(result["answer"])
```

## Configuration

All settings can be configured via environment variables or the `.env` file:

| Variable           | Default                 | Description                     |
| ------------------ | ----------------------- | ------------------------------- |
| `GEMINI_API_KEY`   | -                       | Your Google Gemini API key      |
| `DEFAULT_MODEL`    | `gemini-2.0-flash`      | Gemini model to use             |
| `CHUNK_SIZE`       | `1024`                  | Document chunk size             |
| `CHUNK_OVERLAP`    | `100`                   | Overlap between chunks          |
| `DEFAULT_SEARCH_K` | `5`                     | Number of documents to retrieve |
| `FAISS_INDEX_PATH` | `vector_db/faiss_index` | FAISS index location            |

## Requirements

- Python 3.9+
- Google Gemini API key

## References

- [LangChain](https://python.langchain.com/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Google Gemini](https://ai.google.dev/)
- [Streamlit](https://streamlit.io/)

---

Built with ❤️ using Gemini 2.0 Flash and FAISS.
