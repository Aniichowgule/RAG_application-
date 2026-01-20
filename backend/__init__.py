# Backend module - Contains all RAG application logic

from backend.core import (
    get_embeddings,
    get_llm,
    get_vector_store,
    create_vector_store,
    build_retrieval_chain,
    get_default_prompt,
    process_pdf,
    load_pdf,
    split_documents,
    extract_section_heading,
    enrich_metadata
)

from backend.config.settings import (
    GEMINI_API_KEY,
    DEFAULT_MODEL,
    FAISS_INDEX_PATH
)

__all__ = [
    # Core functions
    'get_embeddings',
    'get_llm', 
    'get_vector_store',
    'create_vector_store',
    'build_retrieval_chain',
    'get_default_prompt',
    'process_pdf',
    'load_pdf',
    'split_documents',
    'extract_section_heading',
    'enrich_metadata',
    # Config
    'GEMINI_API_KEY',
    'DEFAULT_MODEL',
    'FAISS_INDEX_PATH'
]
