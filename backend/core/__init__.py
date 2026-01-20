# Core module - Contains all shared abstractions and utilities

from backend.core.embeddings import get_embeddings
from backend.core.llm import get_llm
from backend.core.vector_store import (
    get_vector_store,
    create_vector_store,
    add_documents_to_store
)
from backend.core.document_processor import (
    load_pdf,
    split_documents,
    extract_section_heading,
    enrich_metadata,
    process_pdf
)
from backend.core.chain_builder import (
    build_retrieval_chain,
    get_default_prompt,
    create_custom_prompt
)

__all__ = [
    'get_embeddings',
    'get_llm',
    'get_vector_store',
    'create_vector_store',
    'add_documents_to_store',
    'load_pdf',
    'split_documents',
    'extract_section_heading',
    'enrich_metadata',
    'process_pdf',
    'build_retrieval_chain',
    'get_default_prompt',
    'create_custom_prompt'
]
