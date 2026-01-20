"""
Vector Store module - FAISS vector database operations.
"""

from typing import Optional, List
import os

from backend.core.embeddings import get_embeddings
from backend.config.settings import VECTOR_DB_DIR


def get_vector_store(index_path: Optional[str] = None, embeddings=None):
    """
    Load an existing FAISS vector store.
    
    Args:
        index_path: Path to FAISS index directory
        embeddings: Embedding model to use. If None, creates FastEmbed.
    
    Returns:
        FAISS vector store instance, or None if index doesn't exist.
    
    Example:
        >>> store = get_vector_store("./vector_db/faiss_index")
        >>> results = store.similarity_search("query", k=5)
    """
    from langchain_community.vectorstores import FAISS
    
    if embeddings is None:
        embeddings = get_embeddings()
    
    path = index_path or os.path.join(VECTOR_DB_DIR, "faiss_index")
    
    if os.path.exists(path):
        return FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        return None


def create_vector_store(
    documents: List,
    save_path: Optional[str] = None,
    embeddings=None
):
    """
    Create a FAISS index from documents.
    
    Args:
        documents: List of LangChain Document objects
        save_path: Path to save the index (optional)
        embeddings: Embedding model to use
    
    Returns:
        FAISS vector store instance
    """
    from langchain_community.vectorstores import FAISS
    
    if embeddings is None:
        embeddings = get_embeddings()
    
    faiss_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )
    
    if save_path:
        faiss_store.save_local(save_path)
        print(f"✓ FAISS index saved to: {save_path}")
    
    return faiss_store


def add_documents_to_store(
    vector_store,
    documents: List,
    save_path: Optional[str] = None
):
    """
    Add documents to an existing FAISS store.
    
    Args:
        vector_store: Existing FAISS vector store
        documents: List of LangChain Document objects to add
        save_path: Path to save the updated index
    
    Returns:
        Updated FAISS vector store
    """
    vector_store.add_documents(documents)
    
    if save_path:
        vector_store.save_local(save_path)
        print(f"✓ Updated FAISS index saved to: {save_path}")
    
    return vector_store
