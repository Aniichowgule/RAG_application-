"""
FAISS Search Utility - Test and debug FAISS search functionality.
"""

import sys
import os
import time

from backend.core.document_processor import process_pdf
from backend.core.vector_store import get_vector_store, create_vector_store
from backend.utils.helpers import print_search_results
from backend.config.settings import FAISS_INDEX_PATH


def ingest_to_faiss(pdf_path: str, index_path: str):
    """
    Ingest a PDF into a FAISS index.
    
    Args:
        pdf_path: Path to PDF file
        index_path: Path to save FAISS index
    """
    print(f"\nIngesting {pdf_path} to FAISS...")
    
    # Process PDF
    chunks = process_pdf(pdf_path)
    
    # Create FAISS index
    start = time.time()
    create_vector_store(chunks, save_path=index_path)
    end = time.time()
    
    print(f"FAISS index created in {end - start:.2f} seconds")
    print(f"Saved to: {index_path}")


def search_faiss(query: str, index_path: str, k: int = 3):
    """
    Search FAISS vector store.
    
    Args:
        query: Search query
        index_path: Path to FAISS index
        k: Number of results to return
    """
    # Load vector store
    vector_store = get_vector_store(index_path=index_path)
    
    if vector_store is None:
        print(f"FAISS index not found at: {index_path}")
        return
    
    # Perform search with timing
    start = time.time()
    results = vector_store.similarity_search(query, k=k)
    end = time.time()
    
    print(f"\nFAISS search time: {end - start:.4f} seconds")
    print_search_results(results)


def main():
    """Interactive search mode."""
    print("\n" + "="*60)
    print("FAISS Search Utility")
    print("="*60)
    
    # Default paths
    default_pdf = "data/Introduction_To_AI.pdf"
    default_index = FAISS_INDEX_PATH
    
    index_path = input(f"FAISS index path (default: {default_index}): ").strip()
    if not index_path:
        index_path = default_index
    
    # Create index if it doesn't exist
    if not os.path.exists(index_path):
        print(f"\nIndex not found at {index_path}")
        pdf_path = input(f"PDF to ingest (default: {default_pdf}): ").strip()
        if not pdf_path:
            pdf_path = default_pdf
        
        if os.path.exists(pdf_path):
            ingest_to_faiss(pdf_path, index_path)
        else:
            print(f"PDF not found: {pdf_path}")
            return
    
    print(f"\nSearching in index: {index_path}")
    print("Type 'exit' to quit\n")
    
    while True:
        query = input("Enter search query: ").strip()
        
        if query.lower() == "exit":
            break
        
        if not query:
            continue
        
        search_faiss(query, index_path)


if __name__ == "__main__":
    main()