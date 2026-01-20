"""
PDF Ingestion Script - Ingest a single PDF into FAISS vector store.
"""

import sys
import os

from backend.core.document_processor import process_pdf
from backend.core.vector_store import create_vector_store, get_vector_store, add_documents_to_store
from backend.config.settings import FAISS_INDEX_PATH


def ingest_pdf(
    pdf_path: str,
    index_path: str = None,
    append: bool = False
):
    """
    Ingest a single PDF file into FAISS vector store.
    
    Args:
        pdf_path: Path to the PDF file
        index_path: Path to save FAISS index
        append: If True, add to existing index instead of recreating
    """
    path = index_path or FAISS_INDEX_PATH
    
    print(f"\n{'='*60}")
    print(f"Ingesting: {pdf_path}")
    print(f"FAISS Index: {path}")
    print(f"Mode: {'Append' if append else 'Create New'}")
    print('='*60)
    
    # Process the PDF (load, split, enrich metadata)
    chunks = process_pdf(pdf_path)
    
    # Print sample metadata for verification
    if chunks:
        print(f"\nSample metadata from first chunk:")
        for key, value in chunks[0].metadata.items():
            print(f"  {key}: {value}")
    
    # Store in FAISS
    print(f"\nStoring {len(chunks)} chunks in FAISS...")
    
    if append:
        # Try to load existing index and add to it
        existing_store = get_vector_store(path)
        if existing_store:
            add_documents_to_store(existing_store, chunks, save_path=path)
        else:
            print("No existing index found, creating new one...")
            create_vector_store(chunks, save_path=path)
    else:
        create_vector_store(chunks, save_path=path)
    
    print("\n✓ Ingestion complete!")
    print(f"  FAISS index is ready at: {path}")


if __name__ == "__main__":
    # Default paths - adjust as needed
    default_pdf = "data/Introduction_To_AI.pdf"
    
    # Allow command-line arguments
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else default_pdf
    
    ingest_pdf(pdf_path=pdf_path)