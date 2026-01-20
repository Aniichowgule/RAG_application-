"""
Multi-PDF Ingestion Script - Ingest all PDFs from a folder into FAISS.
"""

import sys
import os

from backend.core.document_processor import process_pdf
from backend.core.vector_store import create_vector_store
from backend.config.settings import FAISS_INDEX_PATH, DATA_DIR


def ingest_folder(
    folder_path: str = None,
    index_path: str = None,
    project_name: str = "Training"
):
    """
    Ingest all PDF files from a folder into FAISS vector store.
    
    Args:
        folder_path: Path to folder containing PDFs
        index_path: Path to save FAISS index
        project_name: Project name to add to metadata
    """
    folder = folder_path or DATA_DIR
    path = index_path or FAISS_INDEX_PATH
    
    print(f"\n{'='*60}")
    print(f"Ingesting PDFs from: {folder}")
    print(f"FAISS Index: {path}")
    print('='*60)
    
    # Find all PDF files
    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        return
    
    pdf_files = [f for f in os.listdir(folder) if f.endswith('.pdf')]
    
    if not pdf_files:
        print("No PDF files found in the specified folder.")
        return
    
    print(f"\nFound {len(pdf_files)} PDF file(s):")
    for pdf in pdf_files:
        print(f"  • {pdf}")
    
    # Process all PDFs
    all_chunks = []
    for filename in pdf_files:
        pdf_path = os.path.join(folder, filename)
        print(f"\nProcessing: {filename}")
        
        try:
            chunks = process_pdf(pdf_path, project=project_name)
            
            # Add project metadata
            for chunk in chunks:
                chunk.metadata["project"] = project_name
            
            all_chunks.extend(chunks)
            print(f"  ✓ Added {len(chunks)} chunks")
        except Exception as e:
            print(f"  ✗ Error processing {filename}: {e}")
    
    if not all_chunks:
        print("\nNo chunks to ingest.")
        return
    
    # Store all chunks in FAISS
    print(f"\n{'='*60}")
    print(f"Storing {len(all_chunks)} total chunks in FAISS...")
    
    create_vector_store(all_chunks, save_path=path)
    
    print("\n✓ Ingestion complete!")
    print(f"  FAISS index contains {len(all_chunks)} chunks")
    print(f"  From {len(pdf_files)} PDF file(s)")
    print(f"  Saved to: {path}")


if __name__ == "__main__":
    # Allow command-line arguments
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    
    ingest_folder(folder_path=folder)