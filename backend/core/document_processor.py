"""
Document Processor module - Utilities for loading, splitting, and enriching documents.
Consolidates all document processing logic from the application.
"""

import os
import re
from typing import List, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config.settings import CHUNK_SIZE, CHUNK_OVERLAP


# Section keywords for metadata extraction
SECTION_KEYWORDS = [
    # HR/Handbook
    "dress code", "leave policy", "working hours", "attendance",
    "internet uses policy", "remote working policy", "employee referral policy",
    "employee recognition & reward policy", "music in workplace policy",
    "office decorum", "holiday list", "performance appraisal policy",
    "employee benefits", "termination", "separation", "code of conduct",
    "disabilities policy", "drug & alcohol free workplace policy",
    "equal employment opportunity", "sexual harassment", "confidential information",
    "malpractices", "grievance redresser", "publications", "asset recovery",
    "flexible work hours", "probation period",
    # AI/ML/Tech
    "artificial intelligence", "introduction", "history", "robotics",
    "machine learning", "deep learning", "applications", "concerns",
    "future", "references", "conclusion", "neural networks", "algorithms",
    "data science", "natural language processing", "computer vision"
]


def load_pdf(path: str) -> List:
    """
    Load a PDF file and return its pages as documents.
    
    Args:
        path: Path to the PDF file
    
    Returns:
        List of Document objects (one per page)
    """
    loader = PyPDFLoader(path)
    return loader.load_and_split()


def split_documents(
    documents: List,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None
) -> List:
    """
    Split documents into smaller chunks for embedding.
    
    Args:
        documents: List of Document objects
        chunk_size: Maximum size of each chunk (default: from settings)
        chunk_overlap: Overlap between chunks (default: from settings)
    
    Returns:
        List of chunked Document objects
    """
    size = chunk_size or CHUNK_SIZE
    overlap = chunk_overlap or CHUNK_OVERLAP
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        add_start_index=True,
    )
    
    return text_splitter.split_documents(documents)


def extract_section_heading(text: str) -> str:
    """
    Extract a likely section heading from a text chunk.
    Looks for known keywords, then for lines that look like headings.
    
    Args:
        text: The text content to analyze
    
    Returns:
        Extracted section heading (lowercase for consistent filtering)
    """
    # Only look at the start of the chunk for headings
    start_text = text.lower().replace('\n', ' ')[:300]
    
    # Check for known section keywords
    for keyword in SECTION_KEYWORDS:
        if keyword in start_text:
            return keyword
    
    # Try to find an ALL CAPS line as heading
    for line in text.split('\n'):
        line_stripped = line.strip()
        if re.match(r'^[A-Z][A-Z\s\-]+$', line_stripped) and len(line_stripped) > 5:
            return line_stripped.lower()
    
    # Try to find a title-case heading
    for line in text.split('\n'):
        line_clean = line.strip()
        if 2 <= len(line_clean.split()) <= 8 and line_clean == line_clean.title():
            return line_clean.lower()
    
    return "general"


def detect_department(filename: str) -> str:
    """
    Detect the department/category based on filename.
    
    Args:
        filename: Name of the source file
    
    Returns:
        Department string (lowercase)
    """
    filename_upper = filename.upper()
    
    if "HR" in filename_upper:
        return "hr"
    elif "AI" in filename_upper:
        return "ai"
    elif "ML" in filename_upper:
        return "ml"
    else:
        return "general"


def enrich_metadata(
    chunks: List,
    source_path: str,
    project: Optional[str] = None
) -> List:
    """
    Add rich metadata to document chunks.
    
    Args:
        chunks: List of Document chunks
        source_path: Path to the source file
        project: Optional project name
    
    Returns:
        Chunks with enriched metadata
    """
    filename = os.path.basename(source_path)
    department = detect_department(filename)
    
    for chunk in chunks:
        chunk.metadata["source"] = filename.lower()
        chunk.metadata["section"] = extract_section_heading(chunk.page_content)
        chunk.metadata["department"] = department
        chunk.metadata["format"] = "pdf"
        
        if project:
            chunk.metadata["project"] = project
    
    return chunks


def process_pdf(
    pdf_path: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    project: Optional[str] = None
) -> List:
    """
    Complete pipeline to load, split, and enrich a PDF document.
    
    Args:
        pdf_path: Path to the PDF file
        chunk_size: Maximum chunk size
        chunk_overlap: Chunk overlap
        project: Optional project name for metadata
    
    Returns:
        List of processed Document chunks ready for embedding
    """
    # Load PDF
    pages = load_pdf(pdf_path)
    print(f"Loaded {len(pages)} pages from {os.path.basename(pdf_path)}")
    
    # Split into chunks
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    print(f"Split into {len(chunks)} chunks")
    
    # Enrich with metadata
    chunks = enrich_metadata(chunks, pdf_path, project)
    
    return chunks
