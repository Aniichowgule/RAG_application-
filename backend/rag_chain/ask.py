"""
RAG Question-Answering Application
Uses Gemini 2.0 Flash and FAISS for retrieval.
"""

import sys
import os

from backend.core.llm import get_llm
from backend.core.vector_store import get_vector_store
from backend.core.chain_builder import build_retrieval_chain
from backend.utils.helpers import (
    get_user_filter_input,
    print_rag_response,
    print_context_debug
)
from backend.config.settings import FAISS_INDEX_PATH, DEFAULT_MODEL


def create_rag_app(
    index_path: str = None,
    model_name: str = None,
    filter_dict: dict = None
):
    """
    Create a RAG application with the specified configuration.
    
    Args:
        index_path: Path to FAISS index
        model_name: Gemini model name
        filter_dict: Metadata filters for retrieval
    
    Returns:
        Tuple of (retrieval_chain, llm)
    """
    path = index_path or FAISS_INDEX_PATH
    model = model_name or DEFAULT_MODEL
    
    print(f"\n{'='*60}")
    print("RAG Application Configuration")
    print('='*60)
    print(f"Model: {model}")
    print(f"FAISS Index: {path}")
    if filter_dict:
        print(f"Filters: {filter_dict}")
    print('='*60)
    
    # Check if index exists
    if not os.path.exists(path):
        print(f"\n❌ FAISS index not found at: {path}")
        print("Please run ingestion first:")
        print("  python -m backend.ingestion.ingest")
        return None, None
    
    # Initialize LLM
    llm = get_llm(model_name=model)
    
    # Initialize vector store
    vector_store = get_vector_store(index_path=path)
    
    if vector_store is None:
        print(f"\n❌ Failed to load FAISS index from: {path}")
        return None, None
    
    # Build retrieval chain
    chain, _ = build_retrieval_chain(
        vector_store=vector_store,
        llm=llm,
        filter_dict=filter_dict
    )
    
    return chain, llm


def ask_with_rag(chain, question: str, debug: bool = False):
    """
    Ask a question using the RAG chain.
    
    Args:
        chain: The retrieval chain
        question: User's question
        debug: If True, print detailed context information
    """
    result = chain.invoke({"input": question})
    
    if debug:
        print_context_debug(result)
    
    print_rag_response(result)


def ask_without_rag(llm, question: str):
    """
    Ask a question directly to the LLM without retrieval.
    
    Args:
        llm: The language model
        question: User's question
    """
    prompt = f"Question: {question}\nAnswer:"
    result = llm.invoke(prompt)
    
    print("\n" + "="*60)
    print("[Direct LLM Answer (No RAG)]")
    print("="*60)
    print(result.content)


def interactive_mode(chain, llm, debug: bool = False):
    """
    Run the application in interactive mode.
    
    Args:
        chain: The retrieval chain
        llm: The language model
        debug: If True, show debug information
    """
    print("\n" + "="*60)
    print("Interactive Q&A Mode")
    print("="*60)
    print("Commands:")
    print("  • Type your question to use RAG")
    print("  • Type 'no' after question for direct LLM (no RAG)")
    print("  • Type 'debug' to toggle debug mode")
    print("  • Type 'exit' to quit")
    print("="*60)
    
    while True:
        question = input("\nAsk a question (or 'exit'): ").strip()
        
        if question.lower() == "exit":
            print("Goodbye!")
            break
        
        if question.lower() == "debug":
            debug = not debug
            print(f"Debug mode: {'ON' if debug else 'OFF'}")
            continue
        
        if not question:
            continue
        
        mode = input("Mode - 'rag' (default) or 'no' (direct LLM): ").strip().lower()
        
        if mode == "no":
            ask_without_rag(llm, question)
        else:
            ask_with_rag(chain, question, debug=debug)


def main():
    """Main entry point for the RAG application."""
    # Get user filters
    print("\nSet up metadata filters (optional):")
    filter_dict = get_user_filter_input()
    
    # Create RAG application
    chain, llm = create_rag_app(filter_dict=filter_dict)
    
    if chain is None:
        return
    
    # Run interactive mode
    interactive_mode(chain, llm)


if __name__ == "__main__":
    main()