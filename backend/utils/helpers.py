"""
Helper utilities for the RAG application.
Contains I/O helpers and formatting functions.
"""

from typing import Dict, Optional, List, Any


def get_user_filter_input() -> Optional[Dict[str, str]]:
    """
    Prompt user for metadata filter values.
    
    Returns:
        Dictionary of filter key-value pairs, or None if no filters
    """
    dept = input("Filter by department (press Enter to skip): ").strip()
    section = input("Filter by section (press Enter to skip): ").strip()
    
    filter_dict = {}
    if dept:
        filter_dict["department"] = dept.lower()
    if section:
        filter_dict["section"] = section.lower()
    
    return filter_dict if filter_dict else None


def get_extended_filter_input() -> Optional[Dict[str, str]]:
    """
    Prompt user for extended metadata filters including project and format.
    
    Returns:
        Dictionary of filter key-value pairs, or None if no filters
    """
    dept = input("Filter by department (press Enter to skip): ").strip()
    section = input("Filter by section (press Enter to skip): ").strip()
    project = input("Filter by project (press Enter to skip): ").strip()
    fmt = input("Filter by format (press Enter to skip): ").strip()
    
    filter_dict = {}
    if dept:
        filter_dict["department"] = dept.lower()
    if section:
        filter_dict["section"] = section.lower()
    if project:
        filter_dict["project"] = project
    if fmt:
        filter_dict["format"] = fmt.lower()
    
    return filter_dict if filter_dict else None


def print_search_results(results: List, show_content: bool = True, content_limit: int = 300):
    """
    Print formatted search results.
    
    Args:
        results: List of Document objects from search
        show_content: Whether to show content preview
        content_limit: Maximum characters of content to show
    """
    if not results:
        print("\nNo results found.")
        return
    
    print(f"\n{'='*60}")
    print(f"Found {len(results)} results")
    print('='*60)
    
    for i, doc in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(f"Source: {doc.metadata.get('source', 'N/A')}")
        print(f"Section: {doc.metadata.get('section', 'N/A')}")
        print(f"Department: {doc.metadata.get('department', 'N/A')}")
        
        # Print additional metadata if present
        if doc.metadata.get('project'):
            print(f"Project: {doc.metadata.get('project')}")
        if doc.metadata.get('format'):
            print(f"Format: {doc.metadata.get('format')}")
        if doc.metadata.get('page') is not None:
            print(f"Page: {doc.metadata.get('page')}")
        
        if show_content:
            content = doc.page_content[:content_limit]
            print(f"Content: {content}...")


def print_rag_response(result: Dict[str, Any], show_sources: bool = True):
    """
    Print formatted RAG response with optional sources.
    
    Args:
        result: Result dictionary from RAG chain
        show_sources: Whether to print source documents
    """
    print("\n" + "="*60)
    print("[RAG Answer]")
    print("="*60)
    print(result.get("answer", "No answer generated"))
    
    if show_sources:
        context = result.get("context", [])
        if context:
            print("\n" + "-"*40)
            print("Sources:")
            print("-"*40)
            for doc in context:
                source = doc.metadata.get("source", "N/A")
                section = doc.metadata.get("section", "N/A")
                print(f"  • {source} ({section})")


def print_context_debug(result: Dict[str, Any], content_limit: int = 300):
    """
    Print detailed debug information about the context passed to the LLM.
    
    Args:
        result: Result dictionary from RAG chain
        content_limit: Maximum characters of content to show
    """
    print("\n[DEBUG] Context passed to LLM:\n")
    context = result.get("context", [])
    
    if not context:
        print("No context retrieved.")
        return
    
    if isinstance(context, list):
        for i, doc in enumerate(context, 1):
            print(f"Context {i}:")
            print(f"  Section: {doc.metadata.get('section', 'N/A')}")
            print(f"  Source: {doc.metadata.get('source', 'N/A')}")
            print(f"  Content: {doc.page_content[:content_limit]}...\n")
    else:
        print(context)


def confirm_action(prompt: str = "Continue?") -> bool:
    """
    Prompt user for confirmation.
    
    Args:
        prompt: Question to ask
    
    Returns:
        True if user confirms, False otherwise
    """
    response = input(f"{prompt} (y/n): ").strip().lower()
    return response in ('y', 'yes')
