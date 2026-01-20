"""
Embeddings module - Factory for creating embedding models.
Supports FastEmbed (default) with extensibility for other providers.
"""

from typing import Literal
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings


def get_embeddings(provider: Literal["fastembed"] = "fastembed"):
    """
    Factory function to create embedding models.
    
    Args:
        provider: The embedding provider to use. Currently supports:
            - "fastembed": FastEmbed embeddings (default, fast and lightweight)
    
    Returns:
        An embedding model instance compatible with LangChain.
    
    Example:
        >>> embeddings = get_embeddings("fastembed")
        >>> vector = embeddings.embed_query("Hello world")
    """
    if provider == "fastembed":
        return FastEmbedEmbeddings()
    else:
        raise ValueError(f"Unknown embedding provider: {provider}. Supported: ['fastembed']")
