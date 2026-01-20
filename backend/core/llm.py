"""
LLM module - Factory for creating Gemini language model instances.
"""

from typing import Optional

from backend.config.settings import GEMINI_API_KEY, DEFAULT_MODEL


def get_llm(model_name: Optional[str] = None, api_key: Optional[str] = None):
    """
    Create a Gemini LLM instance.
    
    Args:
        model_name: Specific model to use. Defaults to "gemini-2.0-flash"
        api_key: API key for Gemini. If not provided, uses GEMINI_API_KEY env var.
    
    Returns:
        A Gemini chat model instance compatible with LangChain.
    
    Raises:
        ValueError: If API key is missing.
    
    Example:
        >>> llm = get_llm()
        >>> response = llm.invoke("What is AI?")
    """
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    key = api_key or GEMINI_API_KEY
    if not key:
        raise ValueError(
            "Gemini API key is required. Set GEMINI_API_KEY environment variable "
            "or pass api_key parameter."
        )
    
    model = model_name or DEFAULT_MODEL
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=key
    )
