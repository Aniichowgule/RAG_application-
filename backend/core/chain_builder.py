"""
Chain Builder module - Constructs RAG chains for question answering.
Uses LangChain Expression Language (LCEL) for chain construction.
"""

from typing import Optional, Dict, Any
from langchain_core.prompts import PromptTemplate

from backend.config.settings import DEFAULT_SEARCH_K


# Default RAG prompt template
DEFAULT_PROMPT_TEMPLATE = """
You are an expert assistant. Answer the user's question using ONLY the information from the provided context below.
If the answer is not present in the context, reply with: "No Context available for this question."

Context:
{context}

Question:
{input}

Answer:
"""


def get_default_prompt() -> PromptTemplate:
    """
    Get the default RAG prompt template.
    
    Returns:
        PromptTemplate for RAG chains
    """
    return PromptTemplate.from_template(DEFAULT_PROMPT_TEMPLATE)


def format_docs(docs):
    """Format retrieved documents for the prompt."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_retrieval_chain(
    vector_store,
    llm,
    prompt_template: Optional[PromptTemplate] = None,
    search_k: Optional[int] = None,
    filter_dict: Optional[Dict[str, Any]] = None
):
    """
    Build a complete RAG retrieval chain.
    
    Args:
        vector_store: FAISS vector store instance
        llm: Gemini LLM instance
        prompt_template: Custom prompt template (uses default if None)
        search_k: Number of documents to retrieve (default: 5)
        filter_dict: Metadata filters for retrieval
    
    Returns:
        Tuple of (retrieval_chain, llm) for use in Q&A
    
    Example:
        >>> chain, llm = build_retrieval_chain(vector_store, llm)
        >>> result = chain.invoke({"input": "What is AI?"})
    """
    k = search_k or DEFAULT_SEARCH_K
    prompt = prompt_template or get_default_prompt()
    
    # Create retriever with search parameters
    search_kwargs = {"k": k}
    
    if filter_dict:
        search_kwargs["filter"] = filter_dict
    
    retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
    
    # Build the chain
    def rag_chain_invoke(input_dict):
        # Retrieve documents
        question = input_dict["input"]
        docs = retriever.invoke(question)
        
        # Format context
        context_text = format_docs(docs)
        
        # Generate answer
        filled_prompt = prompt.format(context=context_text, input=question)
        response = llm.invoke(filled_prompt)
        
        # Return result with context
        return {
            "answer": response.content if hasattr(response, 'content') else str(response),
            "context": docs,
            "input": question
        }
    
    # Create a simple wrapper class that acts like a chain
    class RAGChain:
        def __init__(self, invoke_fn):
            self._invoke = invoke_fn
        
        def invoke(self, input_dict):
            return self._invoke(input_dict)
    
    return RAGChain(rag_chain_invoke), llm


def create_custom_prompt(template: str) -> PromptTemplate:
    """
    Create a custom prompt template.
    
    Args:
        template: Prompt template string with {context} and {input} placeholders
    
    Returns:
        PromptTemplate instance
    """
    return PromptTemplate.from_template(template)
