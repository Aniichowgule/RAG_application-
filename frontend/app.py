"""
RAG Application - Streamlit Frontend
A modern, interactive UI for the RAG question-answering system.
Uses Gemini 2.0 Flash and FAISS vector store.
"""

import streamlit as st
import sys
import os

# Add project root to path for backend imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.core.llm import get_llm
from backend.core.vector_store import get_vector_store
from backend.core.chain_builder import build_retrieval_chain
from backend.config.settings import FAISS_INDEX_PATH, DEFAULT_MODEL, GEMINI_API_KEY


# Page configuration
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .stTextInput > div > div > input {
        border-radius: 10px;
    }
    .answer-box {
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        border-left: 4px solid #667eea;
    }
    .source-chip {
        background: #f0f2f6;
        border-radius: 20px;
        padding: 5px 12px;
        margin: 3px;
        display: inline-block;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'rag_chain' not in st.session_state:
        st.session_state.rag_chain = None
    if 'llm' not in st.session_state:
        st.session_state.llm = None
    if 'is_initialized' not in st.session_state:
        st.session_state.is_initialized = False


def initialize_rag_system(index_path: str, model_name: str, api_key: str):
    """Initialize the RAG system with given configuration."""
    try:
        with st.spinner("🔄 Initializing RAG system..."):
            # Check if index exists
            if not os.path.exists(index_path):
                st.error(f"❌ FAISS index not found at: {index_path}")
                st.info("Please run ingestion first: `python -m backend.ingestion.ingest`")
                return False
            
            # Initialize LLM
            llm = get_llm(
                model_name=model_name,
                api_key=api_key if api_key else None
            )
            
            # Initialize vector store
            vector_store = get_vector_store(index_path=index_path)
            
            if vector_store is None:
                st.error("❌ Failed to load FAISS index")
                return False
            
            # Build retrieval chain
            chain, _ = build_retrieval_chain(
                vector_store=vector_store,
                llm=llm
            )
            
            st.session_state.rag_chain = chain
            st.session_state.llm = llm
            st.session_state.is_initialized = True
            
            return True
    except Exception as e:
        st.error(f"❌ Failed to initialize: {str(e)}")
        return False


def ask_question(question: str, use_rag: bool = True):
    """Process a question and return the answer."""
    if use_rag and st.session_state.rag_chain:
        result = st.session_state.rag_chain.invoke({"input": question})
        return {
            "answer": result.get("answer", "No answer generated"),
            "context": result.get("context", []),
            "mode": "RAG"
        }
    elif st.session_state.llm:
        response = st.session_state.llm.invoke(f"Question: {question}\nAnswer:")
        return {
            "answer": response.content if hasattr(response, 'content') else str(response),
            "context": [],
            "mode": "Direct LLM"
        }
    else:
        return {"answer": "System not initialized", "context": [], "mode": "Error"}


def render_sidebar():
    """Render the sidebar with configuration options."""
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        
        # API Key input
        api_key = st.text_input(
            "Gemini API Key",
            value=GEMINI_API_KEY,
            type="password",
            help="Enter your Google Gemini API key"
        )
        
        # Model selection
        model_name = st.selectbox(
            "Model",
            ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
            index=0
        )
        
        # Index path
        index_path = st.text_input(
            "FAISS Index Path",
            value=FAISS_INDEX_PATH,
            help="Path to the FAISS vector index"
        )
        
        st.markdown("---")
        
        # Initialize button
        if st.button("🚀 Initialize System", type="primary", use_container_width=True):
            success = initialize_rag_system(index_path, model_name, api_key)
            if success:
                st.success("✅ System initialized!")
        
        # Status indicator
        if st.session_state.is_initialized:
            st.success("🟢 System Ready")
        else:
            st.warning("🟡 Not initialized")
        
        st.markdown("---")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 📚 About")
        st.markdown("""
        This RAG application uses:
        - **Gemini 2.0 Flash** for generation
        - **FAISS** for vector storage
        - **FastEmbed** for embeddings
        """)


def render_chat():
    """Render the main chat interface."""
    st.markdown('<h1 class="main-header">🤖 RAG AI Assistant</h1>', unsafe_allow_html=True)
    
    # Chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- **{source['file']}** ({source['section']})")
    
    # Input section
    question = st.chat_input("Ask a question about your documents...")
    
    # Process question
    if question and st.session_state.is_initialized:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })
        
        # Get answer
        with st.spinner("🤔 Thinking..."):
            result = ask_question(question, use_rag=True)
        
        # Format sources
        sources = []
        for doc in result.get("context", []):
            sources.append({
                "file": doc.metadata.get("source", "Unknown"),
                "section": doc.metadata.get("section", "N/A")
            })
        
        # Add assistant message to history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": sources
        })
        
        st.rerun()
    
    elif question and not st.session_state.is_initialized:
        st.warning("⚠️ Please initialize the system first using the sidebar.")


def main():
    """Main application entry point."""
    initialize_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
