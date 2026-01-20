"""
Centralized configuration settings for the RAG application.
All configurable values are loaded from environment variables with sensible defaults.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# API Keys
# =============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# =============================================================================
# LLM Configuration
# =============================================================================
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gemini-2.0-flash")

# =============================================================================
# Document Processing Configuration
# =============================================================================
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1024"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# =============================================================================
# Search Configuration
# =============================================================================
DEFAULT_SEARCH_K = int(os.getenv("DEFAULT_SEARCH_K", "5"))

# =============================================================================
# Paths
# =============================================================================
DATA_DIR = os.getenv("DATA_DIR", "data")
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", "vector_db")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", os.path.join(VECTOR_DB_DIR, "faiss_index"))
