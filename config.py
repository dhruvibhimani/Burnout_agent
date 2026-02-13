"""
Configuration module for the Burnout Agent.
Loads environment variables and exposes application settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Mistral LLM ---
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")

# --- Storage Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "burnout_memory.db")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "data", "faiss_index")

# --- Memory Settings ---
CONVERSATION_WINDOW_SIZE = 10  # Number of recent turns to keep in buffer memory
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Ensure data directory exists
os.makedirs(os.path.join(BASE_DIR, "data"), exist_ok=True)
