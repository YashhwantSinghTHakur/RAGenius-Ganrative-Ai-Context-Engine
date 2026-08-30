# backend/config.py

# Directories (relative to project root)
DATA_DIR = "../data"
VIDEOS_DIR = f"{DATA_DIR}/videos"
AUDIOS_DIR = f"{DATA_DIR}/audios"
JSONS_DIR = f"{DATA_DIR}/jsons"

# Embeddings file
EMBEDDINGS_PATH = f"{DATA_DIR}/embeddings.joblib"

# Ollama models
EMBED_MODEL = "bge-m3"
LLM_MODEL = "llama3.2"

# Ollama base URL
OLLAMA_URL = "http://localhost:11434"
