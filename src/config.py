
import os
from dotenv import load_dotenv

load_dotenv()

# Gemini configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

# LLM provider configuration
LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "gemini"
).strip().lower()

# Ollama configuration
OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:0.5b"
).strip()

# Validate provider
if LLM_PROVIDER not in {"gemini", "ollama"}:
    raise ValueError(
        "LLM_PROVIDER must be either 'gemini' or 'ollama'."
    )

# Validate Gemini API key only when Gemini is selected
if LLM_PROVIDER == "gemini" and not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Check your .env file."
    )
