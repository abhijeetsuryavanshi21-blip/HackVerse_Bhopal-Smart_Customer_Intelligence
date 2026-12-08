
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from project root (and fallback to backend dir if present)
load_dotenv(BASE_DIR / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")

_client = None


def _get_client() -> genai.Client:
    """Return a lazily initialized Gemini client using GEMINI_API_KEY."""
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in environment.")

    _client = genai.Client(api_key=api_key)
    return _client


def ask_gemini(question: str) -> str:
    """Send a prompt to Gemini and return the generated text response."""
    client = _get_client()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    response = client.models.generate_content(
        model=model_name,
        contents=question,
    )
    return response.text or ""



