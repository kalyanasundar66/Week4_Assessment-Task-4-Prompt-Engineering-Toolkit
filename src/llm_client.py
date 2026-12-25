
import os
import time

import ollama
from google import genai
from google.genai import errors

from src.config import GEMINI_API_KEY, GEMINI_MODEL


# Provider configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b").strip()

# Gemini client
# Initialize Gemini only when Gemini is selected
client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if LLM_PROVIDER == "gemini"
    else None
)

_last_request_time = 0.0

# Retry configuration for Gemini
MAX_RETRIES = 4
BASE_RETRY_DELAY = 5
MAX_RETRY_DELAY = 40

RETRYABLE_STATUS_CODES = {
    429,
    500,
    502,
    503,
    504,
}


def wait_between_requests():
    """Keep Gemini requests approximately five seconds apart."""
    global _last_request_time

    elapsed = time.monotonic() - _last_request_time
    wait_time = max(0, 5.0 - elapsed)

    if wait_time > 0:
        time.sleep(wait_time)


def generate_gemini_response(
    prompt: str,
    json_mode: bool = False,
) -> str:
    """Generate a response using the configured Gemini model."""

    global _last_request_time

    config = {}

    if json_mode:
        config["response_mime_type"] = "application/json"

    for attempt in range(1, MAX_RETRIES + 1):
        wait_between_requests()

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config,
            )

            _last_request_time = time.monotonic()
            return response.text or ""

        except errors.APIError as error:
            _last_request_time = time.monotonic()

            status_code = getattr(error, "code", None)

            if status_code not in RETRYABLE_STATUS_CODES:
                print(f"Non-retryable API error ({status_code}): {error}")
                raise

            if attempt == MAX_RETRIES:
                print(
                    f"API request failed after {MAX_RETRIES} attempts."
                )
                raise

            delay = min(
                BASE_RETRY_DELAY * (2 ** (attempt - 1)),
                MAX_RETRY_DELAY,
            )

            print(
                f"Temporary API error ({status_code}). "
                f"Retrying in {delay} seconds "
                f"(attempt {attempt}/{MAX_RETRIES})..."
            )

            time.sleep(delay)

        except Exception:
            _last_request_time = time.monotonic()
            raise

    raise RuntimeError("Unable to generate a Gemini response.")


def generate_ollama_response(
    prompt: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    json_mode: bool = False,
) -> str:
    """Generate a response using Ollama with real sampling controls."""

    if not 0.0 <= temperature <= 2.0:
        raise ValueError("Temperature must be between 0.0 and 2.0.")

    if not 0.0 < top_p <= 1.0:
        raise ValueError("Top-p must be greater than 0 and at most 1.0.")

    options = {
        "temperature": temperature,
        "top_p": top_p,
    }

    arguments = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "options": options,
    }

    if json_mode:
        arguments["format"] = "json"

    response = ollama.chat(**arguments)

    return response["message"]["content"]


def generate_response(
    prompt: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    json_mode: bool = False,
) -> str:
    """
    Generate a response using the selected provider.

    Gemini:
        Uses the configured Gemini model.
        Temperature and top-p are not passed to Gemini.

    Ollama:
        Uses the configured local Ollama model.
        Temperature and top-p are applied through Ollama options.
    """

    if LLM_PROVIDER == "gemini":
        return generate_gemini_response(
            prompt=prompt,
            json_mode=json_mode,
        )

    if LLM_PROVIDER == "ollama":
        return generate_ollama_response(
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            json_mode=json_mode,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}. "
        "Choose 'gemini' or 'ollama'."
    )
