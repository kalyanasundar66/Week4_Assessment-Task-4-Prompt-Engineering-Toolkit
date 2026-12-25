
import time
from google import genai
from src.config import GEMINI_API_KEY, GEMINI_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)

_last_request_time = 0.0


def generate_response(
    prompt: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    json_mode: bool = False
) -> str:

    global _last_request_time

    # Keep requests approximately 5 seconds apart
    elapsed = time.monotonic() - _last_request_time
    wait_time = max(0, 5.0 - elapsed)

    if wait_time > 0:
        time.sleep(wait_time)

    config = {
        "temperature": temperature,
        "top_p": top_p
    }

    if json_mode:
        config["response_mime_type"] = "application/json"

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=config
        )

        _last_request_time = time.monotonic()
        return response.text or ""

    except Exception:
        _last_request_time = time.monotonic()
        raise
