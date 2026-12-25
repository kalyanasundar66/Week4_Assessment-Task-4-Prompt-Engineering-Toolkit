
import time

from google import genai
from google.genai import errors

from src.config import GEMINI_API_KEY, GEMINI_MODEL


client = genai.Client(api_key=GEMINI_API_KEY)

_last_request_time = 0.0

# Retry configuration.
MAX_RETRIES = 4
BASE_RETRY_DELAY = 5
MAX_RETRY_DELAY = 40

# Temporary API errors that may recover on retry.
RETRYABLE_STATUS_CODES = {
    429,  # Rate limit
    500,  # Internal server error
    502,  # Bad gateway
    503,  # Service unavailable
    504   # Gateway timeout
}


def wait_between_requests():
    """Keep requests approximately five seconds apart."""

    global _last_request_time

    elapsed = time.monotonic() - _last_request_time
    wait_time = max(0, 5.0 - elapsed)

    if wait_time > 0:
        time.sleep(wait_time)


def generate_response(
    prompt: str,
    temperature: float = 0.0,
    top_p: float = 0.95,
    json_mode: bool = False
) -> str:
    """
    Generate a response using the configured Gemini model.

    Note:
    The configured gemini-3.5-flash-lite model does not support
    temperature or top_p sampling controls. These arguments are
    retained for compatibility with the existing project code,
    but are intentionally not sent to the API.
    """

    global _last_request_time

    # Configure JSON output when requested.
    config = {}

    if json_mode:
        config["response_mime_type"] = "application/json"

    for attempt in range(1, MAX_RETRIES + 1):

        wait_between_requests()

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config
            )

            _last_request_time = time.monotonic()

            return response.text or ""

        except errors.APIError as error:

            _last_request_time = time.monotonic()

            status_code = getattr(error, "code", None)

            if status_code not in RETRYABLE_STATUS_CODES:
                print(
                    f"Non-retryable API error "
                    f"({status_code}): {error}"
                )
                raise

            if attempt == MAX_RETRIES:
                print(
                    f"API request failed after "
                    f"{MAX_RETRIES} attempts."
                )
                raise

            delay = min(
                BASE_RETRY_DELAY * (2 ** (attempt - 1)),
                MAX_RETRY_DELAY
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

    raise RuntimeError("Unable to generate a response.")
