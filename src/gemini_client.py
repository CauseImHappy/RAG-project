"""Google Gemini API client: embeddings and text generation.

The API key comes from the GEMINI_API_KEY environment variable (free key at
https://aistudio.google.com/apikey). See .env.example for the other settings.
"""
import logging
import os
import time
from functools import lru_cache

from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
# Tried in order when the main chat model is overloaded or unavailable.
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash,gemini-3.5-flash-lite").split(",")
    if m.strip()
]
RETRYABLE_CODES = {429, 500, 503, 504}
MAX_ATTEMPTS_PER_MODEL = 3
EMBEDDING_DIM = int(os.getenv("GEMINI_EMBEDDING_DIM", "768"))


@lru_cache(maxsize=1)
def get_client():
    """Create the Gemini client on first use."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY before calling Gemini. Get a free key at "
            "https://aistudio.google.com/apikey (see README)."
        )
    return genai.Client(api_key=api_key)


def _embed(texts, task_type):
    result = get_client().models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM),
    )
    return [e.values for e in result.embeddings]


def generate_embedding(text):
    """Embed a search query."""
    return _embed([text], "RETRIEVAL_QUERY")[0]


def generate_batch_embeddings(texts):
    """Embed a list of documents. Returns one vector per text."""
    return _embed(list(texts), "RETRIEVAL_DOCUMENT")


class GenerationError(RuntimeError):
    """Raised when no chat model could produce an answer."""


def generate_text(prompt, system_instruction=None, temperature=0.2, client=None, model=None,
                  fallbacks=None, sleep=time.sleep):
    """Generate text, retrying busy models with backoff and falling back to other models."""
    client = client or get_client()
    models = [model or CHAT_MODEL] + [m for m in (FALLBACK_MODELS if fallbacks is None else fallbacks)
                                      if m != (model or CHAT_MODEL)]
    config = types.GenerateContentConfig(system_instruction=system_instruction, temperature=temperature)
    last_error = None
    for name in models:
        for attempt in range(1, MAX_ATTEMPTS_PER_MODEL + 1):
            try:
                return client.models.generate_content(model=name, contents=prompt, config=config).text
            except errors.APIError as e:
                last_error = e
                if e.code == 404:
                    logger.warning(f"Model {name} not found, trying the next one")
                    break
                if e.code not in RETRYABLE_CODES:
                    raise
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    wait = 2 ** attempt
                    logger.warning(f"{name} returned {e.code}, retrying in {wait}s ({attempt}/{MAX_ATTEMPTS_PER_MODEL})")
                    sleep(wait)
        logger.warning(f"Giving up on {name}")
    raise GenerationError(f"All models failed ({', '.join(models)}): {last_error}")


if __name__ == "__main__":
    vectors = generate_batch_embeddings(["Testing Gemini embeddings.", "Second test sentence."])
    print(f"Embedded {len(vectors)} texts, dimension {len(vectors[0])}")
    print(generate_text("Say hello in five words."))
