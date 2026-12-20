"""Google Gemini API client: embeddings and text generation.

The API key comes from the GEMINI_API_KEY environment variable (free key at
https://aistudio.google.com/apikey). See .env.example for the other settings.
"""
import os
from functools import lru_cache

from google import genai
from google.genai import types

EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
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


def generate_text(prompt, system_instruction=None, temperature=0.2, client=None, model=CHAT_MODEL):
    client = client or get_client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system_instruction, temperature=temperature),
    )
    return response.text


if __name__ == "__main__":
    vectors = generate_batch_embeddings(["Testing Gemini embeddings.", "Second test sentence."])
    print(f"Embedded {len(vectors)} texts, dimension {len(vectors[0])}")
    print(generate_text("Say hello in five words."))
