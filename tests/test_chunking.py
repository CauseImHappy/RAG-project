import logging
import tiktoken
from chunking import chunk_text  # Assuming your chunking function is in chunking.py

logging.basicConfig(level=logging.INFO)

def validate_chunks(text, tokenizer, max_tokens=512, overlap=50):
    chunks = chunk_text(text, tokenizer, max_tokens, overlap)
    logging.info(f"Total chunks created: {len(chunks)}")

    previous_chunk_tokens = None
    for i, chunk in enumerate(chunks, 1):
        tokens = tokenizer.encode(chunk)
        token_count = len(tokens)
        logging.info(f"Chunk {i}: {token_count} tokens")

        # Check token limit
        if token_count > max_tokens:
            logging.warning(f"Chunk {i} exceeds max token limit!")

        # Check overlap with previous chunk tokens (if not the first chunk)
        if previous_chunk_tokens:
            overlap_tokens = tokens[:overlap]
            prev_overlap_tokens = previous_chunk_tokens[-overlap:]
            if overlap_tokens != prev_overlap_tokens:
                logging.warning(f"Chunk {i} does not have correct token overlap with chunk {i-1}")

        previous_chunk_tokens = tokens

    return chunks

if __name__ == "__main__":
    # Example test text
    test_text = (
        "OpenAI is an AI research and deployment company. "
        "Our mission is to ensure that artificial general intelligence benefits all of humanity. "
        "We are developing advanced AI models to help solve complex problems across many domains, "
        "including natural language processing, robotics, and beyond. "
        "This chunking validation test ensures that large documents can be smoothly divided "
        "into smaller, meaningful segments for efficient processing."
    )

    tokenizer = tiktoken.encoding_for_model("gpt-4")
    validate_chunks(test_text, tokenizer)

