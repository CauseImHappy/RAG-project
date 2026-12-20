import hashlib
import logging

logger = logging.getLogger(__name__)

class IngestionStats:
    def __init__(self):
        self.total_articles = 0
        self.total_chunks = 0
        self.filtered_chunks = 0
        self.failed_articles = 0

    def log(self):
        logger.info(f"Total articles ingested: {self.total_articles}")
        logger.info(f"Total chunks created: {self.total_chunks}")
        logger.info(f"Total chunks filtered out: {self.filtered_chunks}")
        logger.info(f"Failed articles to parse: {self.failed_articles}")

def is_valid_chunk(text, min_tokens=50, tokenizer=None):
    if not text.strip():
        logger.debug("Chunk is empty or whitespace")
        return False
    if tokenizer is not None:
        token_count = len(tokenizer.encode(text))
        if token_count < min_tokens:
            logger.debug(f"Chunk rejected for token count {token_count} < min_tokens {min_tokens}")
            return False
    # Additional filters can be added here (e.g., stopwords only)
    return True

def is_duplicate(text, seen_hashes):
    text_hash = hashlib.md5(text.encode('utf-8')).hexdigest()
    if text_hash in seen_hashes:
        logger.debug(f"Duplicate chunk detected with hash {text_hash}")
        return True
    seen_hashes.add(text_hash)
    return False

def filter_and_validate_chunks(chunks, tokenizer, min_tokens=50):
    seen_hashes = set()
    valid_chunks = []
    for chunk in chunks:
        if not is_valid_chunk(chunk, min_tokens, tokenizer):
            continue
        if is_duplicate(chunk, seen_hashes):
            continue
        valid_chunks.append(chunk)
    return valid_chunks

def validate_article(article):
    # Simple example validation
    required_fields = ['title', 'published', 'content']
    for field in required_fields:
        if field not in article or not article[field]:
            return False
    return True

