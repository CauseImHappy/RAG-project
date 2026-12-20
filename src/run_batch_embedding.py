# Uses ingestion.py to fetch & process RSS entries
# Prepare a list of articles contents
# Use the Gemini batch embedding function to generate embeddings for all articles
# Optional: Print embeddings info or save embeddings

from .ingestion import process_feed
from .gemini_client import generate_batch_embeddings
from tqdm import tqdm
import os
import json
import time
import numpy as np

BATCH_SIZE = 32
OUTPUT_DIR = "embedding_checkpoints"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def batchify(lst, batch_size):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]

def normalize_embedding(embed):
    vec = np.array(embed)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec.tolist()
    return (vec / norm).tolist()

def save_embeddings(batch_index, embeddings):
    filepath = os.path.join(OUTPUT_DIR, f"embeddings_batch_{batch_index}.json")
    with open(filepath, "w") as f:
        json.dump(embeddings, f)

def load_saved_batches():
    saved = set()
    for fname in os.listdir(OUTPUT_DIR):
        if fname.startswith("embeddings_batch_") and fname.endswith(".json"):
            idx = int(fname[len("embeddings_batch_"):-len(".json")])
            saved.add(idx)
    return saved

def safe_generate_batch_embeddings(batch, max_retries=3):
    tries = 0
    while tries < max_retries:
        try:
            return generate_batch_embeddings(batch)
        except Exception as e:
            print(f"Error: {e}, retrying ({tries + 1}/{max_retries})...")
            tries += 1
            time.sleep(2 ** tries)
    raise Exception("Failed after max retries")

def main():
    rss_url = "http://feeds.bbci.co.uk/news/rss.xml"  # or load from your config

    articles = process_feed(rss_url, max_articles=100)
    article_texts = [a['content'] for a in articles if a.get('content')]

    if not article_texts:
        print("No valid article content found to embed.")
        return

    print(f"Total articles to embed: {len(article_texts)}")

    saved_batches = load_saved_batches()
    total_batches = (len(article_texts) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx, batch in enumerate(tqdm(batchify(article_texts, BATCH_SIZE), total=total_batches)):
        if batch_idx in saved_batches:
            print(f"Skipping batch {batch_idx} (already saved)")
            continue

        try:
            embeddings = safe_generate_batch_embeddings(batch)
            embeddings = [normalize_embedding(e) for e in embeddings]
            save_embeddings(batch_idx, embeddings)
            print(f"Saved embeddings for batch {batch_idx}")
        except Exception as e:
            print(f"Failed to process batch {batch_idx}: {e}")
            break

if __name__ == "__main__":
    main()

