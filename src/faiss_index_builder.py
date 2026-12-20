#Milestone 2, Phase 3: Similarity Index

import os
import json
import numpy as np
import faiss
from .gemini_client import EMBEDDING_DIM, generate_embedding

CHECKPOINT_DIR = "embedding_checkpoints"
INDEX_FILE = "faiss.index"

def load_all_embeddings(checkpoint_dir=CHECKPOINT_DIR):
    embeddings = []
    for fname in sorted(os.listdir(checkpoint_dir)):
        if fname.endswith(".json"):
            with open(os.path.join(checkpoint_dir, fname), "r") as f:
                batch_embeds = json.load(f)
                embeddings.extend(batch_embeds)
    return embeddings

def build_ivf_index(embedding_list, nlist=None):
    embeddings = np.array(embedding_list).astype('float32')
    d = embeddings.shape[1]

    # Dynamically set nlist based on dataset size to avoid training error
    if not nlist or nlist > len(embeddings):
        nlist = max(1, int(np.sqrt(len(embeddings))))
    
    print(f"Building IVF index with nlist={nlist} clusters")

    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)

    print(f"Training IVF index with {len(embeddings)} embeddings...")
    index.train(embeddings)
    print(f"Index trained: {index.is_trained}")

    index.add(embeddings)
    print(f"Total vectors indexed: {index.ntotal}")

    # Set nprobe: number of clusters to search, trade off accuracy/speed
    index.nprobe = min(10, nlist)
    print(f"Set nprobe to {index.nprobe}")

    return index

def save_faiss_index(index, filepath=INDEX_FILE):
    faiss.write_index(index, filepath)
    print(f"Saved FAISS index to {filepath}")

def load_faiss_index(filepath=INDEX_FILE):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found.")
    index = faiss.read_index(filepath)
    print(f"Loaded FAISS index from {filepath}")
    return index

def search_index(index, query_embedding, top_k=5):
    query_vec = np.array([query_embedding]).astype("float32")
    distances, indices = index.search(query_vec, top_k)
    return distances[0], indices[0]

def main():
    print("Loading embeddings from checkpoints...")
    embeddings = load_all_embeddings()
    if not embeddings:
        print("No embeddings found! Run Phase 2 batch embedding first.")
        return

    print(f"Loaded {len(embeddings)} embeddings, building FAISS index...")
    index = build_ivf_index(embeddings)

    save_faiss_index(index)

    # Example query
    sample_query = "Latest news about artificial intelligence."
    print(f"Generating embedding for query: '{sample_query}'")
    query_embedding = generate_embedding(sample_query)

    print("Searching FAISS index for nearest neighbors...")
    distances, indices = search_index(index, query_embedding, top_k=5)

    print("Top matches (indices):", indices)
    print("Similarity scores (distances):", distances)

if __name__ == "__main__":
    main()

