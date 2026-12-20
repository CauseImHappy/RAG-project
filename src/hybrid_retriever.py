from src.ingestion import process_feed
from src.bm25_retriever import BM25Retriever
from src.gemini_client import generate_embedding
from src.faiss_index_builder import load_faiss_index, search_index

def load_corpus():
    rss_url = "http://feeds.bbci.co.uk/news/rss.xml"
    articles = process_feed(rss_url, max_articles=100)
    documents = [
        {"id": article["link"], "content": article["content"]}
        for article in articles
        if article.get("content") and article.get("link")
    ]
    return documents

def normalize_scores(scores):
    min_score = min(scores)
    max_score = max(scores)
    return [(s - min_score) / (max_score - min_score) if max_score > min_score else 0 for s in scores]

def hybrid_search(query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=5):
    # BM25 retrieval
    bm25_results = bm25_retriever.bm25.get_scores(query.split())
    bm25_norm = normalize_scores(bm25_results)

    # Dense retrieval
    query_embedding = generate_embedding(query)
    dense_distances, dense_indices = search_index(faiss_index, query_embedding, top_k=len(documents))
    dense_scores = [1 / (d + 1e-6) for d in dense_distances]  # convert distance to similarity
    dense_norm = normalize_scores(dense_scores)

    # Combine scores with weights alpha for dense, (1-alpha) for BM25
    combined_scores = []
    for i in range(len(documents)):
        score = alpha * dense_norm[dense_indices.tolist().index(i)] if i in dense_indices else 0
        score += (1 - alpha) * bm25_norm[i]
        combined_scores.append((score, documents[i]))

    # Sort by combined score descending and pick top_k
    combined_scores.sort(key=lambda x: x[0], reverse=True)
    return combined_scores[:top_k]

if __name__ == "__main__":
    documents = load_corpus()
    bm25_retriever = BM25Retriever(documents)
    faiss_index = load_faiss_index()

    query = "latest news about artificial intelligence"
    results = hybrid_search(query, bm25_retriever, faiss_index, documents)

    print(f"Hybrid top-{len(results)} results for query: '{query}':")
    for score, doc in results:
        print(f"Score: {score:.4f}\nDoc: {doc[:200]}...\n")

