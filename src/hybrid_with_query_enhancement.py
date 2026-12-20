from src.query_enhancer import enhance_query
from src.hybrid_retriever import hybrid_search, BM25Retriever, load_faiss_index, load_corpus

def precision_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]
    return len(set(retrieved_k) & set(relevant)) / k

def recall_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]
    return len(set(retrieved_k) & set(relevant)) / len(relevant)

def mean_reciprocal_rank(retrieved, relevant):
    for idx, doc in enumerate(retrieved):
        if doc in relevant:
            return 1 / (idx + 1)
    return 0

def evaluate_query(query, relevant_doc_ids, bm25_retriever, faiss_index, documents, top_k=5):
    # Raw query retrieval
    raw_results = hybrid_search(query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=top_k)
    raw_docs = [doc for score, doc in raw_results]

    # Enhanced query retrieval
    enhanced_query = enhance_query(query)
    enhanced_results = hybrid_search(enhanced_query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=top_k)
    enhanced_docs = [doc for score, doc in enhanced_results]

    metrics = {
        'raw_precision': precision_at_k(raw_docs, relevant_doc_ids, top_k),
        'enhanced_precision': precision_at_k(enhanced_docs, relevant_doc_ids, top_k),
        'raw_recall': recall_at_k(raw_docs, relevant_doc_ids, top_k),
        'enhanced_recall': recall_at_k(enhanced_docs, relevant_doc_ids, top_k),
        'raw_mrr': mean_reciprocal_rank(raw_docs, relevant_doc_ids),
        'enhanced_mrr': mean_reciprocal_rank(enhanced_docs, relevant_doc_ids),
    }
    return metrics

def run_evaluation():
    documents = load_corpus()
    bm25_retriever = BM25Retriever(documents)
    faiss_index = load_faiss_index()

    # Example test queries and their relevant document contents (or IDs)
    test_data = [
        ("What is artificial intelligence?", ["doc_ai_intro", "doc_ai_applications"]),
        ("Benefits of electric cars", ["doc_electric_cars", "doc_vehicle_technology"]),
        ("Impact of climate change", ["doc_climate_science", "doc_environmental_impact"]),
    ]

    for query, relevant_docs in test_data:
        metrics = evaluate_query(query, relevant_docs, bm25_retriever, faiss_index, documents)
        print(f"Query: {query}")
        print(f"Metrics: {metrics}")
        print("-" * 40)

if __name__ == "__main__":
    run_evaluation()

