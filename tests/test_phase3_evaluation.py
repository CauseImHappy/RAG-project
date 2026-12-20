import pytest
from src.hybrid_retriever import load_corpus, BM25Retriever, load_faiss_index, hybrid_search
from src.query_enhancer import enhance_query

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

@pytest.fixture(scope="module")
def setup_retrievers():
    documents = load_corpus()
    bm25_retriever = BM25Retriever(documents)
    faiss_index = load_faiss_index()
    return documents, bm25_retriever, faiss_index

def test_phase3_retrieval_evaluation(setup_retrievers):
    documents, bm25_retriever, faiss_index = setup_retrievers

    # Example test queries with relevant document IDs (modify to actual IDs from your corpus)
    test_data = [
        ("artificial intelligence breakthroughs", ["url_or_id_of_relevant_doc1", "url_or_id_of_relevant_doc2"]),
        ("electric cars benefits", ["url_or_id_of_relevant_doc3"]),
        ("climate change impact", ["url_or_id_of_relevant_doc4", "url_or_id_of_relevant_doc5"]),
    ]

    top_k = 5
    for query, relevant_ids in test_data:
        # Raw query retrieval
        raw_results = hybrid_search(query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=top_k)
        raw_docs = [doc['id'] for _, doc in raw_results]

        # Enhanced query retrieval
        enhanced_query = enhance_query(query)
        enhanced_results = hybrid_search(enhanced_query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=top_k)
        enhanced_docs = [doc['id'] for _, doc in enhanced_results]

        # Compute metrics
        raw_prec = precision_at_k(raw_docs, relevant_ids, top_k)
        enhanced_prec = precision_at_k(enhanced_docs, relevant_ids, top_k)
        raw_rec = recall_at_k(raw_docs, relevant_ids, top_k)
        enhanced_rec = recall_at_k(enhanced_docs, relevant_ids, top_k)
        raw_mrr = mean_reciprocal_rank(raw_docs, relevant_ids)
        enhanced_mrr = mean_reciprocal_rank(enhanced_docs, relevant_ids)

        print(f"Query: {query}")
        print(f"Raw Precision@{top_k}: {raw_prec:.2f}, Enhanced Precision@{top_k}: {enhanced_prec:.2f}")
        print(f"Raw Recall@{top_k}: {raw_rec:.2f}, Enhanced Recall@{top_k}: {enhanced_rec:.2f}")
        print(f"Raw MRR: {raw_mrr:.2f}, Enhanced MRR: {enhanced_mrr:.2f}")
        print("-" * 40)

        # Basic assertions to ensure enhanced >= raw precision and recall (you can relax or remove)
        assert enhanced_prec >= raw_prec, "Enhanced precision should be >= raw precision"
        assert enhanced_rec >= raw_rec, "Enhanced recall should be >= raw recall"


