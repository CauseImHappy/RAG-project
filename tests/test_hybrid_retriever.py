import pytest
from src.hybrid_retriever import load_corpus, BM25Retriever, load_faiss_index, hybrid_search

@pytest.fixture(scope="module")
def setup_retrievers():
    documents = load_corpus()
    bm25_retriever = BM25Retriever(documents)
    faiss_index = load_faiss_index()
    return documents, bm25_retriever, faiss_index

def test_hybrid_search_returns_results(setup_retrievers):
    documents, bm25_retriever, faiss_index = setup_retrievers
    query = "latest artificial intelligence breakthroughs"
    results = hybrid_search(query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=5)

    assert results, "Hybrid search did not return results"
    assert len(results) <= 5, "Returned more results than top_k"

    for score, doc in results:
        assert isinstance(score, float), "Score is not a float"
        assert isinstance(doc, dict), "Document should be dict with 'id' and 'content'"
        assert 'id' in doc and 'content' in doc

def test_results_relevance_example(setup_retrievers):
    documents, bm25_retriever, faiss_index = setup_retrievers
    query = "stock market crash news"
    results = hybrid_search(query, bm25_retriever, faiss_index, documents, alpha=0.5, top_k=3)

    keywords = ["stock", "market", "crash", "financial", "economic"]
    combined_text = " ".join(doc['content'].lower() for _, doc in results)
    assert any(keyword in combined_text for keyword in keywords), "No relevant keyword found in results"

