from rank_bm25 import BM25Okapi
import re

def preprocess(text):
    """
    Simple tokenization and normalization:
    - Lowercasing
    - Remove punctuation
    - Split on whitespace
    """
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation
    tokens = text.split()
    return tokens

class BM25Retriever:
    def __init__(self, documents):
        # preprocess documents for BM25
        self.docs = documents
        self.tokenized_corpus = [preprocess(doc['content']) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query, top_k=5):
        tokenized_query = preprocess(query)
        results = self.bm25.get_top_n(tokenized_query, self.docs, n=top_k)
        return results

if __name__ == "__main__":
    # Example usage with your articles loaded elsewhere
    # For demo, using example corpus
    corpus = [
        "Breaking news about the stock market crash.",
        "Sports update: Local team wins championship.",
        "Technology trends in artificial intelligence.",
        "Economy forecast predicts growth next year.",
        "Health tips for the busy professional."
    ]

    retriever = BM25Retriever(corpus)

    query = "latest news on AI technology"
    results = retriever.search(query, top_k=3)

    print(f"Query: {query}\nTop matches:\n")
    for idx, doc in enumerate(results, 1):
        print(f"{idx}. {doc}")

