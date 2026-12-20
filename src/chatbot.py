"""
News chatbot: the generation step of the RAG pipeline.

1. Ingest articles from every feed in config/rss_feeds.yml.
2. Chunk and validate them, then embed the chunks with Gemini embeddings.
3. For each question, retrieve the best chunks with hybrid search
   (BM25 keywords + FAISS vectors).
4. Send those chunks to a Gemini model, which answers
   using only those sources and cites them.

Run it with:  python -m src.chatbot
"""
import logging

import faiss
import numpy as np
import tiktoken

from .gemini_client import GenerationError, generate_batch_embeddings, generate_embedding, generate_text
from .bm25_retriever import BM25Retriever, preprocess
from .chunking import chunk_text
from .rss_config import load_rss_feeds_config
from .validation import filter_and_validate_chunks

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32

SYSTEM_PROMPT = (
    "You are a news assistant. Answer the user's question using only the numbered "
    "news excerpts provided. Cite the excerpts you use like [1] or [2]. If the "
    "excerpts do not contain the answer, say you could not find it in the current news."
)


# ---------- Ingestion ----------

def load_documents(feeds=None, max_tokens=512, overlap=50):
    """Fetch every configured feed and return validated chunks with their source metadata."""
    from .ingestion import process_feed  # imported here so tests don't need newspaper3k

    feeds = feeds if feeds is not None else load_rss_feeds_config()
    tokenizer = tiktoken.encoding_for_model("gpt-4")
    documents = []
    for feed in feeds:
        articles = process_feed(
            feed["url"],
            max_articles=feed.get("max_articles", 10),
            timeout=feed.get("timeout_secs", 10),
        )
        logger.info(f"{feed.get('name', feed['url'])}: {len(articles)} articles")
        for article in articles:
            documents.extend(article_to_chunks(article, feed.get("name", ""), tokenizer, max_tokens, overlap))
    return documents


def article_to_chunks(article, source, tokenizer, max_tokens=512, overlap=50):
    chunks = chunk_text(article["content"], tokenizer, max_tokens=max_tokens, overlap=overlap)
    valid = filter_and_validate_chunks(chunks, tokenizer)
    if not valid and chunks:
        # Short articles (e.g. summary-only) fall under the minimum chunk size; keep them whole.
        valid = chunks[:1]
    return [
        {
            "id": f"{article['link']}#{i}",
            "title": article["title"],
            "link": article["link"],
            "published": article.get("published", ""),
            "source": source,
            "content": chunk,
        }
        for i, chunk in enumerate(valid)
    ]


# ---------- Retrieval ----------

def normalize_scores(scores):
    lo, hi = min(scores), max(scores)
    return [(s - lo) / (hi - lo) if hi > lo else 0.0 for s in scores]


def _normalize_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


class NewsIndex:
    """Holds the chunks with matching BM25 and FAISS indexes, so positions always line up."""

    def __init__(self, documents, embed_batch=generate_batch_embeddings, embed_query=generate_embedding):
        if not documents:
            raise ValueError("No documents to index")
        self.documents = documents
        self.embed_query = embed_query
        self.bm25 = BM25Retriever(documents)

        vectors = []
        texts = [d["content"] for d in documents]
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(embed_batch(texts[start:start + EMBED_BATCH_SIZE]))
        matrix = _normalize_rows(np.array(vectors, dtype="float32"))
        # Inner product on normalized vectors is cosine similarity.
        self.faiss = faiss.IndexFlatIP(matrix.shape[1])
        self.faiss.add(matrix)

    def search(self, query, top_k=5, alpha=0.5):
        """Hybrid search: alpha weights the vector score, (1 - alpha) the BM25 score."""
        n = len(self.documents)
        bm25_scores = normalize_scores(list(self.bm25.bm25.get_scores(preprocess(query))))

        query_vec = _normalize_rows(np.array([self.embed_query(query)], dtype="float32"))
        sims, idxs = self.faiss.search(query_vec, n)
        dense = [0.0] * n
        for sim, idx in zip(sims[0], idxs[0]):
            if idx >= 0:
                dense[idx] = float(sim)
        dense_scores = normalize_scores(dense)

        combined = [
            (alpha * dense_scores[i] + (1 - alpha) * bm25_scores[i], self.documents[i])
            for i in range(n)
        ]
        combined.sort(key=lambda pair: pair[0], reverse=True)
        return combined[:top_k]


# ---------- Generation ----------

def build_prompt(question, contexts):
    excerpts = "\n\n".join(
        f"[{i}] {doc['title']} ({doc['source']}, {doc['published']})\n{doc['content']}"
        for i, doc in enumerate(contexts, 1)
    )
    return f"News excerpts:\n\n{excerpts}\n\nQuestion: {question}"


def generate_answer(question, contexts, client=None):
    return generate_text(build_prompt(question, contexts), system_instruction=SYSTEM_PROMPT, client=client)


def answer_question(question, index, top_k=5, client=None):
    """Retrieve the top chunks for a question and return the answer plus its sources."""
    contexts = [doc for _, doc in index.search(question, top_k=top_k)]
    answer = generate_answer(question, contexts, client=client)
    return {
        "answer": answer,
        "sources": [{"n": i, "title": d["title"], "link": d["link"], "source": d["source"]}
                    for i, d in enumerate(contexts, 1)],
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    for noisy in ("httpx", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    print("Fetching and indexing the latest news...")
    index = NewsIndex(load_documents())
    print(f"Indexed {len(index.documents)} chunks. Ask a question (empty line to quit).")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            break
        try:
            result = answer_question(question, index)
        except GenerationError:
            print("\nBot: Gemini is busy right now and no backup model answered. Please try again in a minute.")
            continue
        except Exception as e:
            logger.exception("Failed to answer")
            print(f"\nBot: Sorry, something went wrong ({e}). Please try again.")
            continue
        print(f"\nBot: {result['answer']}\n\nSources:")
        for s in result["sources"]:
            print(f"  [{s['n']}] {s['title']} ({s['source']}) {s['link']}")


if __name__ == "__main__":
    main()
