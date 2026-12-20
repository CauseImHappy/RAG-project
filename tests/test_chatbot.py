"""Unit tests for the chatbot's retrieval and generation steps. No network or API key needed."""
from types import SimpleNamespace

from src.chatbot import NewsIndex, answer_question, article_to_chunks, build_prompt

VOCAB = ["election", "vote", "football", "goal", "inflation", "prices", "storm", "rain"]


def fake_embed(text):
    words = text.lower().split()
    return [float(sum(w.startswith(v) for w in words)) + 0.01 for v in VOCAB]


def fake_embed_batch(texts):
    return [fake_embed(t) for t in texts]


def make_doc(i, title, content, source="BBC News"):
    return {"id": f"doc{i}", "title": title, "link": f"https://example.com/{i}",
            "published": "today", "source": source, "content": content}


DOCS = [
    make_doc(1, "Election results", "The election vote count finished overnight with high turnout."),
    make_doc(2, "Cup final", "A late football goal decided the cup final.", source="NPR News"),
    make_doc(3, "Inflation falls", "Inflation eased as food prices dropped last month."),
    make_doc(4, "Storm warning", "A storm will bring heavy rain to the coast.", source="NPR News"),
]


class FakeClient:
    def __init__(self):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text="Prices fell [1].")


def build_index():
    return NewsIndex(DOCS, embed_batch=fake_embed_batch, embed_query=fake_embed)


def test_search_ranks_relevant_doc_first():
    results = build_index().search("what happened with inflation and prices", top_k=2)
    assert len(results) == 2
    assert results[0][1]["id"] == "doc3"


def test_search_works_across_sources():
    index = build_index()
    assert index.search("football goal", top_k=1)[0][1]["source"] == "NPR News"
    assert index.search("election vote", top_k=1)[0][1]["source"] == "BBC News"


def test_build_prompt_numbers_excerpts():
    user = build_prompt("Q?", DOCS[:2])
    assert "[1] Election results (BBC News, today)" in user
    assert "[2] Cup final (NPR News, today)" in user
    assert user.endswith("Question: Q?")


def test_answer_question_sends_retrieved_context_to_llm():
    client = FakeClient()
    result = answer_question("inflation prices", build_index(), top_k=2, client=client)
    assert result["answer"] == "Prices fell [1]."
    assert result["sources"][0]["title"] == "Inflation falls"
    call = client.calls[0]
    assert "Inflation eased" in call["contents"]
    assert "news assistant" in call["config"].system_instruction


def test_short_article_kept_as_single_chunk():
    tokenizer = SimpleNamespace(encode=lambda text: text.split())  # one token per word
    article = {"title": "T", "link": "https://example.com/a", "published": "", "content": "Short summary."}
    chunks = article_to_chunks(article, "BBC News", tokenizer)
    assert [c["content"] for c in chunks] == ["Short summary."]
    assert chunks[0]["id"] == "https://example.com/a#0"


def test_gemini_embedding_request(monkeypatch):
    from src import gemini_client

    captured = {}

    def embed_content(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2]) for _ in kwargs["contents"]])

    fake = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    monkeypatch.setattr(gemini_client, "get_client", lambda: fake)

    assert gemini_client.generate_batch_embeddings(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert captured["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert gemini_client.generate_embedding("q") == [0.1, 0.2]
    assert captured["config"].task_type == "RETRIEVAL_QUERY"


def test_missing_key_gives_clear_error(monkeypatch):
    import pytest
    from src import gemini_client

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    gemini_client.get_client.cache_clear()
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_client.get_client()


class FlakyModels:
    """Fake client whose models fail with the given HTTP codes before succeeding."""

    def __init__(self, failures):
        self.failures = failures  # model name -> list of error codes to raise, in order
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, model, contents, config):
        from google.genai import errors

        self.calls.append(model)
        queue = self.failures.get(model, [])
        if queue:
            code = queue.pop(0)
            raise errors.APIError(code, {"error": {"code": code, "message": "fake", "status": "X"}})
        return SimpleNamespace(text=f"answer from {model}")


def test_generate_text_retries_busy_model():
    from src.gemini_client import generate_text

    client = FlakyModels({"main": [503]})
    out = generate_text("p", client=client, model="main", fallbacks=["backup"], sleep=lambda s: None)
    assert out == "answer from main"
    assert client.calls == ["main", "main"]


def test_generate_text_falls_back_when_model_stays_busy():
    from src.gemini_client import generate_text

    client = FlakyModels({"main": [503, 503, 503], "missing": [404]})
    out = generate_text("p", client=client, model="main", fallbacks=["missing", "backup"], sleep=lambda s: None)
    assert out == "answer from backup"
    assert client.calls == ["main", "main", "main", "missing", "backup"]


def test_generate_text_raises_generation_error_when_all_fail():
    import pytest
    from src.gemini_client import GenerationError, generate_text

    client = FlakyModels({"main": [429] * 3, "backup": [503] * 3})
    with pytest.raises(GenerationError):
        generate_text("p", client=client, model="main", fallbacks=["backup"], sleep=lambda s: None)
