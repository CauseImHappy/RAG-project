# RAG news chatbot

Answers questions about current news from BBC and NPR. It ingests the RSS feeds in
`config/rss_feeds.yml`, scrapes and chunks the articles, retrieves the most relevant
chunks with hybrid search (BM25 + FAISS vectors over Gemini embeddings), and has a
Gemini model answer from those chunks with numbered citations. 
The aim is to reduce LLM hallucinations by grounding every answer in retrieved, up-to-date source text instead of the model's training data. The model is told to answer only from the supplied chunks and to say when they don't contain the answer, and each claim is cited back to the original article so readers can verify it.

## Setup

```
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # only needed for query_enhancer
```

### Get a free Gemini API key

1. Go to [Google AI Studio](https://aistudio.google.com/apikey) and sign in with a Google account.
2. Click **Create API key** and copy it. The free tier needs no credit card.
3. Set it as an environment variable (never paste it into the code):

```
export GEMINI_API_KEY=your-key-here        # macOS / Linux
setx GEMINI_API_KEY "your-key-here"        # Windows (open a new terminal afterwards)
```

Free-tier limits per model are listed at https://aistudio.google.com/rate-limit.
Optional settings (models, embedding size) are in `.env.example`. If the chat model is
busy (HTTP 503/429), the chatbot retries with backoff and then falls back to the models in
`GEMINI_FALLBACK_MODELS`. To use a different main model, set `GEMINI_CHAT_MODEL`.

## Run the chatbot

```
python -m src.chatbot
```

## Tests

```
pytest tests/test_chatbot.py
```
