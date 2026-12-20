import requests
import feedparser
import logging
from newspaper import Article
from .validation import filter_and_validate_chunks, IngestionStats, validate_article

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def fetch_rss_feed(feed_url, timeout=10):
    """
    Fetches the RSS feed XML from the given URL with timeout handling.
    """
    try:
        response = requests.get(feed_url, timeout=timeout)
        response.raise_for_status()  # Raise HTTPError for bad responses
        return response.content  # raw XML content
    except requests.RequestException as e:
        logger.error(f"Error fetching RSS feed {feed_url}: {e}")
        return None

def parse_feed_content(raw_xml):
    """
    Parses the RSS XML and returns a list of feed entries (articles).
    """
    feed = feedparser.parse(raw_xml)

    if feed.bozo:
        logger.error(f"Malformed feed during parsing: {feed.bozo_exception}")
        return []

    return feed.entries

def validate_article(article):
    required_fields = ['title', 'published', 'content']
    for field in required_fields:
        if not article.get(field):
            logger.warning(f"Article missing {field}, skipping")
            return False
    return True

def extract_article_data(entries):
    """
    Extracts key fields from feed entries into a list of dicts.
    """
    articles = []
    for entry in entries:
        article = {
            'title': entry.get('title', '').strip(),
            'link': entry.get('link', '').strip(),
            'published': entry.get('published', ''),
            'summary': entry.get('summary', '').strip()
        }
        articles.append(article)
    return articles

def fetch_full_article_text(article_url):
    """
    Attempts to scrape full article content using newspaper3k.
    """
    try:
        article = Article(article_url)
        article.download()
        article.parse()
        return article.text
    except Exception as e:
        logger.error(f"Failed to fetch full article content for {article_url}: {e}")
        return None

def process_feed(feed_url, max_articles=5, timeout=10):
    raw_xml = fetch_rss_feed(feed_url, timeout)
    if not raw_xml:
        return []

    entries = parse_feed_content(raw_xml)
    if not entries:
        logger.warning(f"No entries found in feed: {feed_url}")
        return []

    articles_meta = extract_article_data(entries[:max_articles])

    # Enrich articles with full content if possible
    for article in articles_meta:
        full_text = fetch_full_article_text(article['link'])
        article['content'] = full_text if full_text else article['summary']

    # Validate articles, keep only valid ones
    valid_articles = [a for a in articles_meta if validate_article(a)]

    return valid_articles


if __name__ == "__main__":
    from validation import filter_and_validate_chunks, IngestionStats, validate_article
    from chunking import chunk_text
    import tiktoken

    test_feed_url = "http://feeds.bbci.co.uk/news/rss.xml"
    # test_feed_url = "https://feeds.npr.org/1001/rss.xml"
    max_articles = 11

    stats = IngestionStats()
    tokenizer = tiktoken.encoding_for_model("gpt-4")

    articles = process_feed(test_feed_url, max_articles=max_articles)

    for idx, article in enumerate(articles, 1):
        print(f"Article {idx}: {article['title']}")
        print(f"Published: {article['published']}")
        print(f"Link: {article['link']}")
        print(f"Content:\n{article['content']}\n")
        print("-" * 80)

    stats.total_articles += len(articles)

    for article in articles:
        chunks = chunk_text(article['content'], tokenizer, max_tokens=512, overlap=50)
        stats.total_chunks += len(chunks)

        filtered = filter_and_validate_chunks(chunks, tokenizer)
        stats.filtered_chunks += len(chunks) - len(filtered)

    stats.log()

    # Display chunks for first article as example
    if articles:
        first_article_chunks = filter_and_validate_chunks(
            chunk_text(articles[0]['content'], tokenizer, max_tokens=512, overlap=50),
            tokenizer
        )
        for i, chunk in enumerate(first_article_chunks, 1):
            print(f"Chunk {i}:")
            print(chunk)
            print("="*40)
