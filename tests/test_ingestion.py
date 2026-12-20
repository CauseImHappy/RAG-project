import feedparser
import requests
import logging
import logging.config
import yaml

from validation import validate_article, filter_and_validate_chunks

logging.config.fileConfig('config/logging.conf') 
logger = logging.getLogger(__name__)

def load_rss_feeds_config(path='config/rss_feeds.yml'):
    """Load RSS feed URLs and parameters from YAML config file."""
    try:
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return config.get('feeds', [])
    except Exception as e:
        logger.error(f"Error loading config {path}: {e}")
        return []

def fetch_feed_entries(feed_url, max_articles=5, timeout=10):
    """Fetch and parse RSS feed, return a list of articles as dicts."""
    try:
        response = requests.get(feed_url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"HTTP error fetching feed {feed_url}: {e}")
        return []

    feed = feedparser.parse(response.content)
    if feed.bozo:
        logger.error(f"Failed to parse feed {feed_url}: {feed.bozo_exception}")
        return []

    logger.info(f"Fetched {len(feed.entries)} entries from {feed_url}")
    articles = []
    for entry in feed.entries[:max_articles]:
        articles.append({
            'title': entry.get('title', '').strip(),
            'link': entry.get('link', '').strip(),
            'published': entry.get('published', '').strip(),
            'summary': entry.get('summary', '').strip()
        })
    return articles

if __name__ == "__main__":
    # Example usage: load feeds from config or define here
    # feeds = load_rss_feeds_config()
    # For now, just one feed hardcoded for testing
    feed_url = "https://www.scmp.com/rss"
    articles = fetch_feed_entries(feed_url, max_articles=10)  # increase max articles here if needed
    for a in articles:
        logger.info(f"Title: {a['title']} | Published: {a['published']}")

