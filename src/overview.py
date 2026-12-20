import feedparser
import logging
import logging.config

logging.config.fileConfig('config/logging.conf') 

logger = logging.getLogger(__name__)

def fetch_feed_entries(feed_url, max_articles=5):
    feed = feedparser.parse(feed_url)

    if feed.bozo: #to debug error: 0 entries
        logger.error(f"Failed to parse feed: {feed.bozo_exception}")
        return []

    logger.info(f"Fetched {len(feed.entries)} entries from {feed_url}")
    articles = []
    for entry in feed.entries[:max_articles]:
        articles.append({
            'title': entry.get('title'),
            'link': entry.get('link'),
            'published': entry.get('published'),
            'summary': entry.get('summary')
        })
    return articles

if __name__ == "__main__":
    feed_url = "http://feeds.bbci.co.uk/news/rss.xml"
    articles = fetch_feed_entries(feed_url)
    for a in articles:
        logger.info(f"Title: {a['title']}")

