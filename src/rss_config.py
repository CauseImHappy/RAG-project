import yaml
import logging

logger = logging.getLogger(__name__)

def load_rss_feeds_config(path='config/rss_feeds.yml'):
    """
    Loads RSS feed configurations from a YAML file.

    Args:
      path (str): Path to the YAML config file

    Returns:
      list of dict: List of feed configurations if successful, else empty list
    """
    try:
        with open(path, 'r') as file:
            config = yaml.safe_load(file)
            feeds = config.get('feeds', [])
            logger.info(f"Loaded {len(feeds)} feeds from {path}")
            return feeds
    except FileNotFoundError:
        logger.error(f"Config file not found: {path}")
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML config file: {e}")
    except Exception as e:
        logger.error(f"Unexpected error loading config: {e}")
    return []

# Example usage
if __name__ == "__main__":
    feeds = load_rss_feeds_config()
    for feed in feeds:
        print(f"Feed Name: {feed.get('name')}, URL: {feed.get('url')}")

