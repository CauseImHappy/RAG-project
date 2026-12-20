import unittest
from ingestion import process_feed
from validation import validate_article, filter_and_validate_chunks

import os

class TestIngestionIntegration(unittest.TestCase):
    def test_process_feed_validations(self):
        # Replace with path to your local saved RSS feed file or use an actual testable RSS URL
        test_feed_url = "file://" + os.path.abspath("tests/sample_feed.xml")
        
        articles = process_feed(test_feed_url, max_articles=5)
        
        # All articles must be valid
        for article in articles:
            self.assertTrue(validate_article(article))

        # You can add more checks such as count or specific content validation

if __name__ == "__main__":
    unittest.main()

