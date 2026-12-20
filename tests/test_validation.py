import unittest
from validation import validate_article, is_valid_chunk, is_duplicate, filter_and_validate_chunks
import tiktoken

class TestValidation(unittest.TestCase):
    def setUp(self):
        self.tokenizer = tiktoken.encoding_for_model("gpt-4")

    def test_validate_article_all_fields_present(self):
        article = {
            'title': "Sample Title",
            'published': "2025-08-22",
            'content': "This is some article content."
        }
        self.assertTrue(validate_article(article))

    def test_validate_article_missing_fields(self):
        article = {
            'title': "Sample Title",
            'published': "",
            'content': "Content here"
        }
        self.assertFalse(validate_article(article))

    def test_is_valid_chunk_min_tokens(self):
        text = "Hello " * 60  # enough tokens
        self.assertTrue(is_valid_chunk(text, min_tokens=50, tokenizer=self.tokenizer))
        
        text_short = "Hi"  # too short
        self.assertFalse(is_valid_chunk(text_short, min_tokens=50, tokenizer=self.tokenizer))

    def test_is_duplicate_detection(self):
        seen = set()
        text = "Duplicate chunk"
        self.assertFalse(is_duplicate(text, seen))
        self.assertTrue(is_duplicate(text, seen))

    def test_filter_and_validate_chunks(self):
        chunks = [
            "This chunk has enough tokens. " * 10,
            "Short chunk",
            "This chunk has enough tokens. " * 10,
        ]
        filtered = filter_and_validate_chunks(chunks, self.tokenizer, min_tokens=10)
        self.assertEqual(len(filtered), 1)  # second is too short, third is duplicate

if __name__ == "__main__":
    unittest.main()

