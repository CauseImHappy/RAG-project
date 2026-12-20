import pytest
from src.query_enhancer import expand_synonyms, enhance_named_entities, enhance_query

def test_expand_synonyms_adds_related_terms():
    query = "fast car"
    expanded = expand_synonyms(query)
    # Expect query to contain original words plus synonyms like 'quick' or 'automobile'
    assert "fast" in expanded
    assert "car" in expanded
    assert any(syn in expanded for syn in ["quick", "automobile", "auto"])

def test_enhance_named_entities_adds_entities():
    query = "President of China"
    enhanced = enhance_named_entities(query)
    # 'China' should appear explicitly as a detected named entity in enhanced query
    assert "China" in enhanced

def test_enhance_query_combines_expansions():
    query = "economic growth in Asia"
    enhanced = enhance_query(query)
    # Enhanced query should contain original words and expansions from synonyms and entities
    assert "economic" in enhanced
    assert "growth" in enhanced
    assert "Asia" in enhanced
    # Check some common synonym or entity expansions (non-empty)
    assert len(enhanced) > len(query)

