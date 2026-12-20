import spacy
from nltk.corpus import wordnet

nlp = spacy.load("en_core_web_sm")

def expand_synonyms(query):
    tokens = query.split()
    expanded = set(tokens)
    for word in tokens:
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                expanded.add(lemma.name().replace('_', ' '))
    return " ".join(expanded)

def enhance_named_entities(query):
    doc = nlp(query)
    entities = [ent.text for ent in doc.ents]
    # Here you can add more aliases or related terms per entity as needed
    return query + " " + " ".join(entities)

def enhance_query(query):
    query = expand_synonyms(query)
    query = enhance_named_entities(query)
    # Add more expansions or classification-driven enhancements
    return query

