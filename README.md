# NLP_LAB

# NLP Practical Programs

## Natural Language Processing Using Python

### 1. Ambiguity Resolution
```python
sentence = "He went to the bank to deposit money"

if "money" in sentence or "deposit" in sentence:
    print("Bank means Financial Institution")
else:
    print("Bank means River Side")
```

### 2. Tokenization, POS Tagging and NER
```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Rahul lives in Pune and works at Google.")

print("Tokens:")
for token in doc:
    print(token.text)

print("\nPOS Tags:")
for token in doc:
    print(token.text, token.pos_)

print("\nNamed Entities:")
for ent in doc.ents:
    print(ent.text, ent.label_)
```

### 3. Morphological Parser Using FST
```python
def fst(word, suffix):
    if suffix == "plural":
        return word + "s"
    elif suffix == "past":
        return word + "ed"
    elif suffix == "ing":
        return word + "ing"

print("Plural:", fst("book", "plural"))
print("Past:", fst("walk", "past"))
print("Ing:", fst("play", "ing"))
```

### 4. Bigram and Trigram Language Model
```python
text = "I love natural language processing"
words = text.split()

print("Bigram:")
for i in range(len(words)-1):
    print(words[i], words[i+1])

print("\nTrigram:")
for i in range(len(words)-2):
    print(words[i], words[i+1], words[i+2])
```

### 5. Word Sense Disambiguation Using Lesk
```python
import nltk
from nltk.wsd import lesk

nltk.download('wordnet')
nltk.download('omw-1.4')

sentence = "He deposited money in the bank"
meaning = lesk(sentence.split(), 'bank')

if meaning:
    print("Meaning:", meaning.definition())
else:
    print("Meaning not found")
```

### 6. Semantic Role Identification Using Dependency Parsing
```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Ram cut the apple with a knife")

for token in doc:
    if token.dep_ == "nsubj":
        print("Agent:", token.text)
    elif token.dep_ in ["dobj", "obj"]:
        print("Patient:", token.text)
    elif token.dep_ == "pobj":
        print("Instrument:", token.text)
```

### 7. TextRank for Text Summarization
```python
import nltk
import networkx as nx

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('punkt_tab')

text = """
AI is changing the world.
AI is used in healthcare and education.
Machine learning is a part of AI.
AI helps computers learn from data.
Technology makes work easier.
"""

sentences = nltk.sent_tokenize(text)

vectorizer = TfidfVectorizer()
matrix = vectorizer.fit_transform(sentences)

similarity = cosine_similarity(matrix)
graph = nx.from_numpy_array(similarity)
scores = nx.pagerank(graph)

ranked = sorted(scores, key=scores.get, reverse=True)

for i in ranked[:2]:
    print(sentences[i])
```

### Requirements
```bash
pip install nltk spacy scikit-learn networkx
python -m spacy download en_core_web_sm
```

### Author
**Reva Rao**
