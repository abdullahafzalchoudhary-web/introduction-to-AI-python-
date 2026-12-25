# introduction-to-AI-python-   
"""Week 2: Introduction to AI - Text Analysis (NLP) in Python
Sirf standard library. Ye seekhne ke liye chhote demo versions hain, real models nahi."""
import math
import re
from collections import Counter


def title(t):
    print(f"\n=== {t} ===")


# ---------- 1. Tokenization: text ko tokens mein todna ----------
def tokenize(text):
    return re.findall(r"[A-Za-z0-9'-]+", text)

title("Tokenization")
tokens = tokenize("We choose to go to the moon")
ids = {}
for t in tokens:
    ids.setdefault(t.lower(), len(ids) + 1)   # har naye word ko ek number
for t in tokens:
    print(ids[t.lower()], t)

# ---------- 2. Normalization: lowercase, punctuation hatana ----------
def normalize(text):
    return [t.lower() for t in tokenize(text)]

title("Normalization")
print(normalize("Mr Banks has worked in many banks."))
print("Note: 'Banks' (naam) aur 'banks' ka farq khatam ho gaya")

# ---------- 3. Stop word removal ----------
STOP = set("a an the it is are was to of in on and or for by we that this with as be has have "
           "can while like into from".split())

def remove_stop(tokens):
    return [t for t in tokens if t not in STOP]

title("Stop word removal")
print(remove_stop(normalize("The cat is on the roof and it is happy")))

# ---------- 4. N-grams ----------
def ngrams(tokens, n):
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]

title("N-grams")
words = normalize("natural language processing is fun")
print("Unigram:", ngrams(words, 1))
print("Bigram :", ngrams(words, 2))
print("Trigram:", ngrams(words, 3))

# ---------- 5. Stemming: word ka end kaatna ----------
def stem(word):
    for suffix in ("ing", "ful", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word

title("Stemming")
for w in ["powering", "powered", "powerful", "running"]:
    print(w, "->", stem(w))
print("Note: 'running' -> 'runn' (stemming hamesha sahi word nahi deta)")

# ---------- 6. Lemmatization: dictionary form ----------
LEMMAS = {"running": "run", "ran": "run", "better": "good", "businesses": "business",
          "models": "model", "decisions": "decision", "tasks": "task", "was": "be"}

def lemmatize(word):
    return LEMMAS.get(word, word)

title("Lemmatization")
for w in ["running", "better", "businesses"]:
    print(w, "->", lemmatize(w))

# ---------- 7. Parts of Speech (POS) tagging ----------
POS = {"the": "DET", "a": "DET", "student": "NOUN", "code": "NOUN", "writes": "VERB",
       "good": "ADJ", "quickly": "ADV"}

title("POS tagging")
print([(w, POS.get(w, "UNKNOWN")) for w in normalize("The student quickly writes good code")])

# ---------- 8. Language detection ----------
LANGS = {"English": {"the", "is", "and", "you", "are"},
         "Roman Urdu": {"hai", "aur", "ka", "ki", "mein", "ye", "kya"},
         "French": {"le", "la", "est", "et", "vous"}}

def detect_language(text):
    words = set(normalize(text))
    best = max(LANGS, key=lambda lang: len(words & LANGS[lang]))
    return best if words & LANGS[best] else "Unknown"

title("Language detection")
for s in ["The weather is nice and you know it", "Ye kitab aur qalam mera hai"]:
    print(s, "->", detect_language(s))

# ---------- 9. Entity detection ----------
ENTITIES = {"Microsoft": "Organization", "Lahore": "Place", "Pakistan": "Place", "Ali": "Person"}

title("Entity detection")
s = "Ali visited Microsoft office in Lahore on 12 March 2025"
found = [(w, ENTITIES[w]) for w in tokenize(s) if w in ENTITIES]
found += [(d, "Date") for d in re.findall(r"\d{1,2} [A-Z][a-z]+ \d{4}", s)]
print(found)

# ---------- 10. PII detection aur redaction ----------
def redact(text):
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    return re.sub(r"\b\d{4}-?\d{7}\b", "[PHONE]", text)

title("PII detection")
print(redact("Email ali@example.com ya call 0300-0000000"))

# ---------- 11. Frequency analysis ----------
TEXT = """AI in modern business delivers transformative benefits by enhancing efficiency,
decision-making, and customer experiences. Businesses can leverage AI to automate repetitive
tasks, freeing employees to focus on strategic work, while predictive analytics and machine
learning models enable data-driven decisions that improve accuracy and speed. AI-powered tools
like Copilot streamline workflows across marketing, finance, and operations, reducing costs and
boosting productivity. Additionally, intelligent applications personalize customer interactions,
driving engagement and loyalty. By embedding AI into core processes, businesses benefit from the
ability to innovate faster, adapt to market changes, and maintain a competitive edge in an
increasingly digital economy."""

def clean(text):
    text = text.replace("AI-powered", "AI powered")
    return [lemmatize(t) for t in remove_stop(normalize(text))]

title("Frequency analysis (key terms)")
for word, count in Counter(clean(TEXT)).most_common(5):
    print(word, count)

# ---------- 12. TF-IDF ----------
docs = ["Microsoft AI agent answers customer questions",
        "Microsoft AI agent writes Python code"]
tokenized = [normalize(d) for d in docs]

def tfidf(term, doc):
    tf = doc.count(term)
    df = sum(term in d for d in tokenized)
    return tf * math.log(len(tokenized) / df) if df else 0.0

title("TF-IDF")
for i, d in enumerate(tokenized, 1):
    print(f"Doc {i}:", {t: round(tfidf(t, d), 2) for t in d})

# ---------- 13. Bag-of-words + Naive Bayes ----------
class NaiveBayes:
    def fit(self, data):
        self.words, self.docs = {}, Counter()
        for text, label in data:
            self.docs[label] += 1
            self.words.setdefault(label, Counter()).update(normalize(text))
        self.vocab = set().union(*self.words.values())
        return self

    def predict(self, text):
        def score(label):
            total = sum(self.words[label].values())
            s = math.log(self.docs[label] / sum(self.docs.values()))
            for w in normalize(text):
                if w in self.vocab:
                    s += math.log((self.words[label][w] + 1) / (total + len(self.vocab)))
            return s
        return max(self.docs, key=score)

title("Text classification: Spam filter")
spam = NaiveBayes().fit([
    ("miracle cure lose weight fast", "spam"), ("anti-aging miracle buy now", "spam"),
    ("class is at 9 am tomorrow", "not spam"), ("please submit your assignment", "not spam")])
for s in ["buy miracle cure now", "submit assignment tomorrow"]:
    print(s, "->", spam.predict(s))

title("Sentiment analysis")
senti = NaiveBayes().fit([
    ("I love this great product", "positive"), ("excellent and amazing service", "positive"),
    ("I hate this bad product", "negative"), ("terrible and poor service", "negative")])
for s in ["great service", "bad and terrible"]:
    print(s, "->", senti.predict(s))

# ---------- 14. Text summarization ----------
def summarize(text, n=2):
    freq = Counter(clean(text))
    sentences = re.split(r"(?<=\.)\s+", " ".join(text.split()))
    def score(s):
        w = clean(s)
        return sum(freq[x] for x in w) / max(len(w), 1)
    top = sorted(sentences, key=score, reverse=True)[:n]
    return " ".join(s for s in sentences if s in top)

title("Summarization")
print(summarize(TEXT))

# ---------- 15. Semantic models: Embeddings ----------
# Haath se banaye hue vectors. Real models (Word2Vec, GloVe) inhein data se seekhte hain.
EMB = {"dog": [0.9, 0.8, 0.1], "puppy": [0.85, 0.9, 0.1], "car": [0.1, 0.1, 0.95]}

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))

title("Embeddings similarity")
print("dog vs puppy:", round(cosine(EMB["dog"], EMB["puppy"]), 3))
print("dog vs car  :", round(cosine(EMB["dog"], EMB["car"]), 3))

# ---------- 16. Attention: context ka asar ----------
def attention(query, vectors):
    scores = [math.exp(sum(q * v for q, v in zip(query, vec))) for vec in vectors]
    weights = [s / sum(scores) for s in scores]          # softmax
    context = [sum(w * vec[i] for w, vec in zip(weights, vectors)) for i in range(len(query))]
    return weights, context

title("Attention")
weights, context = attention(EMB["dog"], list(EMB.values()))
for word, w in zip(EMB, weights):
    print(f"'dog' ka '{word}' par attention: {w:.2f}")
print("Contextual vector:", [round(x, 2) for x in context])
