"""Shared NLP steps, used by both training and the app so they always match."""
import re
import string
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

for pkg in ("stopwords", "wordnet"):
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# Keep negations: "not paid" and "paid" mean different things in a complaint
STOPWORDS = set(stopwords.words("english")) - {"no", "not", "nor"}
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def lemma(word):
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, "v"), "n")


@lru_cache(maxsize=200_000)
def stem(word):
    return stemmer.stem(word)


def pipeline_steps(text, method="lemmatization"):
    """Return every intermediate result so it can be shown step by step."""
    lower = str(text).lower()
    regex = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", lower)  # links, emails
    regex = re.sub(r"\bx{2,}\b", " ", regex)                      # XXXX masks
    regex = re.sub(r"\d+", " ", regex)                            # numbers
    no_punct = regex.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    no_punct = re.sub(r"[^a-z\s]", " ", no_punct)
    no_punct = re.sub(r"\s+", " ", no_punct).strip()
    tokens = no_punct.split()  # safe tokenizer once only letters and spaces remain
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    normalise = stem if method == "stemming" else lemma
    final = [normalise(t) for t in filtered]
    return {
        "1. Lowercasing": lower,
        "2. Regular expressions (links, masks, numbers)": regex,
        "3. Punctuation removal": no_punct,
        "4. Tokenization": tokens,
        "5. Stop-word removal": filtered,
        f"6. {method.title()}": final,
    }


def preprocess(text):
    return " ".join(pipeline_steps(text)["6. Lemmatization"])
