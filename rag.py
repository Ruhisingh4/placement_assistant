"""Simple retrieval for large document sets: split into chunks and rank them with BM25 (keyword search)."""
import math
import re
from collections import Counter

CHUNK_CHARS = 800
STOPWORDS = set("a an and are as at be by can do does for from how i if in is it me my of on or "
                "the to what when which who will with you your".split())


def words(text):
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in STOPWORDS]


def chunk(docs):
    """Return (file name, text) pieces. Each piece keeps the document's title line for context."""
    pieces = []
    for name, text in docs.items():
        title, _, body = text.partition("\n")
        current = ""
        for line in (body or title).splitlines():
            if current and len(current) + len(line) > CHUNK_CHARS:
                pieces.append((name, f"{title}\n{current.strip()}"))
                current = ""
            current += line + "\n"
        if current.strip():
            pieces.append((name, f"{title}\n{current.strip()}"))
    return pieces


def search(docs, query, top_k=5):
    """Return {file name: matching text} for the top_k best chunks."""
    pieces = chunk(docs)
    counts = [Counter(words(f"{name} {text}")) for name, text in pieces]
    average = sum(sum(c.values()) for c in counts) / max(len(counts), 1)
    in_how_many = Counter(w for c in counts for w in c)
    query_words = set(words(query))

    def score(c):
        length = sum(c.values())
        total = 0.0
        for w in query_words & set(c):
            idf = math.log(1 + (len(counts) - in_how_many[w] + 0.5) / (in_how_many[w] + 0.5))
            total += idf * c[w] * 2.5 / (c[w] + 1.5 * (0.25 + 0.75 * length / average))
        return total

    scored = sorted(((score(c), i) for i, c in enumerate(counts)), key=lambda x: -x[0])
    found = {}
    for value, i in scored[:top_k]:
        if value > 0:
            name, text = pieces[i]
            found[name] = f"{found[name]}\n{text}" if name in found else text
    return found
