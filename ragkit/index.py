"""Two retrievers built from scratch (BM25 and character n-gram cosine) and their fusion."""
import math
import re
from collections import Counter, defaultdict

STOP = set("a an and are as at be by for from how in is it of on or that the to was what when which who why with".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.lengths) / max(len(texts), 1) or 1.0
        self.postings = defaultdict(list)
        for i, counts in enumerate(self.tf):
            for term, n in counts.items():
                self.postings[term].append((i, n))

    def search(self, query, k=10):
        scores = defaultdict(float)
        total = len(self.tf)
        for term in set(tokens(query)):
            hits = self.postings.get(term, [])
            idf = math.log(1 + (total - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, n in hits:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += idf * n * (self.k1 + 1) / (n + norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


class CharNgram:
    """TF-IDF over character n-grams: tolerant of typos and word endings."""

    def __init__(self, texts, n=4):
        self.n = n
        grams = [self._grams(t) for t in texts]
        df = Counter(g for c in grams for g in c)
        self.idf = {g: math.log((1 + len(texts)) / (1 + d)) + 1 for g, d in df.items()}
        self.vectors = [self._weigh(c) for c in grams]

    def _grams(self, text):
        s = " " + " ".join(tokens(text)) + " "
        return Counter(s[i:i + self.n] for i in range(len(s) - self.n + 1))

    def _weigh(self, counts):
        v = {g: (1 + math.log(c)) * self.idf[g] for g, c in counts.items() if g in self.idf}
        length = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / length for g, x in v.items()}

    def search(self, query, k=10):
        q = self._weigh(self._grams(query))
        scores = [(i, sum(w * v.get(g, 0.0) for g, w in q.items())) for i, v in enumerate(self.vectors)]
        return sorted((s for s in scores if s[1] > 0), key=lambda x: (-x[1], x[0]))[:k]


def rrf(rankings, k=10, constant=60):
    """Reciprocal rank fusion: combine ranked lists without comparing their score scales."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking, 1):
            scores[i] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
