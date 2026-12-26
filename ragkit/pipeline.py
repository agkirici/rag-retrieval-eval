"""Retrieval pipeline that returns cited passages and declines when evidence is weak."""
from .chunk import chunk
from .index import BM25, CharNgram, rrf, tokens

METHODS = ("bm25", "ngram", "hybrid")


class Retriever:
    def __init__(self, documents, max_words=60):
        self.chunks = [c for d in documents for c in chunk(d["id"], d["text"], max_words)]
        texts = [c.text for c in self.chunks]
        self.bm25, self.ngram = BM25(texts), CharNgram(texts)

    def search(self, query, method="hybrid", k=5):
        if method not in METHODS:
            raise ValueError(f"unknown method: {method}")
        if method == "hybrid":
            ranked = rrf([self.bm25.search(query, 20), self.ngram.search(query, 20)], k=20)
        else:
            ranked = getattr(self, method).search(query, 20)
        return [(self.chunks[i], score) for i, score in ranked[:k]]

    def context(self, query, k=3, min_coverage=0.34):
        """Cited context for a language model prompt, or None when too few query words are found."""
        hits = self.search(query, "hybrid", k)
        wanted = set(tokens(query))
        found = wanted & {t for c, _ in hits for t in tokens(c.text)}
        if not wanted or len(found) / len(wanted) < min_coverage:
            return None
        return "\n".join(f"[{n}] ({c.doc_id}) {c.text}" for n, (c, _) in enumerate(hits, 1))
