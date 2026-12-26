"""Ranking metrics over documents, so chunk size does not change what counts as correct."""
import math


def ranked_docs(hits):
    seen = []
    for c, _ in hits:
        if c.doc_id not in seen:
            seen.append(c.doc_id)
    return seen


def metrics(ranked, relevant, k):
    top = ranked[:k]
    recall = len(set(top) & relevant) / len(relevant)
    rr = next((1 / i for i, d in enumerate(top, 1) if d in relevant), 0.0)
    dcg = sum(1 / math.log2(i + 1) for i, d in enumerate(top, 1) if d in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return {"recall": recall, "mrr": rr, "ndcg": dcg / ideal}


def evaluate(retriever, questions, method, k=3):
    totals = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    for q in questions:
        got = metrics(ranked_docs(retriever.search(q["question"], method, k * 4)), set(q["relevant"]), k)
        for name, value in got.items():
            totals[name] += value
    return {name: value / len(questions) for name, value in totals.items()}
