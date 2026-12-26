# rag-retrieval-eval

The retrieval half of a retrieval-augmented generation (RAG) system, written from scratch in Python with no dependencies, plus the evaluation that shows whether it works.

- Sentence-aligned chunking with overlap
- BM25 and character n-gram TF-IDF retrievers
- Reciprocal rank fusion of the two
- Cited context for a language model prompt, with a refusal when too few query words are found
- recall@k, MRR and nDCG on labelled questions

## Run

```bash
python3 -m ragkit ask "How long are backups kept?"
python3 -m ragkit eval
python3 -m unittest
```

## Results (recall@3)

| Questions | BM25 | Char n-gram | Hybrid |
|---|---|---|---|
| 8 keyword questions | 1.000 | 1.000 | 1.000 |
| 6 misspelled queries | 0.333 | 1.000 | 1.000 |

## Limits

The corpus is 8 short made-up lab procedures, so these numbers show the behaviour, not real-world accuracy. On clean questions all three methods tie; fusion only helps here when queries are misspelled. It does no language model generation and has no embedding model, so paraphrases with no shared words will be missed. The refusal rule is a simple word-coverage threshold.
