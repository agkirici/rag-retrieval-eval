"""Split documents into overlapping, sentence-aligned chunks."""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    index: int
    text: str


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def chunk(doc_id, text, max_words=60, overlap=1):
    """Pack sentences up to max_words; repeat `overlap` sentences between chunks."""
    sents, out, start = sentences(text), [], 0
    while start < len(sents):
        end, words = start, 0
        while end < len(sents) and (end == start or words + len(sents[end].split()) <= max_words):
            words += len(sents[end].split())
            end += 1
        out.append(Chunk(doc_id, len(out), " ".join(sents[start:end])))
        if end == len(sents):
            break
        start = max(end - overlap, start + 1)
    return out
