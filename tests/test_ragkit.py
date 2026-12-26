import json
import unittest
from pathlib import Path

from ragkit.chunk import chunk
from ragkit.evaluate import evaluate, metrics
from ragkit.index import BM25, rrf
from ragkit.pipeline import Retriever

DATA = Path(__file__).resolve().parent.parent / "data"


class ChunkTests(unittest.TestCase):
    def test_chunks_overlap_and_cover_every_sentence(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(10))
        parts = chunk("d", text, max_words=12)
        joined = " ".join(p.text for p in parts)
        self.assertTrue(all(f"number {i} " in joined for i in range(10)))
        self.assertIn(parts[0].text.split(". ")[-1], parts[1].text)

    def test_long_sentence_does_not_loop(self):
        self.assertEqual(len(chunk("d", "word " * 200, max_words=10)), 1)


class RankingTests(unittest.TestCase):
    def test_bm25_prefers_rarer_term(self):
        index = BM25(["common common rare", "common words only", "common again"])
        self.assertEqual(index.search("common rare")[0][0], 0)

    def test_rrf_rewards_agreement(self):
        self.assertEqual(rrf([[(1, 9), (2, 8)], [(2, 0.5), (3, 0.4)]])[0][0], 2)

    def test_metrics(self):
        got = metrics(["a", "b", "c"], {"b"}, 3)
        self.assertEqual((got["recall"], got["mrr"]), (1.0, 0.5))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Retriever(json.loads((DATA / "docs.json").read_text()))
        cls.q = json.loads((DATA / "questions.json").read_text())

    def test_declines_without_evidence(self):
        self.assertIsNone(self.r.context("What is the capital city of Portugal?"))

    def test_context_is_cited(self):
        self.assertIn("[1] (data-backup)", self.r.context("How long are backups kept?"))

    def test_hybrid_handles_typos(self):
        self.assertGreaterEqual(evaluate(self.r, self.q["typos"], "hybrid")["recall"],
                                evaluate(self.r, self.q["typos"], "bm25")["recall"])


if __name__ == "__main__":
    unittest.main()
