import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .pipeline import METHODS, Retriever

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(prog="ragkit", description="Hybrid retrieval with evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="show cited passages for a question")
    ask.add_argument("question")
    ev = sub.add_parser("eval", help="compare retrievers on the labelled questions")
    ev.add_argument("-k", type=int, default=3)
    args = parser.parse_args()

    retriever = Retriever(json.loads((DATA / "docs.json").read_text()))
    if args.command == "ask":
        print(retriever.context(args.question) or "Not enough evidence in the documents to answer.")
        return
    sets = json.loads((DATA / "questions.json").read_text())
    for name, questions in sets.items():
        print(f"\n{name} questions ({len(questions)})   recall@{args.k}  MRR    nDCG")
        for method in METHODS:
            r = evaluate(retriever, questions, method, args.k)
            print(f"  {method:8}                  {r['recall']:.3f}    {r['mrr']:.3f}  {r['ndcg']:.3f}")


if __name__ == "__main__":
    main()
