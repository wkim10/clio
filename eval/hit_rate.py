"""
Retrieval hit rate@k for Clio -> retriever only, no Claude calls.

For each question in eval/questions.jsonl, run the app's real retrieve() (same embedding
model, same number of chunks), take the top k unique source files in relevance order,
and count a hit if any acceptable source is among them.

Usage (from the project root):
    python -m eval.hit_rate                  # public index, k=5
    python -m eval.hit_rate --k 3
    python -m eval.hit_rate --db chroma_db   # a different index folder
"""

import argparse
import json
import os
import sys
from pathlib import Path

QUESTIONS = Path(__file__).with_name("questions.jsonl")


def main():
    parser = argparse.ArgumentParser(description="Retrieval hit rate@k over eval/questions.jsonl")
    parser.add_argument("--k", type=int, default=5, help="how many unique source files count (default 5)")
    parser.add_argument("--db", default="chroma_db_public", help="index folder (default chroma_db_public, what the live app serves)")
    parser.add_argument("--questions", default=str(QUESTIONS), help="questions file (JSON lines)")
    args = parser.parse_args()

    if not Path(args.db).is_dir():
        sys.exit(f"Index folder not found: {args.db}")

    # must be set before src.query is imported -> it opens the index at import time
    os.environ["CLIO_INDEX_DIR"] = args.db
    from src.query import N_RESULTS, retrieve

    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]

    hits = 0
    for q in questions:
        # with no conversation history, the app's search query is just the question
        _, sources = retrieve(q["question"])
        top = sources[: args.k]
        acceptable = set(q["sources"])
        rank = next((i + 1 for i, source in enumerate(top) if source in acceptable), None)
        hits += rank is not None
        found = f"hit  @{rank}" if rank else "MISS    "
        print(f"{found}  {q['id']:<22} ({len(top)} files)  {q['question']}")
        if rank is None:
            print(f"          got: {', '.join(Path(s).name for s in top)}")

    print(f"\nhit rate@{args.k}: {hits}/{len(questions)} = {hits / len(questions):.0%}"
          f"   (index: {args.db}, {N_RESULTS} chunks per query)")


if __name__ == "__main__":
    main()
