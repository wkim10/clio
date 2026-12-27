"""
How many chunks (k) should Clio retrieve? -> retrieval + token counting only, no answer generation.

For each k and each question in eval/questions.jsonl:
- retrieve k chunks with the app's real retrieve(); hit = any acceptable source among their files
- build the exact prompt the app sends at that k (system prompt + the question, no history)
  and count its input tokens with Anthropic's count_tokens endpoint, for the app's model

Usage (from the project root):
    python -m eval.k_experiment                      # k = 3 5 8 10, writes eval/results_k.md
    python -m eval.k_experiment --ks 3 5 --output -  # print only
"""

import argparse
import json
import os
import statistics
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
ASSUMED_OUTPUT_TOKENS = 350  # live sample on 2026-12-27 averaged ~355 output tokens per answer


def main():
    parser = argparse.ArgumentParser(description="Hit rate and prompt size for several k values")
    parser.add_argument("--ks", type=int, nargs="+", default=[3, 5, 8, 10], help="chunk counts to try")
    parser.add_argument("--db", default="chroma_db_public", help="index folder (default chroma_db_public)")
    parser.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    parser.add_argument("--output", default=str(HERE / "results_k.md"), help='markdown file, or "-" to only print')
    args = parser.parse_args()

    if not Path(args.db).is_dir():
        sys.exit(f"Index folder not found: {args.db}")

    # must be set before src.query is imported -> it opens the index at import time
    os.environ["CLIO_INDEX_DIR"] = args.db
    from src.query import MODEL, N_RESULTS, anthropic_client, build_system_prompt, retrieve
    from src.metrics import PRICES_PER_MTOK

    prices = PRICES_PER_MTOK[MODEL]
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]

    rows = []
    for k in args.ks:
        hits, tokens, misses = 0, [], []
        for q in questions:
            context, sources = retrieve(q["question"], n_results=k)
            if set(sources) & set(q["sources"]):
                hits += 1
            else:
                misses.append(q["id"])

            # exactly what /stream and /query send for a first question
            count = anthropic_client.messages.count_tokens(
                model=MODEL,
                system=build_system_prompt(context),
                messages=[{"role": "user", "content": q["question"]}],
            )
            tokens.append(count.input_tokens)

        avg_tokens = statistics.mean(tokens)
        cost = (avg_tokens * prices["input"] + ASSUMED_OUTPUT_TOKENS * prices["output"]) / 1_000_000
        rows.append((k, hits, len(questions), avg_tokens, cost, misses))
        print(f"k={k}: {hits}/{len(questions)} hits, {avg_tokens:.0f} avg input tokens", file=sys.stderr)

    lines = [
        f"# Clio k experiment ({date.today().isoformat()})",
        "",
        f"Index: `{args.db}` · {len(questions)} questions from `eval/questions.jsonl` · model `{MODEL}` "
        f"(${prices['input']:.2f} input / ${prices['output']:.2f} output per 1M tokens) · app currently uses k={N_RESULTS}.",
        "",
        "Hit = any acceptable source among the files of the k retrieved chunks. "
        "Input tokens = Anthropic `count_tokens` on the exact first-question prompt the app sends. "
        f"Cost assumes ~{ASSUMED_OUTPUT_TOKENS} output tokens per answer.",
        "",
        "| k | hit rate | avg input tokens | est. cost/question | misses |",
        "|---|---|---|---|---|",
    ]
    for k, hits, n, avg_tokens, cost, misses in rows:
        lines.append(f"| {k} | {hits}/{n} ({hits / n:.0%}) | {avg_tokens:,.0f} | ${cost:.4f} | {', '.join(misses) or '-'} |")
    table = "\n".join(lines) + "\n"

    print(table)
    if args.output != "-":
        Path(args.output).write_text(table)
        print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
