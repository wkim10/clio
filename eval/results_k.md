# Clio k experiment (2026-12-27)

Index: `chroma_db_public` · 25 questions from `eval/questions.jsonl` · model `claude-haiku-4-5-20251001` ($1.00 input / $5.00 output per 1M tokens) · app currently uses k=10.

Hit = any acceptable source among the files of the k retrieved chunks. Input tokens = Anthropic `count_tokens` on the exact first-question prompt the app sends. Cost assumes ~350 output tokens per answer.

| k | hit rate | avg input tokens | est. cost/question | misses |
|---|---|---|---|---|
| 3 | 22/25 (88%) | 2,276 | $0.0040 | china-officials, ww1-causes, ww2-france-1940 |
| 5 | 23/25 (92%) | 3,695 | $0.0054 | china-officials, ww2-france-1940 |
| 8 | 24/25 (96%) | 5,792 | $0.0075 | ww2-france-1940 |
| 10 | 24/25 (96%) | 7,180 | $0.0089 | ww2-france-1940 |
