# Clio

**A history Q&A assistant that answers from my own notes, with numbered citations to the source files.** Retrieval-augmented generation (RAG) on FastAPI, ChromaDB and Claude Haiku 4.5, deployed on Google Cloud Run.

**Live:** https://clio-1040835813686.us-central1.run.app

![Clio answering a question about Hannibal, with a numbered citation and its source chip](docs/screenshot.png)

## Architecture

```mermaid
flowchart LR
    B[Browser] -- "POST /stream (SSE)" --> R["Cloud Run<br/>FastAPI + uvicorn"]
    G[("Private GCS bucket<br/>Chroma index")] -- "downloaded at startup" --> C[("ChromaDB<br/>in the container")]
    R -- "top 8 chunks" --> C
    R -- "prompt + chunks, streamed reply" --> H["Claude Haiku 4.5"]
    S["Secret Manager"] -- "API key" --> R
    CB["Cloud Build"] -- "image" --> AR["Artifact Registry"] -- "deploy" --> R
```

- **Index:** the index isn't baked into the image. At startup the container downloads it from a private bucket, then runs one throwaway search to warm up the embedding model before it accepts traffic.
- **Secrets and permissions:** the Anthropic key lives in Secret Manager. The service runs as its own service account, which can only read that one secret and the index bucket.
- **Pipeline:** documents (.docx, .pdf) are split into 500-word chunks with 50-word overlap and embedded with ChromaDB's default model (all-MiniLM-L6-v2). The app retrieves 8 chunks per question and Claude answers with `[n]` citations.

## Results

| Metric | Value | Source |
|---|---|---|
| Retrieval hit rate | **96%** (24/25) at k=8 | `eval/hit_rate.py` on a 25-question test set |
| Cost per question | **$0.0082** measured (eval estimate $0.0075) | 1 live question at k=8: 6,475 input / 339 output tokens; estimate from `eval/results_k.md` |
| Time to first token (warm) | **~0.8–1.3 s** | live `question_metrics` logs (one outlier at 2.2 s) |
| First question on a fresh instance | **6.5 s → 1.2 s** | after adding the startup warm-up (retrieval 5.9 s → 0.76 s) |

**Choosing k** (`eval/results_k.md`; input tokens from Anthropic's `count_tokens` on the exact prompt):

| k | hit rate | avg input tokens | est. cost/question | misses |
|---|---|---|---|---|
| 3 | 22/25 (88%) | 2,276 | $0.0040 | china-officials, ww1-causes, ww2-france-1940 |
| 5 | 23/25 (92%) | 3,695 | $0.0054 | china-officials, ww2-france-1940 |
| **8** | **24/25 (96%)** | **5,792** | **$0.0075** | ww2-france-1940 |
| 10 | 24/25 (96%) | 7,180 | $0.0089 | ww2-france-1940 |

I chose k=8: it gets the same hits as k=10 and is 16% cheaper.

**Caveats**
- **Latency:** time to first token is measured on the server. It excludes the network and the cold start when Cloud Run scales from zero.
- **Small test set:** 25 questions, so one question moves the hit rate by 4 points. The latency and cost figures also come from small samples (6 questions at k=10, 1 at k=8).
- **What a hit means:** the right *file* was retrieved. It doesn't measure answer quality.
- **One label corrected:** one question's answer list was missing two files that do contain the answer. I added them after reviewing the misses.

**Failure analysis.** The one miss at every k is "How did Germany defeat France so quickly in 1940?" Its answer is a single entry inside a 13.7k-word file of World War II figures, so the 500-word chunks around it are mostly about other people. How a document is chunked matters as much as how the search works. Next fix: smaller, structure-aware chunks (one per heading or entry).

## Safety and cost controls

- **Rate limits:** 10 questions per hour per IP and 200 per day across all users. They're in memory and configurable (`RATE_LIMIT_PER_IP_HOUR`, `RATE_LIMIT_GLOBAL_DAY`). Over the limit, Clio replies "Clio is resting."
- **Spending limits:** a monthly limit on the Anthropic account and a GCP budget cap.
- **Logging:** the app logs one JSON line per question (latency, tokens, cost) and never logs the question text or the client IP. Cloud Run's own request logs still record client IPs.

## Content

The public index holds only my own notes and essays plus openly licensed or public-domain texts: **151 files, 928 chunks**, listed in `public_sources.txt`. I left copyrighted books and course material out by choice. The documents themselves (`data/`) aren't in the repo.

Some notes include text from Wikipedia (CC BY-SA 4.0) and OpenStax (CC BY 4.0).

## Lessons learned

- **Pin what you don't import.** A rebuild pulled `tokenizers` 1.0.1, which broke ChromaDB 1.5.9, and every question returned 500. I moved traffic back to the previous revision with one command, pinned `tokenizers==0.23.3` and redeployed.
- **Measure before optimizing.** Per-question timing showed the slow first question was the embedding model loading (5.9 s of retrieval), not Claude. A startup warm-up fixed it.
- **Build the eval before tuning.** The 25-question set showed that cutting k from 10 to 8 costs no hits. Its first run also exposed a mislabeled question.
- **Build where the registry is.** Pushing images from a laptop kept timing out, while Cloud Build builds and pushes in about 1.5 minutes.

## Run locally

Requires Python 3.13 and an Anthropic API key. You need your own documents in `data/`, since mine aren't included.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=your_key_here" > .env

# build an index: from a list of files, or everything in data/
python -m src.ingest --sources public_sources.txt --db chroma_db_public
python -m src.ingest                                   # -> chroma_db/

CLIO_INDEX_DIR=chroma_db_public uvicorn src.app:app --reload   # http://localhost:8000
```

Tests and evals:

```bash
python -m unittest discover tests     # unit tests (Claude and Chroma mocked)
python -m eval.hit_rate --k 5         # hit rate@k, retrieval only
python -m eval.k_experiment           # k sweep + count_tokens, writes eval/results_k.md
```

Settings: `CLIO_RETRIEVAL_K` (default 8), `CLIO_INDEX_DIR` (default `chroma_db`), `CLIO_INDEX_BUCKET` (download the index at startup), `RATE_LIMIT_PER_IP_HOUR` / `RATE_LIMIT_GLOBAL_DAY`, `LOG_LEVEL`.
