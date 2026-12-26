# Clio

> Named after the Greek muse of history.

Clio is a personal history knowledge base and research assistant powered by RAG (Retrieval Augmented Generation). It ingests your own history notes, essays, and documents into a vector database and lets you query them using natural language -> surfacing your own knowledge and research in response to questions.

## What It Does

Ask Clio questions about history and it answers using **your own notes and documents** as the source of truth, not generic internet knowledge. It retrieves the most relevant passages from your personal knowledge base and passes them to Claude to generate a grounded, cited response.

**Citations:** every retrieved passage is labeled with a numbered source before it goes to Claude, and Claude cites those numbers inline, like "The Tang dynasty was founded in 618 [2]." Each answer ends with a numbered list of sources, so `[2]` always points to a specific file in your notes. Passages from the same file share a number.

**Example queries:**

- "What were the main causes of the fall of the Roman Republic?"
- "What similarities exist between the Han Dynasty and the Roman Empire?"
- "What did I write about tea culture in Tang Dynasty China?"
- "Who was Justinian and what were his major accomplishments?"

## Data Sources

Clio is built on my personal history knowledge base accumulated over several years, spanning:

- **College coursework** across eight history courses:
  - ARCH-0128: Mesoamerican Archaeology
  - CLS-0038: History of Ancient Rome
  - HIST-0040: History of Pre-Modern China
  - HIST-0041: Modern Chinese History
  - HIST-0053: Europe to 1815
  - HIST-0054: Europe Since 1815
  - HIST-0058: The Byzantines and Their World
  - HIST-0089: What is History?
- **Personal research notes** on topics including Japanese history by period, Korean history, US presidential history, French history, and ancient Rome
- **Personal essays and papers** written across multiple history courses
- **Kindle highlights** from history books in my personal library

~5,670 chunks ingested across 500+ documents.

Some notes include text from Wikipedia (CC BY-SA 4.0) and OpenStax (CC BY 4.0).

## How It Works

```
Personal notes + essays + course documents
             ↓
    Text extraction (docx, pdf)
             ↓
    Chunking (500 words, 50 word overlap)
             ↓
    Embeddings via ChromaDB (all-MiniLM-L6-v2)
             ↓
    Stored in persistent ChromaDB vector database
             ↓
    Query → retrieve top 10 relevant chunks → pass to Claude
             ↓
    Grounded answer with numbered source citations
```

## Tech Stack

- **ChromaDB** — local persistent vector database with built-in embeddings
- **Anthropic API (Claude Haiku)** — LLM for answer generation
- **FastAPI + uvicorn** — web server, streaming answers to the browser over Server-Sent Events (SSE)
- **marked + DOMPurify** — markdown rendering in the chat UI, sanitized before it reaches the page
- **pypdf** — PDF text extraction
- **docx2txt** — Word document text extraction
- **python-dotenv** — environment variable management

## Setup

To run Clio with your own documents, replace the contents of the `data/` folder with your own notes and documents, then run the ingestion pipeline.

Prerequisites: Python 3.11 or earlier (Python 3.13 has torch compatibility issues)

Clone the repo:

```bash
git clone https://github.com/wkim10/clio.git
cd clio
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

This installs ChromaDB, the Anthropic SDK, FastAPI, uvicorn, pypdf, docx2txt, and python-dotenv.

Add your Anthropic API key:

```bash
echo "ANTHROPIC_API_KEY=your_key_here" > .env
```

Add your documents to the data/ folder:

```
clio/
└── data/
    ├── google_docs/
    ├── notion/
    └── kindle/
```

Ingest your documents:

```bash
python src/ingest.py
```

Start the web app from the repo root:

```bash
uvicorn src.app:app --reload
```

Then open [http://localhost:8000](http://localhost:8000) and start asking questions.

Or query Clio from the command line:

```bash
python src/query.py
```

## Project Structure

```
clio/
├── src/
│   ├── app.py            # FastAPI web server with streaming responses
│   ├── ingest.py         # document ingestion pipeline
│   └── query.py          # shared retrieval and prompt code + command-line interface
├── static/
│   └── index.html        # chat UI
├── data/                 # personal documents (gitignored)
├── chroma_db/            # vector database (gitignored)
├── .env                  # API keys (gitignored)
├── requirements.txt
└── README.md
```

## Limitations

- Data is personal and not included in the repository
- Requires your own Anthropic API key
- Best results with your own notes rather than downloaded textbooks
- Answer quality depends on what is in your personal knowledge base
