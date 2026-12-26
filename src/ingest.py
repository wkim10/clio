import argparse
import chromadb
import docx2txt
import pypdf
from pathlib import Path
from dotenv import load_dotenv

# load environment variables from .env file
load_dotenv()

COLLECTION_NAME = "clio"

def extract_text_from_docx(path):
    """Extract raw text from a .docx Word document."""
    try:
        return docx2txt.process(path)
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return ""

def extract_text_from_pdf(path):
    """Extract raw text from a PDF by reading each page individually."""
    try:
        reader = pypdf.PdfReader(path)
        # extract text from each page, defaulting to "" if a page has no text
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return ""

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into overlapping chunks of words.

    chunk_size: number of words per chunk
    overlap: number of words shared between consecutive chunks

    Overlap ensures that sentences spanning chunk boundaries aren't
    lost -> context carries over from one chunk to the next
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

def ingest_file(collection, path, data_path):
    """
    Extract text from a single file, chunk it, and store in ChromaDB.

    Each chunk is stored as a separate document with metadata tracking
    its source file and position. ChromaDB automatically generates
    embeddings for each chunk using its built-in embedding model.

    Returns the number of chunks ingested (0 if file was skipped).
    """
    path = Path(path)

    # extract text based on file type
    if path.suffix.lower() == ".docx":
        text = extract_text_from_docx(path)
    elif path.suffix.lower() == ".pdf":
        text = extract_text_from_pdf(path)
    else:
        return 0

    # skip files with no extractable text
    if not text.strip():
        return 0
    
    chunks = chunk_text(text)

    # use the path relative to data/ in IDs -> same-named files in different folders would otherwise collide
    relative_path = path.relative_to(data_path).as_posix()

    # add all chunks from this file in a single batched call
    collection.add(
        documents=chunks,
        metadatas=[{"source": str(path), "chunk": i} for i in range(len(chunks))],
        ids=[f"{relative_path}::{i}" for i in range(len(chunks))]
    )

    return len(chunks)

def read_sources_list(sources_file):
    """Paths to ingest, one per line -> blank lines and lines starting with # are ignored."""
    lines = Path(sources_file).read_text().splitlines()
    paths = [Path(line.strip()) for line in lines if line.strip() and not line.strip().startswith("#")]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit("Files in the sources list don't exist:\n" + "\n".join(missing))
    return paths

def ingest_directory(data_dir, db_path="./chroma_db", sources_file=None):
    """
    Ingest .docx and .pdf files into a ChromaDB database at db_path.

    Without sources_file: recursively ingests everything in data_dir, skipping files
    containing keywords associated with low-quality content (drafts, downloaded textbooks, system files).
    With sources_file: ingests exactly the files it lists (e.g. public_sources.txt).
    """
    data_path = Path(data_dir)

    # a persistent ChromaDB client stores the vector database on disk
    # so embeddings are saved between runs and don't need to be recomputed
    # (created here, not at import -> building one database never opens another)
    client = chromadb.PersistentClient(path=db_path)

    # rebuild the collection from scratch so chunks from deleted or renamed files don't linger
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(COLLECTION_NAME)

    if sources_file:
        files = read_sources_list(sources_file)
    else:
        # rglob recursively finds all matching files in all subdirectories
        files = list(data_path.rglob("*.docx")) + list(data_path.rglob("*.pdf"))
        # skip draft files, libgen downloads, and mac system files
        files = [f for f in files if not any(skip in str(f).lower() for skip in ["draft", "libgen", ".ds_store"])]

    total_chunks = 0
    for file in files:

        print(f"Ingesting: {file.name}")
        chunks = ingest_file(collection, file, data_path)
        total_chunks += chunks
        print(f"  -> {chunks} chunks")
    
    print(f"\nDone! Total chunks: {total_chunks}")

if __name__ == "__main__":
    # default: ingest everything in data/ into chroma_db/
    # public index: python -m src.ingest --sources public_sources.txt --db chroma_db_public
    parser = argparse.ArgumentParser(description="Build Clio's ChromaDB index.")
    parser.add_argument("--db", default="./chroma_db", help="folder for the ChromaDB database")
    parser.add_argument("--sources", help="file listing the paths to ingest, one per line")
    args = parser.parse_args()
    ingest_directory("data/", db_path=args.db, sources_file=args.sources)