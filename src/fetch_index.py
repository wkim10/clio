"""Download the Chroma index from Cloud Storage before the server starts.

Reads CLIO_INDEX_BUCKET (required to download) and CLIO_INDEX_DIR (default: chroma_db).
If CLIO_INDEX_BUCKET is unset, it skips the download so local runs with a mounted index still work.
"""

import os
import sys
import time

PREFIX = "chroma_db/"


def main() -> int:
    bucket_name = os.environ.get("CLIO_INDEX_BUCKET")
    if not bucket_name:
        print("CLIO_INDEX_BUCKET not set, skipping index download")
        return 0

    # imported here so local runs without the bucket don't need the package
    from google.cloud import storage

    dest_dir = os.environ.get("CLIO_INDEX_DIR", "chroma_db")
    start = time.monotonic()

    client = storage.Client()
    count = 0
    for blob in client.list_blobs(bucket_name, prefix=PREFIX):
        rel_path = blob.name[len(PREFIX):]
        # skip folder placeholder objects
        if not rel_path or blob.name.endswith("/"):
            continue
        local_path = os.path.join(dest_dir, rel_path)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
        count += 1

    elapsed = time.monotonic() - start
    if count == 0:
        print(f"No files found under gs://{bucket_name}/{PREFIX}", file=sys.stderr)
        return 1

    print(f"Downloaded {count} files from gs://{bucket_name}/{PREFIX} to {dest_dir} in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
