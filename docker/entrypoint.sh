#!/bin/sh
# Container entrypoint: wait for ChromaDB (when CHROMA_HOST is set), seed the data on first start,
# then run the container command (uvicorn by default).
set -e

if [ -n "$CHROMA_HOST" ]; then
  python - <<'PY'
import os
import sys
import time

import chromadb

host = os.environ["CHROMA_HOST"]
port = int(os.environ.get("CHROMA_PORT", "8000"))
for _ in range(60):
    try:
        chromadb.HttpClient(host=host, port=port).heartbeat()
        print(f"ChromaDB is up at {host}:{port}")
        sys.exit(0)
    except Exception:
        time.sleep(2)
sys.exit(f"ChromaDB is not reachable at {host}:{port} after 120 s")
PY
fi

DB_FILE="${DB_PATH:-/app/data/inventory.db}"
if [ ! -f "$DB_FILE" ]; then
  echo "No database at $DB_FILE: running first-time setup (synthetic data + vector index)..."
  python main.py --setup
fi

exec "$@"
