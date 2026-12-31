"""Import a local FinanceBench snapshot into a new local Qdrant collection.

This utility refuses to overwrite existing data and never deletes a collection.
"""

import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import requests


SNAPSHOT = Path("data/hf-financebench-snapshot")
QDRANT = "http://127.0.0.1:16333"
COLLECTION = "financial_docs"
BASE = f"{QDRANT}/collections/{COLLECTION}"


def checked(response):
    response.raise_for_status()
    result = response.json()
    if result.get("status") != "ok":
        raise RuntimeError(f"Qdrant returned: {result.get('status')}")
    return result


def main():
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text(encoding="utf-8"))
    dim = manifest["dense_embedding"]["dim"]
    if dim != 1024 or manifest["dense_embedding"]["model"] != "voyage/voyage-finance-2":
        raise ValueError("Snapshot embedding model or dimensions do not match expectations")
    parquet = pq.ParquetFile(SNAPSHOT / "chunks.parquet")
    if parquet.metadata.num_rows != manifest["point_count"]:
        raise ValueError("Snapshot row count does not match manifest")

    # Probe data readability before creating or modifying a collection.
    next(parquet.iter_batches(batch_size=2)).to_pylist()

    session = requests.Session()
    existing = session.get(BASE, timeout=10)
    resume_empty = "--resume-empty-created-by-this-run" in sys.argv
    if existing.ok:
        if not resume_empty:
            raise RuntimeError("Target collection already exists; refusing to overwrite it")
        count = checked(session.post(f"{BASE}/points/count", json={"exact": True}, timeout=30))
        if count["result"]["count"] != 0:
            raise RuntimeError("Target collection is not empty; refusing to write")
        print(f"Using previously created empty collection {COLLECTION}", flush=True)
    elif existing.status_code == 404:
        checked(session.put(BASE, json={
            "vectors": {"dense": {"size": dim, "distance": "Cosine"}},
            "sparse_vectors": {"sparse": {}},
        }, timeout=30))
        print(f"Created new collection {COLLECTION}", flush=True)
    else:
        existing.raise_for_status()
    print(f"Importing {manifest['point_count']} points", flush=True)

    count = 0
    started = time.monotonic()
    for batch in parquet.iter_batches(batch_size=128):
        points = []
        for row in batch.to_pylist():
            vectors = {"dense": row.pop("dense_vector")}
            indices = row.pop("sparse_indices")
            values = row.pop("sparse_values")
            if indices:
                vectors["sparse"] = {"indices": indices, "values": values}
            point_id = row.pop("chunk_id")
            points.append({"id": point_id, "vector": vectors,
                           "payload": {k: v for k, v in row.items() if v is not None}})

        # Verify the complete write/read path with two points before bulk import.
        if count == 0:
            checked(session.put(f"{BASE}/points?wait=true", json={"points": points[:2]}, timeout=120))
            result = checked(session.post(f"{BASE}/points/count", json={"exact": True}, timeout=30))
            if result["result"]["count"] != 2:
                raise RuntimeError("Initial two-point verification failed; stopping import")
            print("Two-point test succeeded", flush=True)
            points = points[2:]
            count = 2
        if points:
            checked(session.put(f"{BASE}/points?wait=true", json={"points": points}, timeout=120))
            count += len(points)
        if count % 5120 < 128 or count == manifest["point_count"]:
            print(f"Imported {count}/{manifest['point_count']} in {time.monotonic()-started:.0f}s", flush=True)

    actual = checked(session.post(f"{BASE}/points/count", json={"exact": True}, timeout=30))["result"]["count"]
    if actual != manifest["point_count"]:
        raise RuntimeError(f"Count mismatch: Qdrant={actual}, manifest={manifest['point_count']}")
    print(f"Verified {actual} points", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Import stopped: {exc}", file=sys.stderr)
        sys.exit(1)
