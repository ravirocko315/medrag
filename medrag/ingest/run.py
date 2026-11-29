import argparse
from pathlib import Path
from statistics import mean

from qdrant_client import QdrantClient

from medrag.config import settings
from medrag.ingest import index as ix
from medrag.ingest.chunking import chunk_sections, approx_tokens
from medrag.ingest.sources import medlineplus as mp
from medrag.retrieval.embedder import DenseEmbedder, SparseEmbedder, DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="med_kb_v1")
    ap.add_argument("--file", default=None, help="path to a local MedlinePlus topics XML")
    ap.add_argument("--limit", type=int, default=0, help="only ingest the first N topics (testing)")
    ap.add_argument("--recreate", action="store_true", help="drop the collection if it exists")
    ap.add_argument("--promote", action="store_true", help="point the live alias at this collection")
    args = ap.parse_args()

    path = Path(args.file) if args.file else mp.download_latest()
    docs, rejected = mp.parse(path)
    if args.limit:
        docs = docs[:args.limit]

    chunks = []
    for title, sections, meta, extra in docs:
        chunks += chunk_sections(title, sections, meta, extra)

    toks = [approx_tokens(c.text) for c in chunks]
    print(f"topics accepted: {len(docs)} | rejected: {dict(rejected)}")
    print(f"chunks: {len(chunks)} | tokens avg {mean(toks):.0f}, max {max(toks):.0f}")
    print(f"embedding device: {DEV}")

    client = QdrantClient(url=settings.qdrant_url)
    if client.collection_exists(args.collection):
        if not args.recreate:
            raise SystemExit(f"{args.collection} exists. Use --recreate or a new --collection name.")
        client.delete_collection(args.collection)
    ix.create_collection(client, args.collection)

    dense, sparse = DenseEmbedder(), SparseEmbedder()
    ix.upsert_chunks(client, args.collection, chunks, dense, sparse)

    n = client.count(args.collection, exact=True).count
    print(f"collection {args.collection} now has {n} points")

    problems = ix.verify_collection(client, args.collection, expected=len(chunks))
    if problems:
        print("VERIFY FAILED:")
        for p in problems:
            print("  -", p)
        raise SystemExit("Not promoting. Fix the problems above first.")
    print("verify OK")

    if args.promote:
        ix.promote(client, args.collection, settings.live_alias)
        print(f"alias {settings.live_alias} -> {args.collection}")


if __name__ == "__main__":
    main()
