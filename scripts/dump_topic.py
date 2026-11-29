"""Show what is stored for one topic. Usage: python -m scripts.dump_topic "Heart Attack" """
import re, sys
from qdrant_client import QdrantClient

def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

target = norm(sys.argv[1])
c = QdrantClient(url="http://localhost:6333")
rows, off = [], None
while True:
    pts, off = c.scroll("med_kb_live", limit=256, offset=off,
                        with_payload=True, with_vectors=False)
    rows += pts
    if off is None:
        break
print("total points:", len(rows))
print("payload keys:", sorted(rows[0].payload.keys()))
hits = [p for p in rows
        if norm(p.payload.get("title") or p.payload.get("doc_title")) == target]
print(f"chunks for {sys.argv[1]!r}: {len(hits)}")
for p in hits:
    pl = p.payload
    text = pl.get("text") or pl.get("chunk_text") or ""
    print("-" * 70)
    print("section:", pl.get("section") or pl.get("heading"))
    print(text[:300].replace("\n", " "))
