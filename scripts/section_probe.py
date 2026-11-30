"""Probe: when the question IS a section title, does retrieval surface that section?
Self-labelled from the KB (no hand-written gold). Best case, not a realistic test. NOT the API."""
import os
import random
import re
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from medrag.retrieval.search import Retriever
from medrag.schemas import PatientContext, RagPolicy, RagRequest

sys.stdout.reconfigure(errors="replace")
ROOT = Path(__file__).resolve().parent.parent
N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEEN = 6   # sources the generator receives (MAX_SOURCES)
LINES: list[str] = []


def out(s: str = "") -> None:
    print(s)
    LINES.append(s)


client = QdrantClient(url=os.environ.get("MEDRAG_QDRANT_URL", "http://127.0.0.1:6333"))
PAT = re.compile(r"^What (?:is|are) (?!the\b)[^?]+\?$")
targets: dict[tuple[str, str], str] = {}
offset = None
while True:
    pts, offset = client.scroll("med_kb_live", limit=500, offset=offset,
                                with_payload=["doc_id", "title", "section"], with_vectors=False)
    for p in pts:
        s = p.payload.get("section") or ""
        if PAT.match(s):
            targets[(str(p.payload["doc_id"]), s)] = str(p.payload.get("title"))
    if offset is None:
        break

keys = sorted(targets)
sample = random.Random(0).sample(keys, min(N, len(keys)))
out(f"{len(keys)} eligible definition-style sections; probing {len(sample)} (seed 0)")
print("loading models...")
r = Retriever()


def pos(res, key):
    for i, x in enumerate(res, 1):
        if (str(x["doc_id"]), x["section"]) == key:
            return i
    return None


rows = []
for n, key in enumerate(sample, 1):
    q = key[1]
    req = RagRequest(request_id="probe", message=q, patient=PatientContext(), policy=RagPolicy())
    res3 = r.retrieve(req, k_final=12, per_doc_cap=3)
    res10 = r.retrieve(req, k_final=12, per_doc_cap=10)
    p3, p10 = pos(res3, key), pos(res10, key)
    rrf = next((x["rrf_rank"] + 1 for x in res10 if (str(x["doc_id"]), x["section"]) == key), None)
    rows.append((q, targets[key], p3, p10, rrf))
    out(f"[{n:2d}/{len(sample)}] cap3 pos={p3!s:>4}  cap10 pos={p10!s:>4}  rrf={rrf!s:>4}  {q}  ({targets[key]})")


def count(idx, k):
    return sum(1 for row in rows if row[idx] is not None and row[idx] <= k)


out("")
out(f"cap=3 : top1 {count(2, 1)}/{len(rows)}   in top {SEEN} {count(2, SEEN)}/{len(rows)}")
out(f"cap=10: top1 {count(3, 1)}/{len(rows)}   in top {SEEN} {count(3, SEEN)}/{len(rows)}")
lost = [row for row in rows if row[4] is not None and row[4] <= 2 and not (row[2] and row[2] <= SEEN)]
out(f"RRF top-2 but NOT in the generator's top {SEEN} at cap=3: {len(lost)}")
for row in lost:
    out(f"   {row[0]}  ({row[1]})  cap3={row[2]} rrf={row[4]}")
(ROOT / "data" / "section_probe_out.txt").write_text("\n".join(LINES), encoding="utf-8")
print("\nsaved data\\section_probe_out.txt")
