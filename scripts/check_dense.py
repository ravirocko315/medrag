"""Is dense retrieval broken or just weak?  python -m scripts.check_dense"""
import numpy as np
from qdrant_client import QdrantClient, models
from medrag.config import settings
from medrag.retrieval.embedder import DenseEmbedder

TITLE = "Heart Attack"
QUERIES = ["heart attack warning signs",
           "What are the symptoms of a heart attack?"]
ALIAS = settings.live_alias


def cos(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rank_of(pts, title):
    for i, p in enumerate(pts, 1):
        if p.payload.get("title") == title:
            return i
    return None


def top(c, vec, n=200):
    return c.query_points(ALIAS, query=vec, using="dense", limit=n,
                          with_payload=True).points


c = QdrantClient(url=settings.qdrant_url)
emb = DenseEmbedder()

print("dense vector config:", c.get_collection(ALIAS).config.params.vectors)

flt = models.Filter(must=[models.FieldCondition(
    key="title", match=models.MatchValue(value=TITLE))])
recs, _ = c.scroll(ALIAS, scroll_filter=flt, limit=20,
                   with_payload=True, with_vectors=["dense"])
rec = next(r for r in recs if "symptoms" in (r.payload.get("section") or "").lower())
stored = rec.vector["dense"]
print("target chunk:", rec.payload["title"], ">", rec.payload["section"])
print("stored vector norm:", round(float(np.linalg.norm(stored)), 4))

fresh = emb.passages([rec.payload["text"]])[0]
print(f"\nA. cosine(stored, freshly embedded payload text) = {cos(stored, fresh):.4f}"
      "   (want ~1.00)")

t1 = top(c, stored, 5)[0]
print(f"B. querying with the chunk's own vector -> top1 is itself: {t1.id == rec.id}")

for q in QUERIES:
    qv = emb.queries([q])[0]
    av = emb._enc(emb.a_tok, emb.a_mod, [q], 64)[0]   # article encoder on the query
    pts_q, pts_a = top(c, qv), top(c, av)
    print("\n" + "-" * 70)
    print("query:", q)
    print(f"  cos(query-enc query, target chunk)   = {cos(qv, stored):.3f}")
    print(f"  cos(article-enc query, target chunk) = {cos(av, stored):.3f}")
    print(f"  Heart Attack rank, query encoder   : {rank_of(pts_q, TITLE)}")
    print(f"  Heart Attack rank, article encoder : {rank_of(pts_a, TITLE)}")
    print("  top 5 (query encoder):")
    for i, p in enumerate(pts_q[:5], 1):
        print(f"    {i} {p.payload['title']} > {p.payload['section']}")
