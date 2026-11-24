import sys
from qdrant_client import QdrantClient, models
from medrag.config import settings
from medrag.retrieval.embedder import DenseEmbedder, SparseEmbedder

q = " ".join(sys.argv[1:]) or "what causes high blood pressure"
client = QdrantClient(url=settings.qdrant_url)
dense, sparse = DenseEmbedder(), SparseEmbedder()

flt = models.Filter(must=[
    models.FieldCondition(key="superseded", match=models.MatchValue(value=False)),
    models.FieldCondition(key="tenant_id", match=models.MatchAny(any=["global"])),
])
qd, qs = dense.queries([q])[0], sparse.queries([q])[0]
res = client.query_points(
    settings.live_alias,
    prefetch=[models.Prefetch(query=qd, using="dense", limit=30, filter=flt),
              models.Prefetch(query=models.SparseVector(indices=qs.indices.tolist(),
                                                        values=qs.values.tolist()),
                              using="bm25", limit=30, filter=flt)],
    query=models.FusionQuery(fusion=models.Fusion.RRF),
    limit=5, with_payload=True,
).points

print("QUERY:", q)
for p in res:
    pl = p.payload
    print(f"\n{p.score:.4f} | {pl['title']} > {pl['section']} | {pl['url']}")
    print("   ", pl["text"][:160].replace("\n", " "))
