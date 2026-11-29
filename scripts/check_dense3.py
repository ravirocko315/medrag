"""Where do dense vectors turn to zero: embedding or storage?
python -m scripts.check_dense3"""
import numpy as np
from qdrant_client import QdrantClient, models
from medrag.config import settings
from medrag.retrieval.embedder import DenseEmbedder, SparseEmbedder
from medrag.ingest.index import create_collection, _sv

SCRATCH = "scratch_dense_test"
c = QdrantClient(url=settings.qdrant_url)

pts, _ = c.scroll(settings.live_alias, limit=40, with_payload=True,
                  with_vectors=False)
texts = [p.payload["text"] for p in pts]
print("real chunk texts:", len(texts))

emb, sp = DenseEmbedder(), SparseEmbedder()

batched = np.array(emb.passages(texts, batch_size=16))
norms = np.linalg.norm(batched, axis=1)
print(f"\n1. batched embed (batch 16): norm min={norms.min():.4f} "
      f"max={norms.max():.4f} | zero={int((norms == 0).sum())}/{len(texts)} "
      f"| nan rows={int(np.isnan(batched).any(axis=1).sum())}")

single = np.array([emb.passages([t], batch_size=1)[0] for t in texts[:8]])
cos = (single * batched[:8]).sum(axis=1)
print(f"2. single vs batched cosine (first 8): min={cos.min():.4f} (want ~1.00)")

if c.collection_exists(SCRATCH):
    c.delete_collection(SCRATCH)
create_collection(c, SCRATCH)
sparse = sp.passages(texts[:5])
c.upsert(SCRATCH, points=[
    models.PointStruct(
        id=i + 1,
        vector={"dense": batched[i].tolist(), "bm25": _sv(sparse[i])},
        payload={"title": pts[i].payload["title"]})
    for i in range(5)])
back = c.retrieve(SCRATCH, ids=[1, 2, 3, 4, 5], with_vectors=["dense"])
bn = [round(float(np.linalg.norm(r.vector["dense"])), 4) for r in back]
print("3. norms read back from the scratch collection:", bn)
top = c.query_points(SCRATCH, query=batched[2].tolist(), using="dense",
                     limit=1, with_payload=True).points[0]
print("4. querying with chunk #3's own vector returns it:", top.id == 3)
c.delete_collection(SCRATCH)
print("scratch collection deleted")
