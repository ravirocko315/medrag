import sys, random
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

NAME = "zz_restart_test"
c = QdrantClient(url="http://127.0.0.1:6333")

def summarize():
    pts, _ = c.scroll(NAME, limit=100, with_vectors=True)
    nz = sum(1 for p in pts if any(abs(x) > 1e-9 for x in p.vector))
    print(f"points read={len(pts)} nonzero={nz}")

mode = sys.argv[1] if len(sys.argv) > 1 else "read"
if mode == "write":
    if c.collection_exists(NAME):
        c.delete_collection(NAME)
    c.create_collection(NAME, vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    random.seed(0)
    c.upsert(NAME, wait=True, points=[
        PointStruct(id=i, vector=[random.random() + 0.1 for _ in range(768)], payload={"i": i})
        for i in range(100)
    ])
    print("written; reading back immediately:")
    summarize()
else:
    summarize()
