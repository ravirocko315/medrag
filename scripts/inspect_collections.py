from qdrant_client import QdrantClient

c = QdrantClient(url="http://127.0.0.1:6333")

print("ALIASES:")
for a in c.get_aliases().aliases:
    print(f"  {a.alias_name} -> {a.collection_name}")

print("\nCOLLECTIONS (first 200 points each):")
for col in c.get_collections().collections:
    name = col.name
    n = c.count(name, exact=True).count
    pts, _ = c.scroll(name, limit=200, with_vectors=True)
    dense_total = dense_nonzero = 0
    for p in pts:
        v = p.vector
        vecs = v.values() if isinstance(v, dict) else [v]
        for x in vecs:
            if isinstance(x, list):
                dense_total += 1
                if any(abs(t) > 1e-9 for t in x):
                    dense_nonzero += 1
    print(f"  {name:18s} points={n:5d} sampled={len(pts):3d} dense_nonzero={dense_nonzero}/{dense_total}")
