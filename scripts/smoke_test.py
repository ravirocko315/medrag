from qdrant_client import QdrantClient, models
from medrag.config import settings
from medrag.retrieval.embedder import DenseEmbedder, SparseEmbedder

COL = "smoke_test"
DOCS = [
    ("Myocardial infarction (heart attack) causes chest pressure, sweating and shortness of breath.", "cardiology"),
    ("Metformin is a first-line medication for type 2 diabetes mellitus.", "endocrinology"),
    ("Asthma is a chronic airway disease causing wheezing and cough.", "pulmonology"),
]

def sv(s):
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())

def main():
    client = QdrantClient(url=settings.qdrant_url)
    dense, sparse = DenseEmbedder(), SparseEmbedder()

    texts = [d[0] for d in DOCS]
    dv = dense.passages(texts)
    assert len(dv[0]) == settings.dense_dim, f"unexpected dim {len(dv[0])}"
    print("dense dim OK:", len(dv[0]))

    if client.collection_exists(COL):
        client.delete_collection(COL)
    client.create_collection(
        COL,
        vectors_config={"dense": models.VectorParams(size=settings.dense_dim,
                                                     distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    client.create_payload_index(COL, "specialty", models.PayloadSchemaType.KEYWORD)

    sp = sparse.passages(texts)
    client.upsert(COL, points=[
        models.PointStruct(id=i, vector={"dense": dv[i], "bm25": sv(sp[i])},
                           payload={"text": texts[i], "specialty": DOCS[i][1]})
        for i in range(len(DOCS))
    ])

    q = "my chest feels tight and I am sweating"
    qd, qs = dense.queries([q])[0], sparse.queries([q])[0]
    res = client.query_points(
        COL,
        prefetch=[models.Prefetch(query=qd, using="dense", limit=10),
                  models.Prefetch(query=sv(qs), using="bm25", limit=10)],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=3, with_payload=True,
    ).points

    print("\nQuery:", q)
    for p in res:
        print(f"  {p.score:.4f}  [{p.payload['specialty']}]  {p.payload['text'][:70]}")

    assert res[0].payload["specialty"] == "cardiology", "hybrid search ranked wrong doc first"

    f = models.Filter(must=[models.FieldCondition(key="specialty",
                            match=models.MatchValue(value="endocrinology"))])
    res2 = client.query_points(COL, query=qd, using="dense", query_filter=f, limit=3,
                               with_payload=True).points
    assert all(p.payload["specialty"] == "endocrinology" for p in res2)
    print("\nfilter OK")

    client.delete_collection(COL)
    print("SMOKE TEST PASSED")

if __name__ == "__main__":
    main()
