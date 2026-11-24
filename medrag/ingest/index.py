from qdrant_client import QdrantClient, models
from medrag.config import settings


def create_collection(client: QdrantClient, name: str):
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(
            size=settings.dense_dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    client.create_payload_index(name, "tenant_id",
                                models.KeywordIndexParams(type="keyword", is_tenant=True))
    client.create_payload_index(name, "superseded", models.PayloadSchemaType.BOOL)
    client.create_payload_index(name, "evidence_tier", models.PayloadSchemaType.INTEGER)
    for f in ["source", "doc_type", "specialty", "population", "region", "lang", "doc_id"]:
        client.create_payload_index(name, f, models.PayloadSchemaType.KEYWORD)


def _sv(s):
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


def upsert_chunks(client, name, chunks, dense, sparse, batch=32):
    total = len(chunks)
    for i in range(0, total, batch):
        b = chunks[i:i + batch]
        texts = [c.text for c in b]
        dv, sp = dense.passages(texts, batch_size=batch), sparse.passages(texts)
        client.upsert(name, points=[
            models.PointStruct(
                id=c.meta["point_id"],
                vector={"dense": d, "bm25": _sv(s)},
                payload={**c.meta, "text": c.text})
            for c, d, s in zip(b, dv, sp)
        ])
        print(f"  upserted {min(i + batch, total)}/{total}", end="\r")
    print()


def promote(client: QdrantClient, collection: str, alias: str):
    """Atomically point `alias` at `collection`. Rollback = promote the previous collection."""
    existing = {a.alias_name for a in client.get_aliases().aliases}
    ops = []
    if alias in existing:
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    ops.append(models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=ops)
