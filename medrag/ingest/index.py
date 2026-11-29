import numpy as np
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


def _check_dense(vecs, where: str):
    """Refuse to store zero / NaN / unnormalised vectors. Embeddings are L2-normalised, so norm ~1."""
    norms = np.linalg.norm(np.asarray(vecs, dtype="float32"), axis=1)
    bad = np.where(~np.isfinite(norms) | (norms < 0.5))[0]
    if len(bad):
        raise RuntimeError(
            f"{len(bad)} of {len(norms)} dense vectors are zero/NaN at {where}. "
            "Aborting ingest. Check torch/transformers versions and the embedder.")


def upsert_chunks(client, name, chunks, dense, sparse, batch=32):
    total = len(chunks)
    for i in range(0, total, batch):
        b = chunks[i:i + batch]
        texts = [c.text for c in b]
        dv = dense.passages(texts, batch_size=batch)
        _check_dense(dv, f"chunks {i}-{i + len(b)}")
        sp = sparse.passages(texts)
        client.upsert(name, points=[
            models.PointStruct(
                id=c.meta["point_id"],
                vector={"dense": d, "bm25": _sv(s)},
                payload={**c.meta, "text": c.text},
            )
            for c, d, s in zip(b, dv, sp)
        ])
        print(f"  upserted {min(i + batch, total)}/{total}", end="\r")
    print()


def verify_collection(client, name, expected=None, probes=5) -> list[str]:
    """Scan every stored vector. Returns a list of problems (empty list = healthy)."""
    problems, total, zero_dense, empty_bm25 = [], 0, 0, 0
    sample, off = [], None
    while True:
        pts, off = client.scroll(name, limit=256, offset=off,
                                 with_payload=False, with_vectors=True)
        for p in pts:
            total += 1
            d = np.asarray(p.vector["dense"], dtype="float32")
            n = float(np.linalg.norm(d))
            if not np.isfinite(n) or n < 0.5:
                zero_dense += 1
            elif len(sample) < probes and total % 600 == 1:
                sample.append((p.id, d.tolist()))
            if len(p.vector["bm25"].indices) == 0:
                empty_bm25 += 1
        if off is None:
            break
    print(f"verify {name}: points={total} | zero/NaN dense={zero_dense} | empty bm25={empty_bm25}")
    if expected is not None and total != expected:
        problems.append(f"point count {total} != expected {expected}")
    if zero_dense:
        problems.append(f"{zero_dense} zero/NaN dense vectors")
    if total and empty_bm25 / total > 0.01:
        problems.append(f"{empty_bm25} empty BM25 vectors (>1%)")
    for pid, vec in sample:
        top = client.query_points(name, query=vec, using="dense", limit=1).points
        if not top or top[0].id != pid:
            problems.append(f"self-retrieval failed for point {pid}")
    return problems


def promote(client: QdrantClient, collection: str, alias: str):
    """Atomically point `alias` at `collection`. Rollback = promote the previous collection."""
    existing = {a.alias_name for a in client.get_aliases().aliases}
    ops = []
    if alias in existing:
        ops.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    ops.append(models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=ops)
