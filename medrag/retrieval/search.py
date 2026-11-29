import math
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from qdrant_client import QdrantClient, models

from medrag.config import settings
from medrag.schemas import RagRequest
from medrag.retrieval.embedder import DenseEmbedder, SparseEmbedder, DEV


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class Reranker:
    """MedCPT cross-encoder. Output is a raw relevance logit; we map it with sigmoid.
    It is a ranking score, NOT a calibrated probability. The abstain threshold is
    calibrated on the gold set in Step 4."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(settings.reranker)
        self.mod = AutoModelForSequenceClassification.from_pretrained(settings.reranker).to(DEV).eval()

    @torch.no_grad()
    def score(self, query: str, texts: list[str], batch_size: int = 16) -> list[float]:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            x = self.tok([[query, t] for t in batch], truncation=True, padding=True,
                         max_length=512, return_tensors="pt").to(DEV)
            logits = self.mod(**x).logits.squeeze(dim=1)
            out += logits.reshape(-1).tolist()
        return out


def build_filter(req: RagRequest) -> models.Filter:
    """Built ONLY from the trusted request context (policy + patient), never from user text."""
    must = [
        models.FieldCondition(key="superseded", match=models.MatchValue(value=False)),
        models.FieldCondition(key="tenant_id",
                              match=models.MatchAny(any=["global", req.policy.tenant_id])),
        models.FieldCondition(key="evidence_tier", range=models.Range(lte=req.policy.min_evidence_tier)),
    ]
    if req.patient.age_years is not None and req.patient.age_years < 18:
        must.append(models.FieldCondition(key="population",
                                          match=models.MatchAny(any=["pediatric", "all"])))
    if req.patient.pregnant:
        must.append(models.FieldCondition(key="population",
                                          match=models.MatchAny(any=["pregnancy", "all"])))
    return models.Filter(must=must)


def _sv(s):
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


class Retriever:
    def __init__(self):
        self.client = QdrantClient(url=settings.qdrant_url)
        self.dense = DenseEmbedder()
        self.sparse = SparseEmbedder()
        self.reranker = Reranker()

    def retrieve(self, req: RagRequest, queries: list[str] | None = None,
                 rerank_query: str | None = None, k_final: int = 8,
                 per_doc_cap: int = 3, pool_per_query: int = 100) -> list[dict]:
        # `queries` (original + rewrites + synonym queries) boost RECALL.
        # `rerank_query` (the clarified question) decides the final ORDER.
        queries = queries or [req.message]
        rerank_query = rerank_query or queries[0]
        flt = build_filter(req)

        dvs, svs = self.dense.queries(queries), self.sparse.queries(queries)
        pool: dict = {}
        for dv, sv in zip(dvs, svs):
            pts = self.client.query_points(
                settings.live_alias,
                prefetch=[models.Prefetch(query=dv, using="dense", limit=max(60, pool_per_query), filter=flt),
                          models.Prefetch(query=_sv(sv), using="bm25", limit=max(60, pool_per_query), filter=flt)],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=pool_per_query, with_payload=True,
            ).points
            for rank, p in enumerate(pts):
                if p.id not in pool:
                    pool[p.id] = (rank, p)
        if not pool:
            return []

        cands = list(pool.values())                     # [(rrf_rank, point)]
        logits = self.reranker.score(rerank_query, [p.payload["text"] for _, p in cands])
        scored = sorted(zip(logits, cands), key=lambda x: -x[0])

        out, per_doc = [], {}
        for logit, (rrf_rank, p) in scored:             # diversity: cap chunks per document
            d = p.payload["doc_id"]
            if per_doc.get(d, 0) >= per_doc_cap:
                continue
            per_doc[d] = per_doc.get(d, 0) + 1
            out.append({"score": sigmoid(logit), "logit": logit, "rrf_rank": rrf_rank,
                        "point_id": p.id, **p.payload})
            if len(out) == k_final:
                break
        return out


