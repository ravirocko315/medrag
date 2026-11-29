"""Where does the target topic sit at each retrieval stage?
Usage: python -m scripts.diagnose_retrieval g004 g014 g012 g027"""
import re
import sys
from qdrant_client import models

from medrag.config import settings
from medrag.schemas import RagRequest, PatientContext
from medrag.retrieval.search import Retriever, build_filter, _sv
from medrag.eval.metrics import load_jsonl

GOLD = "medrag/eval/gold/retrieval_v0.jsonl"
DEPTH = 200
RERANK_POOL = 100


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def first_rank(points, targets):
    for i, p in enumerate(points, 1):
        if norm(p.payload.get("title")) in targets:
            return i
    return None


def main(ids):
    gold = {g["id"]: g for g in load_jsonl(GOLD)}
    r = Retriever()
    alias = settings.live_alias
    for gid in ids:
        g = gold[gid]
        q = g["question"]
        targets = {norm(t) for t in g["relevant_titles"]}
        req = RagRequest(request_id=gid, message=q,
                         patient=PatientContext(**g.get("patient", {})))
        flt = build_filter(req)
        dv = r.dense.queries([q])[0]
        sv = _sv(r.sparse.queries([q])[0])

        dense = r.client.query_points(
            alias, query=dv, using="dense", query_filter=flt,
            limit=DEPTH, with_payload=True).points
        bm25 = r.client.query_points(
            alias, query=sv, using="bm25", query_filter=flt,
            limit=DEPTH, with_payload=True).points
        fused = r.client.query_points(
            alias,
            prefetch=[models.Prefetch(query=dv, using="dense", limit=60, filter=flt),
                      models.Prefetch(query=sv, using="bm25", limit=60, filter=flt)],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=DEPTH, with_payload=True).points

        pool = fused[:RERANK_POOL]
        logits = r.reranker.score(q, [p.payload["text"] for p in pool])
        ranked = sorted(zip(logits, pool), key=lambda x: -x[0])

        t_rank, t_logit, t_section = None, None, None
        for i, (lg, p) in enumerate(ranked, 1):
            if norm(p.payload.get("title")) in targets:
                t_rank, t_logit, t_section = i, lg, p.payload.get("section")
                break

        print("=" * 78)
        print(f"{gid} | {q}")
        print(f"  wanted: {g['relevant_titles']}")
        print(f"  dense rank of target : {first_rank(dense, targets)}")
        print(f"  bm25  rank of target : {first_rank(bm25, targets)}")
        print(f"  fused rank of target : {first_rank(fused, targets)}"
              f"   (pipeline reranks only the top 30)")
        if t_rank:
            print(f"  after rerank (pool {RERANK_POOL}): chunk rank {t_rank}, "
                  f"logit {t_logit:+.2f}, top logit {ranked[0][0]:+.2f}")
            print(f"  target chunk section : {t_section}")
        else:
            print(f"  target not in the fused top {RERANK_POOL} at all")
        print("  top 8 chunks after rerank:")
        for i, (lg, p) in enumerate(ranked[:8], 1):
            mark = "  <-- target" if norm(p.payload.get("title")) in targets else ""
            print(f"    {i} {lg:+6.2f} {p.payload.get('title')} > "
                  f"{p.payload.get('section')}{mark}")


if __name__ == "__main__":
    main(sys.argv[1:])
