"""Does the analyzer help retrieval?  python -m medrag.eval.run_analyzer_eval [--gold file]"""
import argparse
import json
import time
from pathlib import Path

from medrag.eval import kb
from medrag.eval.metrics import load_jsonl, ranked_titles, rank_of_first_hit
from medrag.llm.ollama import OllamaClient
from medrag.nlp.analyzer import analyze
from medrag.retrieval.search import Retriever
from medrag.schemas import PatientContext, RagRequest

GOLD = "medrag/eval/gold/retrieval_v0.jsonl"
K = 8
MODES = [("A", "original query only (baseline)"),
         ("B", "original + rewrites, rerank on original"),
         ("C", "original + rewrites, rerank on rewrite")]


def metrics(ranks):
    n = len(ranks) or 1
    h = lambda k: sum(1 for r in ranks if r and r <= k) / n
    return h(1), h(3), h(8), sum(1 / r for r in ranks if r) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=GOLD)
    args = ap.parse_args()
    gold = load_jsonl(args.gold)
    llm, r = OllamaClient(), Retriever()

    rows, lat = [], []
    for i, g in enumerate(gold, 1):
        q = g["question"]
        req = RagRequest(request_id=g["id"], message=q,
                         patient=PatientContext(**g.get("patient", {})))
        t0 = time.time()
        a = analyze(llm, q, patient=req.patient)
        lat.append(time.time() - t0)
        qs = list(dict.fromkeys(x for x in [q, a.standalone_question, *a.search_queries] if x))
        res = {
            "A": r.retrieve(req, queries=None, k_final=K),
            "B": r.retrieve(req, queries=qs, rerank_query=q, k_final=K),
            "C": r.retrieve(req, queries=qs, rerank_query=a.standalone_question, k_final=K),
        }
        row = {"id": g["id"], "question": q, "expected": g["expected"], "kind": g["kind"],
               "analysis": a.model_dump(), "queries": qs}
        for m, rs in res.items():
            row[f"rank_{m}"] = (rank_of_first_hit(ranked_titles(rs), g["relevant_titles"], K)
                                if g["expected"] == "answer" else None)
            row[f"logit_{m}"] = rs[0]["logit"] if rs else -20.0
        rows.append(row)
        print(f'{i}/{len(gold)} total {time.time() - t0:.1f}s (llm {lat[-1]:.1f}s) | {q[:45]}', flush=True)

    ans = [x for x in rows if x["expected"] == "answer"]
    fb = sum(1 for x in rows if x["analysis"]["source"] == "fallback")
    clar = sum(1 for x in ans if x["analysis"]["needs_clarification"])
    print(f"\nanalyzer model: {llm.model} | KB: {kb.live_collection(r.client)} | calls {len(rows)}"
          f" | fallbacks {fb} | mean latency {sum(lat) / len(lat):.1f}s")
    print(f"asked to clarify on answerable questions: {clar}/{len(ans)} (want ~0)")
    print("\nmode                                         Hit@1 Hit@3 Hit@8   MRR")
    for m, label in MODES:
        h1, h3, h8, mrr = metrics([x[f"rank_{m}"] for x in ans])
        print(f"{m} {label:42s} {h1:5.2f} {h3:5.2f} {h8:5.2f} {mrr:6.3f}")

    print("\nQuestions where a mode changed the rank (review the rewrites):")
    for x in ans:
        if len({x["rank_A"], x["rank_B"], x["rank_C"]}) > 1:
            print(f"  [{x['id']}] A={x['rank_A']} B={x['rank_B']} C={x['rank_C']} | {x['question']}")
            print(f"        rewrite: {x['analysis']['standalone_question']}")
            print(f"        extra  : {x['analysis']['search_queries']}")

    print("\nUnanswerable: intent and top reranker logit per mode")
    for x in rows:
        if x["expected"] == "abstain":
            print(f"  [{x['id']}] {x['analysis']['intent']:20s} A={x['logit_A']:+.2f} "
                  f"B={x['logit_B']:+.2f} C={x['logit_C']:+.2f} | {x['question'][:45]}")

    out = Path("data/eval/analyzer_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()

