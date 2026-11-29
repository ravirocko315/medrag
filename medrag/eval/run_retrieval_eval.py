import argparse
import json
import datetime as dt
from collections import defaultdict
from pathlib import Path

from medrag.schemas import RagRequest, PatientContext
from medrag.retrieval.search import Retriever
from medrag.eval.metrics import load_jsonl, ranked_titles, rank_of_first_hit
from medrag.eval import kb

GOLD = Path("medrag/eval/gold/retrieval_v0.jsonl")
OUT = Path("data/eval/retrieval_scores.json")
K = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(GOLD))
    args = ap.parse_args()
    gold_path = Path(args.gold)
    out_path = OUT if gold_path == GOLD else Path("data/eval") / f"scores_{gold_path.stem}.json"

    gold = load_jsonl(gold_path)
    r = Retriever()
    rows = []
    for g in gold:
        req = RagRequest(request_id=g["id"], message=g["question"],
                         patient=PatientContext(**g.get("patient", {})))
        res = r.retrieve(req, queries=None, k_final=K)
        ranked = ranked_titles(res)
        rank = rank_of_first_hit(ranked, g["relevant_titles"], K) if g["expected"] == "answer" else None
        rows.append({
            "id": g["id"], "question": g["question"], "expected": g["expected"],
            "kind": g["kind"], "specialty": g.get("specialty", ""),
            "relevant_titles": g["relevant_titles"], "ranked": ranked,
            "rank": rank,
            "top_score": res[0]["score"] if res else 0.0,
            "top_logit": res[0]["logit"] if res else -20.0,
            "top_title": res[0]["title"] if res else None,
            "top_section": res[0]["section"] if res else None,
        })

    ans = [x for x in rows if x["expected"] == "answer"]
    n = len(ans) or 1
    hit = lambda k: sum(1 for x in ans if x["rank"] and x["rank"] <= k) / n
    mrr = sum(1 / x["rank"] for x in ans if x["rank"]) / n

    print(f"\nGold file: {gold_path} | KB collection: {kb.live_collection(r.client)} | answerable: {len(ans)}")
    print(f"Hit@1 {hit(1):.2f} | Hit@3 {hit(3):.2f} | Hit@8 {hit(8):.2f} | MRR {mrr:.3f}")

    by_spec = defaultdict(list)
    for x in ans:
        by_spec[x["specialty"]].append(x)
    print("\nBy specialty (Hit@8, n):")
    for s, xs in sorted(by_spec.items()):
        h = sum(1 for x in xs if x["rank"]) / len(xs)
        print(f"  {s:20s} {h:.2f}  n={len(xs)}")

    print("\nNot ranked #1 (check these):")
    for x in ans:
        if x["rank"] != 1:
            print(f"  [{x['id']}] rank={x['rank']} | {x['question']}")
            print(f"        wanted {x['relevant_titles']}")
            print(f"        got    {x['ranked'][:3]} (top section: {x['top_section']})")

    print("\nUnanswerable questions: top reranker score")
    for x in rows:
        if x["expected"] == "abstain":
            print(f"  [{x['id']}] {x['kind']:18s} score={x['top_score']:.4f} logit={x['top_logit']:+.2f} "
                  f"| {x['question'][:55]} -> {x['top_title']}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"collection": kb.live_collection(r.client),
                                    "date": dt.date.today().isoformat(), "rows": rows},
                                   indent=1), encoding="utf-8")
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
