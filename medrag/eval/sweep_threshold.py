import json
import math
import datetime as dt
from pathlib import Path

SRC = Path("data/eval/retrieval_scores.json")
OUT = Path("medrag/eval/calibration.json")
MARGIN_LOGIT = 1.0        # bias toward abstaining


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def main():
    data = json.loads(SRC.read_text(encoding="utf-8"))
    rows = data["rows"]
    ans = [r["top_logit"] for r in rows if r["expected"] == "answer"]
    off = [r["top_logit"] for r in rows if r["expected"] == "abstain" and r["kind"] == "offtopic"]
    hard = [r for r in rows if r["expected"] == "abstain" and r["kind"] != "offtopic"]

    print(f"answerable n={len(ans)} | offtopic n={len(off)} | medical_uncovered n={len(hard)}")
    print(f"answerable logits: min {min(ans):+.2f}, p10 {sorted(ans)[len(ans)//10]:+.2f}, "
          f"median {sorted(ans)[len(ans)//2]:+.2f}")
    print(f"offtopic logits:   max {max(off):+.2f}")

    print("\nthreshold(logit) | answerable wrongly abstained | offtopic wrongly answered | uncovered-medical wrongly answered")
    for t in [x / 2 for x in range(-12, 13)]:
        fa = sum(1 for s in ans if s < t) / len(ans)
        oa = sum(1 for s in off if s >= t) / len(off)
        ha = sum(1 for r in hard if r["top_logit"] >= t) / max(1, len(hard))
        print(f"  {t:+5.1f}  ->  {fa:5.0%}   {oa:5.0%}   {ha:5.0%}")

    t = max(off) + MARGIN_LOGIT
    fa = sum(1 for s in ans if s < t) / len(ans)
    print(f"\nRECOMMENDED min_relevance: logit {t:+.2f} (score {sigmoid(t):.4f})")
    print(f"  -> would wrongly abstain on {fa:.0%} of answerable questions")
    for r in hard:
        verdict = "PASSES threshold (must be caught by the generator/verifier)" if r["top_logit"] >= t else "blocked"
        print(f"  hard negative [{r['id']}] logit {r['top_logit']:+.2f}: {verdict}")

    if len(off) < 20:
        print("\nNOTE: fewer than 20 off-topic negatives, so this threshold is a rough estimate. "
              "Add more negatives before trusting it.")
    if fa > 0.15:
        print("WARNING: false-abstain rate above 15%. Retrieval or chunking needs work, not a lower threshold.")

    OUT.write_text(json.dumps({
        "min_relevance_logit": round(t, 3), "min_relevance_score": round(sigmoid(t), 5),
        "n_answerable": len(ans), "n_offtopic": len(off), "n_hard_negatives": len(hard),
        "kb_collection": data["collection"], "date": dt.date.today().isoformat(),
        "reviewed_by": None}, indent=1), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
