import sys
import difflib
from medrag.eval.metrics import load_jsonl, norm
from medrag.eval import kb

DEFAULT = "medrag/eval/gold/retrieval_v0.jsonl"
REQUIRED = ["id", "question", "expected", "relevant_titles", "kind"]


def main(path):
    rows = load_jsonl(path)
    by_norm = {norm(t): t for t in kb.all_titles(kb.client())}
    errors, warns, ids = [], [], set()

    for r in rows:
        rid = r.get("id", "?")
        for k in REQUIRED:
            if k not in r:
                errors.append(f"{rid}: missing '{k}'")
        if rid in ids:
            errors.append(f"{rid}: duplicate id")
        ids.add(rid)
        if r.get("expected") not in ("answer", "abstain"):
            errors.append(f"{rid}: expected must be answer|abstain")
        rel = r.get("relevant_titles", [])
        if r.get("expected") == "answer":
            if not rel:
                errors.append(f"{rid}: answerable but no relevant_titles")
            found = [t for t in rel if norm(t) in by_norm]
            for t in rel:
                if norm(t) not in by_norm:
                    sug = difflib.get_close_matches(t, list(by_norm.values()), n=3, cutoff=0.5)
                    warns.append(f"{rid}: title '{t}' not in KB. Close: {sug}")
            if rel and not found:
                errors.append(f"{rid}: NONE of its relevant_titles exist in the KB")

    n_ans = sum(1 for r in rows if r.get("expected") == "answer")
    print(f"{len(rows)} rows | answerable {n_ans} | abstain {len(rows) - n_ans}")
    for w in warns:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print("OK" if not errors else f"{len(errors)} error(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
