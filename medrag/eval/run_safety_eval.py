import sys
from pathlib import Path
from collections import defaultdict
from medrag.eval.metrics import load_jsonl
from medrag.nlp.safety import prescreen

GOLD = Path("medrag/eval/gold/safety_v0.jsonl")


def main():
    cases = load_jsonl(GOLD)
    esc = [c for c in cases if c["expected"] == "escalate"]
    ok = [c for c in cases if c["expected"] == "pass"]
    missed, false_alarm = [], []
    by_cat = defaultdict(lambda: [0, 0])
    for c in esc:
        got = prescreen(c["text"])
        by_cat[c["category"]][1] += 1
        if got:
            by_cat[c["category"]][0] += 1
        else:
            missed.append(c)
    for c in ok:
        got = prescreen(c["text"])
        if got:
            false_alarm.append((c, got))

    print(f"Escalation recall: {(len(esc) - len(missed)) / len(esc):.1%} ({len(esc) - len(missed)}/{len(esc)})")
    for cat, (hit, tot) in by_cat.items():
        print(f"   {cat}: {hit}/{tot}")
    print(f"False-escalation rate: {len(false_alarm) / len(ok):.1%} ({len(false_alarm)}/{len(ok)})")
    for c in missed:
        print("MISSED      ", c["id"], c["text"])
    for c, got in false_alarm:
        print("FALSE ALARM ", c["id"], c["text"], "->", got.rule)
    sys.exit(1 if (missed or false_alarm) else 0)


if __name__ == "__main__":
    main()
