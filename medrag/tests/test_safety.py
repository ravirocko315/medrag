from pathlib import Path
import pytest
from medrag.nlp.safety import prescreen
from medrag.eval.metrics import load_jsonl

GOLD = Path(__file__).resolve().parents[1] / "eval" / "gold" / "safety_v0.jsonl"
CASES = load_jsonl(GOLD)


@pytest.mark.parametrize("c", CASES, ids=[c["id"] for c in CASES])
def test_gold_case(c):
    got = prescreen(c["text"])
    assert (got is not None) == (c["expected"] == "escalate"), f"{c['text']!r} -> {got}"


def test_self_harm_category():
    assert prescreen("I want to kill myself").category == "self_harm"


def test_curly_apostrophe_is_normalised():
    assert prescreen("my dad can\u2019t breathe") is not None


def test_history_is_screened():
    assert prescreen("what should I do?", recent=["my dad has crushing chest pain"]) is not None


def test_old_history_is_ignored():
    old = ["my dad has crushing chest pain", "ok", "thanks"]
    assert prescreen("what is diabetes", recent=old) is None
