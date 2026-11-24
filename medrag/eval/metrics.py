import json


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:      # utf-8-sig: PowerShell writes a BOM
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: {e}")
    return rows


def norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def ranked_titles(results: list[dict]) -> list[str]:
    """Distinct document titles in rank order (a doc can own several chunks)."""
    seen, out = set(), []
    for r in results:
        t = norm(r["title"])
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def rank_of_first_hit(ranked: list[str], relevant: list[str], k: int = 8):
    """1-based rank of the first acceptable document within top-k, else None."""
    rel = {norm(x) for x in relevant}
    for i, t in enumerate(ranked[:k], 1):
        if t in rel:
            return i
    return None
