import re
import uuid
import hashlib
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str                      # header + body: this is what gets embedded and shown to the LLM
    meta: dict = field(default_factory=dict)


def approx_tokens(s: str) -> float:
    return len(s.split()) * 1.3


def _units(text: str) -> list[str]:
    """Split into sentence-ish units, keeping paragraph and bullet boundaries."""
    units = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("- "):
            units.append(line)                        # a bullet is one unit
        else:
            units += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line) if s]
    return units


def chunk_sections(title, sections, meta, extra="", max_tok=350, overlap_units=1):
    """
    sections: list of dicts {"heading": str, "text": str, "population": [..]}
    Every chunk gets a contextual header so it is self-describing for the
    embedder, the reranker and the LLM.
    """
    out = []
    for sec in sections:
        heading, units = sec["heading"], _units(sec["text"])
        buf, cur = [], 0.0
        for u in units:
            t = approx_tokens(u)
            if buf and cur + t > max_tok:
                out.append(_make(title, heading, buf, meta, extra, sec))
                buf = buf[-overlap_units:] if overlap_units else []
                cur = sum(approx_tokens(x) for x in buf)
            buf.append(u)
            cur += t
        if buf:
            out.append(_make(title, heading, buf, meta, extra, sec))
    return out


def _make(title, heading, units, meta, extra, sec):
    body = "\n".join(units)
    header = f"[{meta['source']}] {title} > {heading}"
    if extra:
        header += f" ({extra})"
    text = header + "\n" + body
    # deterministic id -> re-ingesting the same content is idempotent
    cid = hashlib.sha1((meta["doc_id"] + "|" + heading + "|" + body).encode()).hexdigest()[:32]
    return Chunk(
        text=text,
        meta={**meta, "title": title, "section": heading,
              "population": sec.get("population", ["all"]),
              "chunk_id": cid, "point_id": str(uuid.UUID(cid))},
    )
