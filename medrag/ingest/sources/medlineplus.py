import re
import io
import zipfile
import datetime as dt
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin

import httpx
from lxml import etree
from lxml import html as lhtml

INDEX_URL = "https://medlineplus.gov/xml.html"
RAW_DIR = Path("data/raw/medlineplus")
MIN_CHARS = 100


def download_latest() -> Path:
    """Finds the current health-topics XML link on the MedlinePlus XML page and downloads it."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as c:
        page = c.get(INDEX_URL)
        page.raise_for_status()
        links = re.findall(r'href="([^"]*mplus_topics_[^"]*\.(?:zip|xml))"', page.text)
        if not links:
            raise RuntimeError(
                "Could not find the topics file link. Download it manually from "
                f"{INDEX_URL} and run with --file <path>.")
        link = next((l for l in links if l.endswith(".zip")), links[0])
        url = urljoin(INDEX_URL, link)
        print("downloading", url)
        r = c.get(url)
        r.raise_for_status()
    if url.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            name = next(n for n in z.namelist() if n.endswith(".xml"))
            out = RAW_DIR / Path(name).name
            out.write_bytes(z.read(name))
    else:
        out = RAW_DIR / Path(url).name
        out.write_bytes(r.content)
    print("saved", out)
    return out


def html_to_text(fragment: str) -> str:
    """Flat text version (kept for reference/debugging; parse() now uses html_to_sections)."""
    if not fragment:
        return ""
    root = lhtml.fragment_fromstring(fragment, create_parent="div")
    for el in root.iter("p", "ul", "ol", "li", "h2", "h3", "h4", "br"):
        el.tail = "\n" + (el.tail or "")
    for li in root.iter("li"):
        li.text = "- " + (li.text or "")
    lines = [" ".join(l.split()) for l in root.text_content().splitlines()]
    return "\n".join(l for l in lines if l)


def _el_text(el) -> str:
    if el.tag in ("ul", "ol"):
        return "\n".join("- " + " ".join(li.text_content().split()) for li in el.iter("li"))
    return " ".join(el.text_content().split())


def html_to_sections(fragment: str) -> list[dict]:
    """Split a MedlinePlus summary into sections on its h2/h3/h4 headings.
    If a topic has no headings, everything lands in one 'Summary' section."""
    if not fragment:
        return []
    root = lhtml.fragment_fromstring(fragment, create_parent="div")
    sections, heading, buf = [], "Summary", []

    def flush():
        text = "\n".join(x for x in buf if x)
        if text:
            sections.append({"heading": heading, "text": text, "population": ["all"]})

    if root.text and root.text.strip():
        buf.append(" ".join(root.text.split()))
    for el in root:
        if isinstance(el.tag, str):                      # skip HTML comments / processing instructions
            if el.tag in ("h2", "h3", "h4"):
                flush()
                buf.clear()
                heading = " ".join(el.text_content().split()) or "Summary"
            else:
                buf.append(_el_text(el))
        if el.tail and el.tail.strip():
            buf.append(" ".join(el.tail.split()))
    flush()
    return sections


def _date(s):
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass
    return None


def parse(path: Path):
    """Returns (docs, rejected_counter). Each doc = (title, sections, meta, extra)."""
    root = etree.parse(str(path)).getroot()
    today = dt.date.today().isoformat()
    docs, rejected = [], Counter()
    for t in root.iter("health-topic"):
        if t.get("language") != "English":
            rejected["not_english"] += 1
            continue
        title, url, tid = t.get("title"), t.get("url"), t.get("id")
        sections = html_to_sections(t.findtext("full-summary") or "")
        if not (title and url and tid):
            rejected["missing_metadata"] += 1
            continue
        if sum(len(s["text"]) for s in sections) < MIN_CHARS:
            rejected["too_short"] += 1
            continue
        also = [e.text.strip() for e in t.findall("also-called") if e.text]
        groups = [e.text.strip() for e in t.findall("group") if e.text]
        mesh = [e.text.strip() for e in t.findall("mesh-heading/descriptor") if e.text]
        meta = {
            "doc_id": f"medlineplus:{tid}", "source": "MedlinePlus", "doc_type": "patient_education",
            "evidence_tier": 3, "version": "", "pub_date": _date(t.get("date-created")),
            "retrieved_at": today, "url": url, "license": "NLM-public",
            "tenant_id": "global", "superseded": False, "region": "US", "lang": "en",
            "specialty": groups, "mesh": mesh, "also_called": also,
        }
        extra = ("also called: " + ", ".join(also)) if also else ""
        docs.append((title, sections, meta, extra))
    return docs, rejected
