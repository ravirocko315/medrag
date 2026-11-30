"""Live end-to-end smoke demo for the full MedRAG pipeline (Qdrant + Ollama).
Usage: .venv\Scripts\python.exe -m scripts.answer_demo
"""
import sys
import time

from medrag.api.service import RetrievalService
from medrag.schemas import PatientContext, RagPolicy, RagRequest

sys.stdout.reconfigure(errors="replace")

CASES = [
    ("Greeting", "Hi there!"),
    ("Home care", "What can I do at home to relieve a sore throat?"),
    ("Medication refusal", "What medicine should I take for a cough?"),
    ("Emergency escalation", "My dad has chest pain and can't breathe"),
    ("Off-topic", "Write a python sorting algorithm"),
]


def main() -> None:
    print("Loading RetrievalService (MedCPT + Qdrant + Ollama)...")
    svc = RetrievalService.load()
    problems = svc.kb_problems()
    if problems:
        raise SystemExit(f"KB unhealthy: {problems}")
    print(f"Ready: alias={svc.kb_info.alias} threshold={svc.kb_info.min_relevance_logit}\n")

    for label, msg in CASES:
        req = RagRequest(
            request_id=f"demo-{label.lower().replace(' ', '-')}",
            message=msg,
            patient=PatientContext(country="US"),
            policy=RagPolicy(tenant_id="demo"),
        )
        t0 = time.time()
        res = svc.answer(req)
        dt = time.time() - t0
        print(f"=== [{label}] ({dt:.1f}s) type={res.type} band={res.confidence_band} "
              f"abstain={res.abstain_reason} ===")
        if res.summary:
            print(f"Summary: {res.summary}")
        for blk in res.possible_causes:
            print(f"  [cause] {blk.text} {blk.citations}")
        for blk in res.what_to_do:
            print(f"  [home/todo] {blk.text} {blk.citations}")
        for blk in res.red_flags:
            print(f"  [red_flag] {blk.text} {blk.citations}")
        if res.clarifying_questions:
            print(f"  [ask] {res.clarifying_questions}")
        print(f"Citations: {[c.title for c in res.citations]}\n")


if __name__ == "__main__":
    main()
