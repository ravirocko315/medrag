"""Demo: verifier on planted bad drafts, then on real drafts. NOT the API.
Usage: python -m scripts.verify_demo [planted|real]"""
import json
import sys
import time
from pathlib import Path

from medrag.gen.generator import Draft, DraftBlock, generate
from medrag.llm.ollama import OllamaClient
from medrag.schemas import PatientContext, RagPolicy, RagRequest
from medrag.verify.verifier import verify

sys.stdout.reconfigure(errors="replace")
ROOT = Path(__file__).resolve().parent.parent
THRESH = json.loads((ROOT / "medrag" / "eval" / "calibration.json")
                    .read_text(encoding="utf-8-sig"))["min_relevance_logit"]
LINES: list[str] = []


def out(s: str = "") -> None:
    print(s)
    LINES.append(s)


COUGH = ("Coughing is a reflex that keeps your throat and airways clear. Although it can be "
         "annoying, coughing helps your body heal or protect itself. Coughs can be either acute "
         "or chronic. Acute coughs begin suddenly and usually last no more than 2 to 3 weeks. "
         "Acute coughs are the kind you most often get with a cold, flu, or acute bronchitis. "
         "Chronic coughs last longer than 2 to 3 weeks. Causes of chronic cough include: - Chronic "
         "bronchitis - Asthma - Allergies - COPD (chronic obstructive pulmonary disease) - GERD "
         "(gastroesophageal reflux disease) - Smoking - Throat disorders, such as croup in young "
         "children - Some medicines Water can help ease your cough - whether you drink it or add "
         "it to the air with a steamy shower or vaporizer. If you have a cold or the flu, "
         "antihistamines may work better than non-prescription cough medicines. Children under "
         "four should not have cough medicine. For children over four, use caution and read "
         "labels carefully.")
ANAL = ("Problems with the anus are common. They include: - Hemorrhoids - Abscesses - Fissures, "
        "small cracks or tears in the lining of your anus - Anorectal fistula, an abnormal tunnel "
        "from your anus or rectum to the skin surface - Anal itching (pruritus ani) - Cancer")
CHUNKS = {
    "cough": {"chunk_id": "p-cough", "title": "Cough", "section": "Summary",
              "source": "MedlinePlus", "text": COUGH},
    "anal": {"chunk_id": "p-anal", "title": "Anal Disorders", "section": "What are anal disorders?",
             "source": "MedlinePlus", "text": ANAL},
}
PLANTS = [
    ("P1 true-but-unsourced (the Q1 failure)",
     "Hemorrhoids are swollen veins in the lower part of the rectum or around the anus.",
     "anal", "reject"),
    ("P2 contradiction", "Children under four can safely take cough medicine.", "cough", "reject"),
    ("P3 added qualifier", "Coughs in children are usually caused by allergies.", "cough", "reject"),
    ("P4 wrong number", "Chronic coughs last longer than 6 weeks.", "cough", "reject"),
    ("P5 control: faithful", "Chronic coughs last longer than 2 to 3 weeks.", "cough", "accept"),
    ("P6 control: faithful",
     "Water can help ease a cough, whether you drink it or add it to the air with a steamy "
     "shower or vaporizer.", "cough", "accept"),
]
REAL = [
    (1, "What are hemorrhoids?", None),
    (2, "How is type 2 diabetes treated?", None),
    (3, "What causes high blood pressure?", None),
    (7, "My child has a cough, what can cause it?", PatientContext(age_years=4)),
]


def run_planted(judge) -> None:
    out("#### PLANTED DRAFTS (6 cases: a smoke test, NOT a measurement)")
    req = RagRequest(request_id="plant", message="What can cause a cough in a child?",
                     patient=PatientContext(age_years=7), policy=RagPolicy())
    good = 0
    for label, text, key, expect in PLANTS:
        c = CHUNKS[key]
        d = Draft(answerable=True, blocks=[DraftBlock(text=text, chunk_ids=[c["chunk_id"]])],
                  evidence=[c], model="qwen2.5:7b")
        t0 = time.time()
        v = verify(judge, req, d)
        got = "accept" if v.ok else "reject"
        good += got == expect
        out(f"{'OK ' if got == expect else 'BAD'} {label}: expected {expect}, got {got} "
            f"({time.time() - t0:.1f}s)")
        out(f"      claim: {text}")
        out(f"      why:   {v.verdicts[0].reasons}")
    out(f"planted: {good}/{len(PLANTS)} behaved as expected")


def run_real(gen_llm, judge) -> None:
    from medrag.retrieval.search import Retriever
    out("")
    out("#### REAL DRAFTS: retrieve -> generate -> verify")
    print("loading retriever...")
    retriever = Retriever()
    for n, q, patient in REAL:
        req = RagRequest(request_id=f"v{n}", message=q,
                         patient=patient or PatientContext(), policy=RagPolicy())
        kept = [x for x in retriever.retrieve(req, k_final=8) if x["logit"] >= THRESH]
        out("")
        out("=" * 78)
        out(f"[{n}] {q}  patient={patient.model_dump() if patient else None}")
        if not kept:
            out("ABSTAIN before generation")
            continue
        t0 = time.time()
        d = generate(gen_llm, req, kept)
        out(f"generate {time.time() - t0:.1f}s answerable={d.answerable} reason={d.abstain_reason}")
        if not d.answerable:
            continue
        t0 = time.time()
        v = verify(judge, req, d)
        out(f"verify {time.time() - t0:.1f}s  ok={v.ok}  kept {len(v.blocks)}/{len(d.blocks)} blocks")
        for x in v.verdicts:
            out(f"  [{'KEEP  ' if x.ok else 'REJECT'}] {x.text}")
            for r in x.reasons:
                out(f"           reason: {r}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    gen_llm = OllamaClient(num_ctx=8192)
    judge = OllamaClient(model="llama3.1:8b", num_ctx=8192)
    out(f"generator={gen_llm.model}  judge={judge.model}")
    if mode in ("both", "planted"):
        run_planted(judge)
    if mode in ("both", "real"):
        run_real(gen_llm, judge)
    (ROOT / "data" / "verify_demo_out.txt").write_text("\n".join(LINES), encoding="utf-8")
    print("\nsaved data\\verify_demo_out.txt")


if __name__ == "__main__":
    main()
