import sys

from medrag.retrieval.search import Retriever
from medrag.schemas import PatientContext, RagPolicy, RagRequest

sys.stdout.reconfigure(errors="replace")
r = Retriever()
req = RagRequest(request_id="diag", message="What are hemorrhoids?",
                 patient=PatientContext(), policy=RagPolicy())
for cap in (3, 10):
    res = r.retrieve(req, k_final=12, per_doc_cap=cap)
    print(f"\nper_doc_cap={cap}")
    for i, x in enumerate(res, 1):
        sw = "swollen" in x["text"].lower()
        print(f"{i:2d} logit={x['logit']:6.2f} rrf={x['rrf_rank'] + 1:3d} swollen={sw!s:5} "
              f"{x['title']} > {x['section']}")
