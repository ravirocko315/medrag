import sys
from medrag.schemas import RagRequest
from medrag.retrieval.search import Retriever

q = " ".join(sys.argv[1:]) or "how is type 2 diabetes treated"
r = Retriever()
res = r.retrieve(RagRequest(request_id="demo", message=q), k_final=5)

print("QUERY:", q)
for i, x in enumerate(res, 1):
    print(f"\n#{i}  rerank={x['score']:.3f}  (was RRF rank {x['rrf_rank'] + 1})")
    print(f"    {x['title']} > {x['section']}")
    print(f"    {x['url']}")
    print("    ", x["text"].split("\n", 1)[-1][:170].replace("\n", " "))
