"""Why are stored dense vectors zero?  python -m scripts.check_dense2"""
import numpy as np
import torch
import transformers
from qdrant_client import QdrantClient
from transformers import AutoModel, AutoTokenizer
from medrag.config import settings

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| device", DEV)

# 1. How many stored dense vectors are all-zero or NaN?
c = QdrantClient(url=settings.qdrant_url)
total = zero = nan = 0
off = None
while True:
    pts, off = c.scroll(settings.live_alias, limit=256, offset=off,
                        with_payload=False, with_vectors=["dense"])
    for p in pts:
        v = np.array(p.vector["dense"])
        total += 1
        if np.isnan(v).any():
            nan += 1
        elif np.linalg.norm(v) == 0.0:
            zero += 1
    if off is None:
        break
print(f"\nstored dense vectors: {total} | all-zero: {zero} | NaN: {nan}")

# 2. Does the model produce real embeddings right now?
TEXT = ("[MedlinePlus] Heart Attack > What are the symptoms of a heart attack? "
        "Chest discomfort, shortness of breath.")


def probe(label, name, **kw):
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModel.from_pretrained(name, **kw).to(DEV).eval()
    x = tok([TEXT], truncation=True, padding=True, max_length=512,
            return_tensors="pt").to(DEV)
    with torch.no_grad():
        h = mod(**x).last_hidden_state[:, 0, :]
    w = mod.embeddings.word_embeddings.weight
    print(f"{label}: param dtype={w.dtype} | mean|embedding weight|="
          f"{w.float().abs().mean().item():.5f} | CLS raw norm="
          f"{h.float().norm().item():.3f} | NaN={torch.isnan(h).any().item()}"
          f" | first3={[round(t, 3) for t in h[0, :3].float().tolist()]}")
    del mod
    if DEV == "cuda":
        torch.cuda.empty_cache()


print()
probe("article encoder (as in code)   ", settings.article_encoder)
probe("article encoder (float32 forced)", settings.article_encoder,
      torch_dtype=torch.float32)
probe("query encoder   (as in code)   ", settings.query_encoder)
probe("query encoder   (float32 forced)", settings.query_encoder,
      torch_dtype=torch.float32)
