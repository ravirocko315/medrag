import torch
from transformers import AutoTokenizer, AutoModel
from fastembed import SparseTextEmbedding
from medrag.config import settings

DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV != "cuda":
    _msg = ("CUDA not available: models will run on CPU (about 10x slower). "
            "Install torch from the cu126 index (see README).")
    if settings.require_cuda:
        raise RuntimeError(_msg + " MEDRAG_REQUIRE_CUDA is set, so refusing to start.")
    print("WARNING:", _msg)

class DenseEmbedder:
    """MedCPT is asymmetric: queries and articles use different encoders."""
    def __init__(self):
        self.q_tok = AutoTokenizer.from_pretrained(settings.query_encoder)
        self.q_mod = AutoModel.from_pretrained(settings.query_encoder).to(DEV).eval()
        self.a_tok = AutoTokenizer.from_pretrained(settings.article_encoder)
        self.a_mod = AutoModel.from_pretrained(settings.article_encoder).to(DEV).eval()

    @torch.no_grad()
    def _enc(self, tok, mod, texts, max_len):
        x = tok(texts, truncation=True, padding=True, max_length=max_len,
                return_tensors="pt").to(DEV)
        v = mod(**x).last_hidden_state[:, 0, :]
        return torch.nn.functional.normalize(v, dim=-1).cpu().tolist()

    def queries(self, texts):
        return self._enc(self.q_tok, self.q_mod, texts, 64)

    def passages(self, texts, batch_size=16):
        out = []
        for i in range(0, len(texts), batch_size):
            out += self._enc(self.a_tok, self.a_mod, texts[i:i + batch_size], 512)
        return out

class SparseEmbedder:
    def __init__(self):
        self.m = SparseTextEmbedding(settings.sparse_model)

    def passages(self, texts):
        return list(self.m.passage_embed(texts))

    def queries(self, texts):
        return list(self.m.query_embed(texts))
