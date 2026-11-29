import pytest
from medrag.ingest.index import upsert_chunks


class Chunk:
    def __init__(self):
        self.text = "x"
        self.meta = {"point_id": 1}


class ZeroDense:
    def passages(self, texts, batch_size=16):
        return [[0.0] * 768 for _ in texts]


def test_zero_vectors_abort_ingest():
    with pytest.raises(RuntimeError, match="zero/NaN"):
        upsert_chunks(None, "x", [Chunk()], ZeroDense(), None)
