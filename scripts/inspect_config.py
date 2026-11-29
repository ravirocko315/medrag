from qdrant_client import QdrantClient
c = QdrantClient(url="http://127.0.0.1:6333")
for n in ("med_kb_v3", "zz_restart_test"):
    p = c.get_collection(n).config
    print(n)
    print("  vectors :", p.params.vectors)
    print("  sparse  :", p.params.sparse_vectors)
    print("  quant   :", p.quantization_config)
