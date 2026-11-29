import io
p = r"medrag\retrieval\embedder.py"
src = io.open(p, encoding="utf-8-sig").read()

old = 'DEV = "cuda" if torch.cuda.is_available() else "cpu"\n'
new = '''DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV != "cuda":
    _msg = ("CUDA not available: models will run on CPU (about 10x slower). "
            "Install torch from the cu126 index (see README).")
    if settings.require_cuda:
        raise RuntimeError(_msg + " MEDRAG_REQUIRE_CUDA is set, so refusing to start.")
    print("WARNING:", _msg)
'''
assert src.count(old) == 1, "DEV line not found exactly once; file not changed"
io.open(p, "w", encoding="utf-8", newline="\n").write(src.replace(old, new))
print("patched")
