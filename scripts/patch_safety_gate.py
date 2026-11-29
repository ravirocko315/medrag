import io
p = r"medrag\nlp\safety.py"
src = io.open(p, encoding="utf-8-sig").read()

old = '''def _is_educational(t: str) -> bool:
    if len(t.split()) > 14:
        return False
    return bool(_EDU_START.match(t)) and not _NOT_EDU.search(t)
'''
new = '''def _is_educational(t: str) -> bool:
    if len(t.split()) > 14:
        return False
    m = _EDU_START.match(t)
    if not m:
        return False
    # Look for personal/urgent markers only AFTER the opener,
    # so "tell me about ..." is not penalised for the word "me".
    return not _NOT_EDU.search(t[m.end():])
'''
assert src.count(old) == 1, "old function text not found exactly once; file not changed"
io.open(p, "w", encoding="utf-8", newline="\n").write(src.replace(old, new))
print("patched")
