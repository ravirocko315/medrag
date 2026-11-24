import sys
from medrag.eval import kb

q = " ".join(sys.argv[1:]).lower()
titles = sorted(kb.all_titles(kb.client()))
hits = [t for t in titles if q in t.lower()]
print(f"{len(titles)} titles in KB; {len(hits)} match '{q}':")
for t in hits:
    print("  ", t)
