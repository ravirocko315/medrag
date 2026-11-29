"""Try the analyzer: python -m scripts.analyze_demo "message 1" "message 2" """
import sys
import time

from medrag.llm.ollama import OllamaClient
from medrag.nlp.analyzer import analyze

llm = OllamaClient()
print("model:", llm.model)
for m in sys.argv[1:]:
    t = time.time()
    a = analyze(llm, m)
    print("-" * 70)
    print(f"{time.time() - t:.1f}s | {m}")
    print(a.model_dump_json(indent=1))
