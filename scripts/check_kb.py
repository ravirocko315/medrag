"""Health check for the live KB: python -m scripts.check_kb"""
import sys
from qdrant_client import QdrantClient
from medrag.config import settings
from medrag.ingest.index import verify_collection

c = QdrantClient(url=settings.qdrant_url)
problems = verify_collection(c, settings.live_alias)
if problems:
    print("UNHEALTHY:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("KB healthy")
