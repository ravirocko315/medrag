from qdrant_client import QdrantClient
from medrag.config import settings


def client() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url)


def all_titles(c: QdrantClient) -> set[str]:
    titles, offset = set(), None
    while True:
        pts, offset = c.scroll(settings.live_alias, limit=500, offset=offset,
                               with_payload=["title"], with_vectors=False)
        titles.update(p.payload["title"] for p in pts if p.payload and p.payload.get("title"))
        if offset is None:
            break
    return titles


def live_collection(c: QdrantClient) -> str:
    for a in c.get_aliases().aliases:
        if a.alias_name == settings.live_alias:
            return a.collection_name
    return "?"
