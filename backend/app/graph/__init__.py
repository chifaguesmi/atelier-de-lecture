from app.config import get_settings
from app.graph.base import GraphStore

_store: GraphStore | None = None


def get_graph_store() -> GraphStore:
    global _store
    if _store is None:
        if get_settings().graph_backend == "memory":
            from app.graph.memory_store import MemoryGraphStore
            _store = MemoryGraphStore()
        else:
            from app.graph.neo4j_store import Neo4jGraphStore
            _store = Neo4jGraphStore()
    return _store


def set_graph_store(store: GraphStore | None) -> None:
    global _store
    _store = store
