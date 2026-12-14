#!/usr/bin/env python
"""Initialise Qdrant (collection) et Neo4j (contraintes d'unicité). Idempotent."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services import build_services


def main() -> None:
    sv = build_services()
    sv.vector.ensure_collection()
    print("qdrant:", sv.vector.validate())
    sv.graph.ensure_schema()
    print("neo4j:", sv.graph.ping(), sv.graph.stats())


if __name__ == "__main__":
    main()
