"""Ingest a movie graph JSON artifact into one or all graph backends.

Usage:
  python ingest.py --backend all
  python ingest.py --backend neo4j --input artifacts/movie_graph.json
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

from recon_graphrag import (
    CypherGraphWriter,
    EntityEmbedder,
    create_entity_resolver,
    load_graph_document_json,
)

from common import BACKEND_CHOICES, DEFAULT_ARTIFACT_PATH, ensure_indexes, get_backend_targets
from config import EMBEDDING_DIM, get_embedder, get_llm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ingest a neutral movie graph artifact into graph databases."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_ARTIFACT_PATH,
        help="Input JSON artifact path.",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default="all",
        help="Database backend to ingest.",
    )
    parser.add_argument(
        "--embedder-provider",
        choices=["openrouter", "azure_openai", "openai", "sentence-transformer"],
        default=os.getenv("EMBEDDER_PROVIDER", "openrouter"),
    )
    parser.add_argument(
        "--strategy",
        choices=["exact", "normalized", "fuzzy", "hybrid"],
        default="normalized",
        help="Entity resolution strategy (default: normalized).",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["openrouter", "azure_openai", "openai"],
        default=os.getenv("LLM_PROVIDER", "openrouter"),
        help="LLM provider used when --strategy hybrid is selected.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Log per-chunk / per-item detail (DEBUG level).",
    )
    return parser.parse_args()


async def ingest_artifact(
    input_path: Path,
    backend: str,
    embedder_provider: str,
    llm_provider: str,
    strategy: str = "normalized",
) -> dict:
    graph_document = load_graph_document_json(input_path)
    embedder = get_embedder(embedder_provider)
    llm = get_llm(llm_provider) if strategy == "hybrid" else None

    results = {}
    for name, store, index_manager_cls in get_backend_targets(backend):
        print(f"\n=== Ingesting {input_path} into {name} ===")

        ensure_indexes(index_manager_cls, store, EMBEDDING_DIM)

        graph_name = graph_document.document.graph_name
        write_stats = CypherGraphWriter(store).write_graph_document(graph_document)
        print(f"Write complete: {write_stats}")

        store.backfill_descriptions(graph_name)

        print(f"Resolving duplicate entities ({strategy}) ...")
        resolve_kwargs = {"strategy": strategy, "graph_name": graph_name}
        if strategy == "hybrid":
            resolve_kwargs.update({"embedder": embedder, "llm": llm})
        resolution = await create_entity_resolver(store).resolve(**resolve_kwargs)
        print(f"Entity resolution result: {resolution}")

        await EntityEmbedder(store, embedder, graph_name=graph_name).embed_entities()

        validation = store.validate_graph_build(graph_name)
        print(f"Validation: {validation}")

        results[name] = {
            "write_stats": write_stats,
            "entity_resolution": resolution,
            "validation": validation,
        }

    return results


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(
        ingest_artifact(
            args.input,
            args.backend,
            args.embedder_provider,
            args.llm_provider,
            strategy=args.strategy,
        )
    )
