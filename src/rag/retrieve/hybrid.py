"""Hybrid search: vector and keyword candidates, fused by rank with RRF."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import psycopg

from rag.embed import EmbeddingClient
from rag.ingest.models import Strategy
from rag.retrieve.fuse import rrf
from rag.retrieve.keyword import search_keyword
from rag.retrieve.models import Hit
from rag.retrieve.vector import QueryEmbeddingCache, search_vector

CANDIDATES = 50


@dataclass(frozen=True)
class HybridSearch:
    """The fused hits, how many candidates each side supplied, and the time of each part (s).

    vector_candidates below `candidates` means HNSW returned fewer rows than asked for, the
    ef_search trap from Step 6. Fusion can only promote what is in the candidate lists.
    """

    hits: list[Hit]
    vector_candidates: int
    keyword_candidates: int
    embed_s: float
    vector_db_s: float
    keyword_s: float
    fuse_s: float


def search_hybrid(
    conn: psycopg.Connection[Any],
    client: EmbeddingClient,
    query: str,
    strategy: Strategy,
    k: int = 10,
    candidates: int = CANDIDATES,
    *,
    cache: QueryEmbeddingCache,
    model: str,
    dims: int,
    clock: Callable[[], float] = time.perf_counter,
) -> HybridSearch:
    """Fetch `candidates` from each side, return the top k after RRF.

    Keyword search runs in "or" mode: in "and" mode half the questions get no keyword
    candidates at all, and hybrid would silently be vector search alone (NOTES.md, Step 7.2).
    Same preconditions as search_vector: register_vector(conn), an idle connection, and
    check_embedding_model once per session.
    """
    # Checked before search_vector embeds, so a bad argument never costs an API call.
    if not 1 <= k <= candidates:
        raise ValueError(f"k must be between 1 and candidates ({candidates}), got {k}")
    vector = search_vector(
        conn, client, query, strategy, candidates, cache=cache, model=model, dims=dims, clock=clock
    )
    started = clock()
    keyword = search_keyword(conn, query, strategy, candidates, mode="or")
    searched = clock()
    hits = rrf([vector.hits, keyword], limit=k)
    fused = clock()
    return HybridSearch(
        hits=hits,
        vector_candidates=len(vector.hits),
        keyword_candidates=len(keyword),
        embed_s=vector.embed_s,
        vector_db_s=vector.db_s,
        keyword_s=searched - started,
        fuse_s=fused - searched,
    )
