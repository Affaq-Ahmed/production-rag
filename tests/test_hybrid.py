"""Hybrid search with both searches replaced by fakes: candidates, fusion, timings."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import psycopg
import pytest

from rag.ingest.models import Strategy
from rag.retrieve import hybrid
from rag.retrieve.fuse import rrf
from rag.retrieve.hybrid import CANDIDATES, search_hybrid
from rag.retrieve.models import Hit, Source
from rag.retrieve.vector import QueryEmbeddingCache, VectorSearch
from tests.test_embed import DIMS, FakeClient

MODEL = "text-embedding-3-small"


def hits(*ids: int, source: Source) -> list[Hit]:
    return [
        Hit(
            chunk_id=i, path=f"{i}.md", heading_path="H", text="t", score=0.5, rank=r, source=source
        )
        for r, i in enumerate(ids, start=1)
    ]


@dataclass
class Searches:
    """Stands in for search_vector and search_keyword, recording how each was called."""

    vector: list[Hit]
    keyword: list[Hit]
    calls: list[tuple[str, int, str]] = field(default_factory=list)

    def search_vector(
        self, conn: Any, client: Any, query: str, strategy: Strategy, k: int, **kwargs: Any
    ) -> VectorSearch:
        self.calls.append(("vector", k, query))
        clock = kwargs["clock"]
        start, end = clock(), clock()
        return VectorSearch(self.vector[:k], embed_s=0.25, db_s=end - start)

    def search_keyword(
        self, conn: Any, query: str, strategy: Strategy, k: int, *, mode: str
    ) -> list[Hit]:
        self.calls.append((f"keyword-{mode}", k, query))
        return self.keyword[:k]


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> Iterator[Searches]:
    fake = Searches(hits(*range(1, 61), source="vector"), hits(5, 70, 1, source="keyword"))
    monkeypatch.setattr(hybrid, "search_vector", fake.search_vector)
    monkeypatch.setattr(hybrid, "search_keyword", fake.search_keyword)
    yield fake


def _hybrid(
    tmp_path: Path, k: int = 10, candidates: int = CANDIDATES, ticks: list[float] | None = None
) -> hybrid.HybridSearch:
    clock = iter(ticks or [0.0, 1.0, 1.0, 1.5, 1.75]).__next__
    return search_hybrid(
        cast(psycopg.Connection[Any], object()),
        FakeClient(),
        "why",
        "fixed",
        k,
        candidates,
        cache=QueryEmbeddingCache(tmp_path / "cache.json"),
        model=MODEL,
        dims=DIMS,
        clock=clock,
    )


def test_fetches_50_from_each_side_and_returns_10(searches: Searches, tmp_path: Path) -> None:
    result = _hybrid(tmp_path)
    assert searches.calls == [("vector", 50, "why"), ("keyword-or", 50, "why")]
    assert len(result.hits) == 10
    assert (result.vector_candidates, result.keyword_candidates) == (50, 3)


def test_hits_are_the_rrf_of_both_candidate_lists(searches: Searches, tmp_path: Path) -> None:
    result = _hybrid(tmp_path)
    assert result.hits == rrf([searches.vector[:50], searches.keyword], limit=10)
    # Keyword-only chunk 70 is promoted from outside the vector list into the fused top 10.
    assert [h.chunk_id for h in result.hits][:4] == [1, 5, 2, 70]
    assert {h.source for h in result.hits} == {"rrf"}


def test_each_part_is_timed_separately(searches: Searches, tmp_path: Path) -> None:
    # Clock reads: vector db 0.0 -> 1.0, keyword 1.0 -> 1.5, fusion 1.5 -> 1.75.
    result = _hybrid(tmp_path)
    assert (result.embed_s, result.vector_db_s, result.keyword_s, result.fuse_s) == (
        0.25,
        1.0,
        0.5,
        0.25,
    )


def test_short_vector_list_is_reported_not_hidden(searches: Searches, tmp_path: Path) -> None:
    searches.vector = searches.vector[:40]  # what default ef_search would return
    assert _hybrid(tmp_path).vector_candidates == 40


@pytest.mark.parametrize(("k", "candidates"), [(0, 50), (51, 50)])
def test_k_outside_1_to_candidates_is_refused_before_any_search(
    searches: Searches, tmp_path: Path, k: int, candidates: int
) -> None:
    with pytest.raises(ValueError, match="k must be between 1 and candidates"):
        _hybrid(tmp_path, k, candidates)
    assert searches.calls == []
