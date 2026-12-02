"""Reranking with fake scorers; one integration test with the real model, offline only."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from rag.config import RERANK_MODEL, RERANK_MODEL_REVISION
from rag.retrieve.models import Hit, Source
from rag.retrieve.rerank import passage, rerank, truncated

QUERY = "What happens when a container uses too much memory?"


def hit(chunk_id: int, rank: int, source: Source = "rrf") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        path=f"p/{chunk_id}.md",
        heading_path=f"Page {chunk_id} / Section",
        text=f"text of chunk {chunk_id}",
        score=0.03,
        rank=rank,
        source=source,
    )


def pool(*ids: int) -> list[Hit]:
    return [hit(chunk_id, rank) for rank, chunk_id in enumerate(ids, start=1)]


@dataclass
class FakeScorer:
    """Returns `scores` in pair order (or one score per pair from `by_id`) and records calls."""

    scores: list[float] | None = None
    by_id: dict[int, float] | None = None
    calls: list[list[tuple[str, str]]] = field(default_factory=list)

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.calls.append(list(pairs))
        if self.scores is not None:
            return self.scores
        assert self.by_id is not None
        # Passages end with "text of chunk <id>", which is how the fake finds its score.
        return [self.by_id[int(p.rsplit(" ", 1)[1])] for _, p in pairs]


def reversing() -> FakeScorer:
    """Scores the pool's last hit highest, so a correct rerank reverses the pool."""
    return FakeScorer(by_id={i: float(i) for i in range(100)})


def ids(hits: list[Hit]) -> list[int]:
    return [h.chunk_id for h in hits]


def test_a_reversing_scorer_reverses_the_pool() -> None:
    assert ids(rerank(reversing(), QUERY, pool(1, 2, 3, 4, 5), k=5)) == [5, 4, 3, 2, 1]


def test_score_not_pool_position_decides() -> None:
    scorer = FakeScorer(by_id={10: 0.1, 20: 3.5, 30: -2.0, 40: 3.4})
    assert ids(rerank(scorer, QUERY, pool(10, 20, 30, 40), k=4)) == [20, 40, 10, 30]


def test_one_batched_call_with_query_and_heading_prefixed_text_in_pool_order() -> None:
    scorer = reversing()
    rerank(scorer, "  " + QUERY + "\n", pool(3, 1, 2), k=2)
    assert scorer.calls == [
        [(QUERY, "Page 3 / Section\n\ntext of chunk 3"),
         (QUERY, "Page 1 / Section\n\ntext of chunk 1"),
         (QUERY, "Page 2 / Section\n\ntext of chunk 2")]
    ]  # fmt: skip


def test_output_hits_come_from_the_pool_with_rerank_scores_and_ranks() -> None:
    candidates = pool(7, 8, 9)
    out = rerank(FakeScorer(by_id={7: 0.5, 8: 2.0, 9: -1.0}), QUERY, candidates, k=3)
    by_id = {h.chunk_id: h for h in candidates}
    assert out == [
        Hit(8, by_id[8].path, by_id[8].heading_path, by_id[8].text, 2.0, 1, "rerank"),
        Hit(7, by_id[7].path, by_id[7].heading_path, by_id[7].text, 0.5, 2, "rerank"),
        Hit(9, by_id[9].path, by_id[9].heading_path, by_id[9].text, -1.0, 3, "rerank"),
    ]
    assert all(isinstance(h.score, float) for h in out)


def test_output_never_contains_a_hit_that_was_not_in_the_pool() -> None:
    candidates = pool(*range(40, 90))
    out = rerank(reversing(), QUERY, candidates, k=10)
    assert set(ids(out)) <= set(ids(candidates))
    assert len(set(ids(out))) == len(out)


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (3, 3), (5, 5), (50, 5)])
def test_top_k_is_respected(k: int, expected: int) -> None:
    out = rerank(reversing(), QUERY, pool(1, 2, 3, 4, 5), k=k)
    assert len(out) == expected
    assert [h.rank for h in out] == list(range(1, expected + 1))


def test_ties_keep_pool_order_on_every_run() -> None:
    # 2 and 4 tie on top, 1 and 3 tie below: pool order decides within each tie.
    scorer = FakeScorer(by_id={4: 1.0, 2: 1.0, 3: 0.0, 1: 0.0})
    runs = {tuple(ids(rerank(scorer, QUERY, pool(4, 3, 2, 1), k=4))) for _ in range(5)}
    assert runs == {(4, 2, 3, 1)}


def test_an_empty_pool_returns_nothing_without_scoring() -> None:
    scorer = reversing()
    assert rerank(scorer, QUERY, [], k=10) == []
    assert scorer.calls == []


@pytest.mark.parametrize(
    ("query", "candidates", "k", "message"),
    [
        (" \n", pool(1, 2), 10, "query is empty"),
        (QUERY, pool(1, 2), 0, "k must be at least 1"),
        (QUERY, [hit(1, 1), hit(1, 2)], 10, "chunk 1 appears twice"),
    ],
)
def test_bad_input_is_refused_before_scoring(
    query: str, candidates: list[Hit], k: int, message: str
) -> None:
    scorer = reversing()
    with pytest.raises(ValueError, match=message):
        rerank(scorer, query, candidates, k=k)
    assert scorer.calls == []


def test_a_scorer_returning_the_wrong_number_of_scores_is_refused() -> None:
    with pytest.raises(ValueError, match="2 scores for 3"):
        rerank(FakeScorer(scores=[1.0, 2.0]), QUERY, pool(1, 2, 3), k=3)


def test_passage_is_the_embedded_text() -> None:
    assert passage(hit(4, 1)) == "Page 4 / Section\n\ntext of chunk 4"


def test_truncated_counts_pairs_over_the_limit_on_the_full_pair() -> None:
    lengths = {1: 100, 2: 512, 3: 513, 4: 2000}
    seen: list[tuple[str, str]] = []

    def count_tokens(query: str, text: str) -> int:
        seen.append((query, text))
        return lengths[int(text.rsplit(" ", 1)[1])]

    assert truncated(count_tokens, " " + QUERY, pool(1, 2, 3, 4), max_tokens=512) == 2
    assert seen[0] == (QUERY, passage(hit(1, 1)))


# Integration: the real model, never downloaded here. Skips unless the pinned revision is
# already in the local Hugging Face cache.
@pytest.fixture(scope="module")
def real_model() -> object:
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(RERANK_MODEL, "config.json", revision=RERANK_MODEL_REVISION)
    if not isinstance(cached, str):
        pytest.skip("reranker model not in the local Hugging Face cache")
    from rag.retrieve.rerank import load_reranker

    return load_reranker(RERANK_MODEL, RERANK_MODEL_REVISION, local_files_only=True)


def test_real_model_scores_the_relevant_passage_higher(real_model: object) -> None:
    from rag.retrieve.rerank import CrossEncoderScorer

    assert isinstance(real_model, CrossEncoderScorer)
    relevant = "A container that exceeds its memory limit is terminated by the OOM killer."
    unrelated = "An Ingress routes external HTTP traffic to Services by host and path."
    scores = real_model.predict([(QUERY, relevant), (QUERY, unrelated)])
    assert scores[0] > scores[1]
    assert real_model.max_tokens == 512
    assert real_model.count_tokens(QUERY, relevant) < 64
