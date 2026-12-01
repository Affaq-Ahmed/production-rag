"""Reciprocal rank fusion, checked against hand-computed scores written as fractions."""

from fractions import Fraction
from itertools import permutations

import pytest

from rag.retrieve.fuse import RRF_K, rrf
from rag.retrieve.models import Hit, Source

# Chunk ids: A < B < C < D, so "then by chunk_id" is visible in the expected order.
A, B, C, D = 1, 2, 3, 4


def hit(chunk_id: int, rank: int, source: Source = "vector", text: str = "") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        path=f"{chunk_id}.md",
        heading_path="H",
        text=text or f"chunk {chunk_id}",
        score=0.5,
        rank=rank,
        source=source,
    )


def ranked(*ids: int, source: Source = "vector") -> list[Hit]:
    return [hit(chunk_id, rank, source) for rank, chunk_id in enumerate(ids, start=1)]


def placed(at: dict[int, int], filler: int, source: Source = "vector") -> list[Hit]:
    """A list with chunk at[position] at each given 1-based position, filler ids elsewhere."""
    ids = [at.get(position, filler + position) for position in range(1, max(at) + 1)]
    hits = ranked(*ids, source=source)
    assert all(hits[position - 1].chunk_id == chunk for position, chunk in at.items())
    return hits


def scores(fused: list[Hit]) -> list[tuple[int, float]]:
    return [(h.chunk_id, h.score) for h in fused]


def test_guide_row_1_ties_break_on_best_rank_then_id() -> None:
    fused = rrf([ranked(A, B, C), ranked(B, A, D, source="keyword")])
    assert scores(fused) == [
        (A, float(Fraction(1, 61) + Fraction(1, 62))),  # vector 1, keyword 2
        (B, float(Fraction(1, 62) + Fraction(1, 61))),  # vector 2, keyword 1: same, best rank 1
        (C, float(Fraction(1, 63))),  # vector 3 only
        (D, float(Fraction(1, 63))),  # keyword 3 only: ties with C, loses on id
    ]


def test_guide_row_2_one_list_behaves_like_that_list() -> None:
    fused = rrf([ranked(A, B), []])
    assert scores(fused) == [(A, float(Fraction(1, 61))), (B, float(Fraction(1, 62)))]


def test_guide_row_3_agreement_adds_up() -> None:
    fused = rrf([ranked(A), ranked(A, source="keyword")])
    assert scores(fused) == [(A, float(Fraction(2, 61)))]


def test_best_rank_breaks_a_tie_before_chunk_id() -> None:
    # Ranks (3, 24) and (12, 12) tie exactly at k = 60: 1/63 + 1/84 = 1/72 + 1/72 = 1/36.
    # The chunk with best rank 3 gets the larger id, so only the best-rank rule puts it first.
    x, y = 900, 800
    vector = placed({3: x, 12: y}, filler=100)
    keyword = placed({12: y, 24: x}, filler=200, source="keyword")

    fused = rrf([vector, keyword], limit=50)
    tied = [h for h in fused if h.chunk_id in (x, y)]
    assert scores(tied) == [(x, float(Fraction(1, 36))), (y, float(Fraction(1, 36)))]


def test_output_is_ranked_from_one_with_source_rrf_and_cut_to_limit() -> None:
    fused = rrf([ranked(*range(1, 21))], limit=5)
    assert [h.rank for h in fused] == [1, 2, 3, 4, 5]
    assert {h.source for h in fused} == {"rrf"}
    assert [h.chunk_id for h in fused] == [1, 2, 3, 4, 5]


def test_rank_is_the_list_position_not_the_stored_rank() -> None:
    # Stored ranks deliberately disagree with the positions; position is what counts.
    vector = [hit(A, rank=7), hit(B, rank=1)]
    assert scores(rrf([vector])) == [(A, float(Fraction(1, 61))), (B, float(Fraction(1, 62)))]


def test_chunks_are_identified_by_id_not_text() -> None:
    same_text = [hit(A, 1, text="same"), hit(B, 2, text="same")]
    other = [hit(A, 1, "keyword", text="different text, same chunk")]
    fused = rrf([same_text, other])
    assert scores(fused) == [(A, float(Fraction(2, 61))), (B, float(Fraction(1, 62)))]
    assert fused[0].text == "same"  # fields come from the first list the chunk appears in


def test_ties_come_out_the_same_on_every_run_and_list_order() -> None:
    # Every chunk here ties with another: A/B at 1/61 + 1/62, C/D at 1/63, E/F at 1/64.
    lists = [ranked(A, B, C, 6), ranked(B, A, D, 5, source="keyword")]
    expected = [A, B, C, D, 5, 6]
    for order in permutations(lists):
        for _ in range(3):
            assert [h.chunk_id for h in rrf(list(order))] == expected


def test_list_order_does_not_change_the_result() -> None:
    lists = [ranked(A, B, C), ranked(C, D, A, source="keyword"), ranked(B, D, source="keyword")]
    assert rrf(lists) == rrf(lists[::-1])


def test_k_is_the_denominator_offset() -> None:
    assert RRF_K == 60
    assert scores(rrf([ranked(A)], k=1)) == [(A, float(Fraction(1, 2)))]


def test_no_lists_or_only_empty_lists_fuse_to_nothing() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_inputs_are_not_changed() -> None:
    vector, keyword = ranked(A, B), ranked(B, A, source="keyword")
    before = (list(vector), list(keyword))
    rrf([vector, keyword])
    assert (vector, keyword) == before


def test_a_chunk_twice_in_one_list_is_refused() -> None:
    with pytest.raises(ValueError, match="chunk 1 appears twice"):
        rrf([[hit(A, 1), hit(A, 2)]])


@pytest.mark.parametrize(("k", "limit", "message"), [(0, 10, "k must"), (60, 0, "limit must")])
def test_bad_k_or_limit_is_refused(k: int, limit: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rrf([ranked(A)], k=k, limit=limit)
