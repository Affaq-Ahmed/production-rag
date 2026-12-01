"""Reciprocal rank fusion: combine result lists by rank, never by their raw scores.

Pure: data in, data out. Cosine distance and ts_rank_cd are on different scales and point in
opposite directions, so only positions are comparable across lists.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from rag.retrieve.models import Hit

RRF_K = 60  # the convention from the RRF paper; not tuned on this question set (NOTES.md, 6.9)


@dataclass
class _Fused:
    first: Hit  # path, heading and text come from the first list the chunk appears in
    score: Fraction
    best_rank: int


def rrf(lists: Sequence[list[Hit]], k: int = RRF_K, limit: int = 10) -> list[Hit]:
    """Fuse ranked lists: score = sum of 1 / (k + rank) over the lists a chunk appears in.

    - Chunks are identified by chunk_id, never by text.
    - Rank is the position in each list (1-based), as in eval/metrics.py, not Hit.rank.
    - A chunk missing from a list contributes nothing for that list.
    - Ties break by best single rank, then by chunk_id, so equal scores always come out in the
      same order.
    - Scores add up as exact fractions: float addition depends on order, so with several lists
      a tie could otherwise come and go with the order the lists are passed in.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")

    fused: dict[int, _Fused] = {}
    for hits in lists:
        seen: set[int] = set()
        for rank, hit in enumerate(hits, start=1):
            # A repeat would count its chunk twice in one list: a bug upstream, not a vote.
            if hit.chunk_id in seen:
                raise ValueError(f"chunk {hit.chunk_id} appears twice in one list")
            seen.add(hit.chunk_id)
            contribution = Fraction(1, k + rank)
            entry = fused.get(hit.chunk_id)
            if entry is None:
                fused[hit.chunk_id] = _Fused(hit, contribution, rank)
            else:
                entry.score += contribution
                entry.best_rank = min(entry.best_rank, rank)

    ordered = sorted(fused.values(), key=_order)[:limit]
    return [
        Hit(
            chunk_id=e.first.chunk_id,
            path=e.first.path,
            heading_path=e.first.heading_path,
            text=e.first.text,
            score=float(e.score),
            rank=rank,
            source="rrf",
        )
        for rank, e in enumerate(ordered, start=1)
    ]


def _order(entry: _Fused) -> tuple[Fraction, int, int]:
    # Highest score first; ties by best single rank, then chunk_id, so reruns never reorder.
    return (-entry.score, entry.best_rank, entry.first.chunk_id)
