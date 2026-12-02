"""Cross-encoder reranking: score every (query, chunk) pair in a candidate pool, keep the best k.

A cross-encoder reads the query and the chunk together, so it can judge relevance that neither
embedding similarity nor term overlap captures. It can only reorder the pool it is given: a
page that isn't among the candidates stays missed.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from rag.embed import embedding_input, query_input
from rag.retrieve.models import Hit

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

BATCH_SIZE = 32


class Scorer(Protocol):
    """Anything that scores (query, passage) pairs, higher is more relevant. CrossEncoder fits
    through CrossEncoderScorer; tests pass a fake."""

    def predict(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]: ...


def passage(hit: Hit) -> str:
    """The text the reranker reads for a hit: the same heading-prefixed text that was embedded."""
    return embedding_input(hit.heading_path, hit.text)


def rerank(scorer: Scorer, query: str, pool: Sequence[Hit], k: int = 10) -> list[Hit]:
    """Score every hit in `pool` against `query` and return the best k, best first.

    Contract (tests/test_rerank.py checks each point):
    - One scorer.predict call for the whole pool, with pairs (query_input(query), passage(hit))
      in pool order.
    - Ranking comes only from the scorer's score; higher is better.
    - Ties keep pool order: the hit that came earlier in the pool comes first. The pool's
      order is the upstream ranking, and it makes reruns identical.
    - Output Hits keep chunk_id, path, heading_path and text, take the scorer's score as a
      float, are ranked 1..n, and have source="rerank". Only hits from the pool appear.
    - Returns min(k, len(pool)) hits. An empty pool returns [] without calling the scorer.
    - Refused with ValueError, before scoring: an empty query, k < 1, or a chunk_id that
      appears twice in the pool.
    - Refused with ValueError after scoring: a scorer that returns a different number of
      scores than it was given pairs.
    """
    text = query_input(query)
    if not text:
        raise ValueError("query is empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    seen: set[int] = set()
    for hit in pool:
        if hit.chunk_id in seen:
            raise ValueError(f"chunk {hit.chunk_id} appears twice in the pool")
        seen.add(hit.chunk_id)

    if not pool:
        return []

    pairs = [(text, passage(hit)) for hit in pool]
    scores = scorer.predict(pairs)

    if len(scores) != len(pairs):
        raise ValueError(f"scorer returned {len(scores)} scores for {len(pairs)} pairs")

    ranked = sorted(zip(scores, pool, strict=True), key=lambda x: x[0], reverse=True)
    return [
        replace(hit, score=float(score), rank=rank, source="rerank")
        for rank, (score, hit) in enumerate(ranked[:k], start=1)
    ]


def truncated(
    count_tokens: Callable[[str, str], int], query: str, pool: Sequence[Hit], max_tokens: int
) -> int:
    """How many pool hits are too long for the model to read whole.

    count_tokens(query, passage) is the model tokenizer's length for the pair, special tokens
    included. Above max_tokens the model cuts the passage off at the end, so anything relevant
    there is never seen. This counts the problem; nothing is changed because of it.
    """
    text = query_input(query)
    return sum(count_tokens(text, passage(hit)) > max_tokens for hit in pool)


@dataclass(frozen=True)
class CrossEncoderScorer:
    """A loaded CrossEncoder behind the Scorer protocol, plus what truncated() needs."""

    model: "CrossEncoder"

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        raw = self.model.predict(list(pairs), batch_size=BATCH_SIZE, show_progress_bar=False)
        # predict is typed list[Tensor] | ndarray | Tensor. float() takes each element of all
        # three; ndarray.tolist() would return Any.
        return [float(score) for score in raw]

    @property
    def max_tokens(self) -> int:
        # The pair limit the model truncates at. No limit would make truncated() meaningless.
        limit = self.model.max_seq_length
        if limit is None:
            raise ValueError("the reranker reports no maximum sequence length")
        return limit

    def count_tokens(self, query: str, passage: str) -> int:
        encoded = self.model.tokenizer(query, passage, truncation=False)
        return len(encoded["input_ids"])


def load_reranker(
    model: str, revision: str, *, local_files_only: bool = False
) -> CrossEncoderScorer:
    """Load the cross-encoder once, on CPU, at a pinned revision.

    CPU is explicit: on a Mac sentence-transformers would pick MPS, and the latency baseline
    is measured on CPU. local_files_only=True never touches the network (integration tests).
    The import is here, not at the top, so the default suite doesn't load PyTorch.
    """
    from sentence_transformers import CrossEncoder

    return CrossEncoderScorer(
        CrossEncoder(model, revision=revision, device="cpu", local_files_only=local_files_only)
    )
