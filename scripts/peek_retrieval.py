"""Vector, keyword, hybrid and reranked search side by side, both strategies (Steps 7.5, 8.5).

caffeinate -i uv run python scripts/peek_retrieval.py [--show-changes]

caffeinate -i keeps macOS from idle-sleeping: about 2.5 minutes of CPU on a Mac, but on
battery an idle machine sleeps between short wakes, and a run once took 53 minutes of wall
time (NOTES.md, Step 8.5). Timings use perf_counter, which stops during sleep.

Not the evaluation (that is eval/run.py, Step 9), and not for tuning: nothing seen here may
change the chunker, k, the RRF constant, the pool size or the questions. Query vectors come
from eval/cache, so a question set that is already cached makes no API calls. The reranker is
loaded from the local Hugging Face cache at the pinned revision.

Metrics use the top K. Each mode is also fetched to DEPTH, so a page just outside the top K
shows its rank ("12→miss") instead of only "—". The reranked modes rerank a DEPTH pool: the
vector top DEPTH, or the fused top DEPTH.
"""

import argparse
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI
from pgvector.psycopg import register_vector

from rag.config import get_settings
from rag.db import connect
from rag.ingest.models import Strategy
from rag.retrieve.hybrid import search_hybrid
from rag.retrieve.keyword import search_keyword
from rag.retrieve.models import Hit
from rag.retrieve.rerank import CrossEncoderScorer, load_reranker, rerank, truncated
from rag.retrieve.vector import QueryEmbeddingCache, check_embedding_model, search_vector

# eval/ is scripts, not a package; pytest reaches it through pythonpath for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from metrics import first_relevant_rank, hit_at_k, recall_at_k, reciprocal_rank
from validate_questions import QUESTIONS_PATH, Question, parse

K = 10
DEPTH = 50  # hybrid's candidate count and the rerank pool size
STRATEGIES: tuple[Strategy, ...] = ("fixed", "structural")
MODES = ("vector", "keyword", "hybrid", "vector+rerank", "hybrid+rerank")
POOL_OF = {"vector+rerank": "vector", "hybrid+rerank": "hybrid"}  # reranked mode -> its pool
TYPES = ("identifier", "paraphrase", "multi")


@dataclass(frozen=True)
class Run:
    top: list[Hit]  # what the metrics see: the mode's top K
    deep: list[Hit]  # the same mode to DEPTH, for ranks past K


Results = dict[tuple[str, Strategy, str], Run]


@dataclass
class RerankStats:
    """Per (strategy, reranked mode): seconds per query, and pairs over the token limit."""

    seconds: list[float] = field(default_factory=list)
    truncated: int = 0
    pairs: int = 0


Stats = dict[tuple[Strategy, str], RerankStats]


def run(questions: Sequence[Question]) -> tuple[Results, Stats, int]:
    """All modes for all questions, the rerank stats, and how many vector top-K lists changed
    between k = K and k = DEPTH."""
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
    cache = QueryEmbeddingCache()
    model, dims = settings.embedding_model, settings.embedding_dims
    scorer = load_reranker(
        settings.rerank_model, settings.rerank_model_revision, local_files_only=True
    )
    # The first predict call pays one-off setup; keep it out of the timings.
    scorer.predict([("warm up", "the reranker")])
    results: Results = {}
    stats: Stats = {(s, m): RerankStats() for s in STRATEGIES for m in POOL_OF}
    vector_changed = 0
    with connect(autocommit=True) as conn:
        register_vector(conn)

        def vector(query: str, strategy: Strategy, k: int) -> list[Hit]:
            return search_vector(
                conn, client, query, strategy, k, cache=cache, model=model, dims=dims
            ).hits

        def hybrid(query: str, strategy: Strategy) -> list[Hit]:
            return search_hybrid(
                conn, client, query, strategy, DEPTH, DEPTH, cache=cache, model=model, dims=dims
            ).hits

        for strategy in STRATEGIES:
            check_embedding_model(conn, strategy, model)
            for q in questions:
                # The vector baseline is the k = K search from Step 6. At k = DEPTH, ef_search
                # is larger, which could reorder the top K; count it rather than assume.
                top, deep = vector(q.question, strategy, K), vector(q.question, strategy, DEPTH)
                vector_changed += [h.chunk_id for h in top] != [h.chunk_id for h in deep[:K]]
                results[q.id, strategy, "vector"] = Run(top, deep)
                # Keyword and RRF order are deterministic, so their top K is a prefix of DEPTH.
                keyword = search_keyword(conn, q.question, strategy, DEPTH)
                results[q.id, strategy, "keyword"] = Run(keyword[:K], keyword)
                fused = hybrid(q.question, strategy)
                results[q.id, strategy, "hybrid"] = Run(fused[:K], fused)
                for mode, source in POOL_OF.items():
                    pool = results[q.id, strategy, source].deep
                    reranked = _timed_rerank(scorer, q.question, pool, stats[strategy, mode])
                    results[q.id, strategy, mode] = Run(reranked[:K], reranked)
    return results, stats, vector_changed


def _timed_rerank(
    scorer: CrossEncoderScorer, query: str, pool: list[Hit], stats: RerankStats
) -> list[Hit]:
    """Rerank the whole pool (so ranks past K are visible), timing only the rerank call."""
    started = time.perf_counter()
    reranked = rerank(scorer, query, pool, k=len(pool))
    stats.seconds.append(time.perf_counter() - started)
    stats.truncated += truncated(scorer.count_tokens, query, pool, scorer.max_tokens)
    stats.pairs += len(pool)
    return reranked


def rank_cell(found: Run, relevant: set[str]) -> str:
    rank = first_relevant_rank(found.top, relevant)
    if rank is not None:
        return str(rank)
    deep = first_relevant_rank(found.deep, relevant)
    return "—" if deep is None else f"{deep}→miss"


def question_lines(q: Question, results: Results) -> list[str]:
    relevant = set(q.relevant_paths)
    lines = []
    for strategy in STRATEGIES:
        runs = [results[q.id, strategy, mode] for mode in MODES]
        cells = "  ".join(
            f"{mode} {rank_cell(r, relevant):<7}" for mode, r in zip(MODES, runs, strict=True)
        )
        line = f"{q.id} {q.type:<10}  {strategy:<10}  {cells}"
        if q.type == "multi":
            line += "  recall@10 " + "/".join(
                f"{recall_at_k(r.top, relevant, K):.2f}" for r in runs
            )
        lines.append(line)
    return lines


def summary_lines(questions: Sequence[Question], results: Results) -> list[str]:
    multi = [q for q in questions if q.type == "multi"]
    lines = [f"{'':<25}{'hit@1':>7}{'hit@5':>8}{'hit@10':>8}{'MRR':>7}{'recall@10 (multi)':>20}"]
    for strategy in STRATEGIES:
        for mode in MODES:
            runs = [(results[q.id, strategy, mode].top, set(q.relevant_paths)) for q in questions]
            hits = [sum(hit_at_k(top, rel, k) for top, rel in runs) for k in (1, 5, K)]
            mrr = sum(reciprocal_rank(top, rel) for top, rel in runs) / len(runs)
            recall = sum(
                recall_at_k(results[q.id, strategy, mode].top, set(q.relevant_paths), K)
                for q in multi
            ) / len(multi)
            n = len(questions)
            lines.append(
                f"{mode:<14} {strategy:<10}"
                + "".join(f"{f'{h}/{n}':>8}" for h in hits)
                + f"{mrr:>7.2f}{recall:>20.2f}"
            )
    return lines


def type_lines(questions: Sequence[Question], results: Results) -> list[str]:
    lines = [f"{'hit@5 / MRR':<25}" + "".join(f"{t:>18}" for t in TYPES)]
    for strategy in STRATEGIES:
        for mode in MODES:
            cells = []
            for kind in TYPES:
                subset = [q for q in questions if q.type == kind]
                runs = [(results[q.id, strategy, mode].top, set(q.relevant_paths)) for q in subset]
                hit5 = sum(hit_at_k(top, rel, 5) for top, rel in runs)
                mrr = sum(reciprocal_rank(top, rel) for top, rel in runs) / len(runs)
                cells.append(f"{hit5}/{len(subset)}  {mrr:.2f}")
            lines.append(f"{mode:<14} {strategy:<10}" + "".join(f"{c:>18}" for c in cells))
    return lines


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: with 20 values, p95 is the 19th smallest."""
    ordered = sorted(values)
    rank = max(1, math.ceil(len(ordered) * p / 100))
    return ordered[rank - 1]


def rerank_lines(stats: Stats) -> list[str]:
    lines = [f"{'rerank, pool of ' + str(DEPTH):<25}{'p50':>9}{'p95':>9}{'max':>9}  truncated"]
    for (strategy, mode), s in stats.items():
        ms = [x * 1000 for x in s.seconds]
        lines.append(
            f"{mode:<14} {strategy:<10}"
            f"{percentile(ms, 50):>7.0f}ms{percentile(ms, 95):>7.0f}ms{max(ms):>7.0f}ms"
            f"  {s.truncated}/{s.pairs} pairs ({s.truncated / s.pairs:.0%})"
        )
    return lines


def changed(q: Question, strategy: Strategy, mode: str, results: Results) -> bool:
    """A reranked mode's first relevant rank in the top K, or multi recall, differs from its
    pool's own ranking."""
    relevant = set(q.relevant_paths)
    after, before = results[q.id, strategy, mode], results[q.id, strategy, POOL_OF[mode]]
    if first_relevant_rank(after.top, relevant) != first_relevant_rank(before.top, relevant):
        return True
    return recall_at_k(after.top, relevant, K) != recall_at_k(before.top, relevant, K)


def change_lines(q: Question, strategy: Strategy, mode: str, results: Results) -> list[str]:
    """The reranked top K, each hit with its rank in the pool it came from."""
    relevant = set(q.relevant_paths)
    after, before = results[q.id, strategy, mode], results[q.id, strategy, POOL_OF[mode]]
    pool_ids = [h.chunk_id for h in before.deep]
    lines = [
        f"\n== {q.id} {q.type} ({strategy}): {POOL_OF[mode]} {rank_cell(before, relevant)}"
        f" → {mode} {rank_cell(after, relevant)}: {q.question}",
        f"   wanted: {', '.join(q.relevant_paths)}",
        "   rank  pool   score  path | heading",
    ]
    for hit in after.top:
        mark = "*" if hit.path in relevant else " "
        lines.append(
            f"  {mark}{hit.rank:>2}  {pool_ids.index(hit.chunk_id) + 1:>4}  {hit.score:>6.2f}"
            f"  {hit.path} | {hit.heading_path}"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-changes",
        action="store_true",
        help="print the reranked top 10 wherever reranking changed a rank or recall",
    )
    args = parser.parse_args()
    questions, errors = parse(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if errors:
        sys.exit("eval/questions.jsonl does not parse; run eval/validate_questions.py")

    results, stats, vector_changed = run(questions)
    for q in questions:
        print("\n".join(question_lines(q, results)))
    print(f"\nvector top {K} differs between k = {K} and k = {DEPTH}: {vector_changed} searches\n")
    print("\n".join(summary_lines(questions, results)))
    print()
    print("\n".join(type_lines(questions, results)))
    print()
    print("\n".join(rerank_lines(stats)))
    if args.show_changes:
        for mode in POOL_OF:
            for strategy in STRATEGIES:
                for q in questions:
                    if changed(q, strategy, mode, results):
                        print("\n".join(change_lines(q, strategy, mode, results)))


if __name__ == "__main__":
    main()
