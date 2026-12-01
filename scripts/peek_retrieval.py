"""Vector, keyword and hybrid search side by side: every question, both strategies (Step 7.5).

uv run python scripts/peek_retrieval.py [--show-changes]

Not the evaluation (that is eval/run.py, Step 9), and not for tuning: nothing seen here may
change the chunker, k, the RRF constant or the questions. Query vectors come from eval/cache,
so a question set that is already cached makes no API calls.

Metrics use the top K. Each mode is also fetched to DEPTH, so a page just outside the top K
shows its rank ("12→miss") instead of only "—".
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI
from pgvector.psycopg import register_vector

from rag.config import get_settings
from rag.db import connect
from rag.ingest.models import Strategy
from rag.retrieve.hybrid import search_hybrid
from rag.retrieve.keyword import search_keyword
from rag.retrieve.models import Hit
from rag.retrieve.vector import QueryEmbeddingCache, check_embedding_model, search_vector

# eval/ is scripts, not a package; pytest reaches it through pythonpath for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from metrics import first_relevant_rank, hit_at_k, recall_at_k, reciprocal_rank
from validate_questions import QUESTIONS_PATH, Question, parse

K = 10
DEPTH = 50  # hybrid's candidate count, so the depth lists are what fusion saw
STRATEGIES: tuple[Strategy, ...] = ("fixed", "structural")
MODES = ("vector", "keyword", "hybrid")
TYPES = ("identifier", "paraphrase", "multi")


@dataclass(frozen=True)
class Run:
    top: list[Hit]  # what the metrics see: the mode's top K
    deep: list[Hit]  # the same mode to DEPTH, for ranks past K


Results = dict[tuple[str, Strategy, str], Run]


def run(questions: Sequence[Question]) -> tuple[Results, int]:
    """All modes for all questions. Also returns how many vector top-K lists changed at DEPTH."""
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
    cache = QueryEmbeddingCache()
    model, dims = settings.embedding_model, settings.embedding_dims
    results: Results = {}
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
    return results, vector_changed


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
    lines = [f"{'':<18}{'hit@1':>7}{'hit@5':>8}{'hit@10':>8}{'MRR':>7}{'recall@10 (multi)':>20}"]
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
                f"{mode:<8} {strategy:<10}"
                + "".join(f"{f'{h}/{n}':>8}" for h in hits)
                + f"{mrr:>7.2f}{recall:>20.2f}"
            )
    return lines


def type_lines(questions: Sequence[Question], results: Results) -> list[str]:
    lines = [f"{'hit@5 / MRR':<18}" + "".join(f"{t:>18}" for t in TYPES)]
    for strategy in STRATEGIES:
        for mode in MODES:
            cells = []
            for kind in TYPES:
                subset = [q for q in questions if q.type == kind]
                runs = [(results[q.id, strategy, mode].top, set(q.relevant_paths)) for q in subset]
                hit5 = sum(hit_at_k(top, rel, 5) for top, rel in runs)
                mrr = sum(reciprocal_rank(top, rel) for top, rel in runs) / len(runs)
                cells.append(f"{hit5}/{len(subset)}  {mrr:.2f}")
            lines.append(f"{mode:<8} {strategy:<10}" + "".join(f"{c:>18}" for c in cells))
    return lines


def changed(q: Question, strategy: Strategy, results: Results) -> bool:
    """Hybrid's first relevant rank in the top K, or its multi recall, differs from vector's."""
    relevant = set(q.relevant_paths)
    vector, hybrid = results[q.id, strategy, "vector"], results[q.id, strategy, "hybrid"]
    if first_relevant_rank(vector.top, relevant) != first_relevant_rank(hybrid.top, relevant):
        return True
    return recall_at_k(vector.top, relevant, K) != recall_at_k(hybrid.top, relevant, K)


def change_lines(q: Question, strategy: Strategy, results: Results) -> list[str]:
    """The hybrid top K, each hit with its vector and keyword rank at DEPTH (— = not there)."""
    relevant = set(q.relevant_paths)

    def depth_rank(mode: str, chunk_id: int) -> str:
        ids = [h.chunk_id for h in results[q.id, strategy, mode].deep]
        return str(ids.index(chunk_id) + 1) if chunk_id in ids else "—"

    vector, hybrid = results[q.id, strategy, "vector"], results[q.id, strategy, "hybrid"]
    lines = [
        f"\n== {q.id} {q.type} ({strategy}): vector {rank_cell(vector, relevant)}"
        f" → hybrid {rank_cell(hybrid, relevant)}: {q.question}",
        f"   wanted: {', '.join(q.relevant_paths)}",
        "   rank  v    kw   path | heading",
    ]
    for hit in hybrid.top:
        mark = "*" if hit.path in relevant else " "
        lines.append(
            f"  {mark}{hit.rank:>2}  {depth_rank('vector', hit.chunk_id):>4} "
            f"{depth_rank('keyword', hit.chunk_id):>4}   {hit.path} | {hit.heading_path}"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-changes",
        action="store_true",
        help="print the hybrid top 10 for every question whose rank or recall changed",
    )
    args = parser.parse_args()
    questions, errors = parse(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if errors:
        sys.exit("eval/questions.jsonl does not parse; run eval/validate_questions.py")

    results, vector_changed = run(questions)
    for q in questions:
        print("\n".join(question_lines(q, results)))
    print(f"\nvector top {K} differs between k = {K} and k = {DEPTH}: {vector_changed} searches\n")
    print("\n".join(summary_lines(questions, results)))
    print()
    print("\n".join(type_lines(questions, results)))
    if args.show_changes:
        for strategy in STRATEGIES:
            for q in questions:
                if changed(q, strategy, results):
                    print("\n".join(change_lines(q, strategy, results)))


if __name__ == "__main__":
    main()
