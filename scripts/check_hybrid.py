"""Hybrid search on the real index (Step 7.4): candidate counts and the time of each part.

uv run python scripts/check_hybrid.py

Checks that vector search really returns all `candidates` rows (the ef_search trap), and
records the latency baseline Step 8's reranker is compared against. Prints counts and times
only, no ranks: quality is checked against the Step 7.1 predictions separately. Query vectors
come from eval/cache, so a cached question set makes no API calls.
"""

import statistics
import sys
from pathlib import Path

from openai import OpenAI
from pgvector.psycopg import register_vector

from rag.config import get_settings
from rag.db import connect
from rag.ingest.models import Strategy
from rag.retrieve.hybrid import CANDIDATES, HybridSearch, search_hybrid
from rag.retrieve.vector import QueryEmbeddingCache, check_embedding_model

# eval/ is scripts, not a package; pytest reaches it through pythonpath for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from validate_questions import QUESTIONS_PATH, parse

STRATEGIES: tuple[Strategy, ...] = ("fixed", "structural")
PARTS = ("embed_s", "vector_db_s", "keyword_s", "fuse_s")


def ms(values: list[float]) -> str:
    return f"median {statistics.median(values) * 1000:6.1f} ms  max {max(values) * 1000:6.1f} ms"


def main() -> None:
    questions, errors = parse(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if errors:
        sys.exit("eval/questions.jsonl does not parse; run eval/validate_questions.py")
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
    cache = QueryEmbeddingCache()

    with connect(autocommit=True) as conn:
        register_vector(conn)
        for strategy in STRATEGIES:
            check_embedding_model(conn, strategy, settings.embedding_model)
            runs: list[HybridSearch] = [
                search_hybrid(
                    conn,
                    client,
                    q.question,
                    strategy,
                    cache=cache,
                    model=settings.embedding_model,
                    dims=settings.embedding_dims,
                )
                for q in questions
            ]
            short = [
                q.id
                for q, r in zip(questions, runs, strict=True)
                if r.vector_candidates < CANDIDATES
            ]
            keyword = [r.keyword_candidates for r in runs]
            print(f"{strategy}: {len(runs)} questions, candidates = {CANDIDATES}")
            print(
                f"  vector candidates  min {min(r.vector_candidates for r in runs)}"
                f"  short lists: {short or 'none'}"
            )
            print(
                f"  keyword candidates min {min(keyword)}  median {statistics.median(keyword):.0f}"
            )
            print(f"  fused hits         min {min(len(r.hits) for r in runs)}")
            for part in PARTS:
                print(f"  {part:<12} {ms([getattr(r, part) for r in runs])}")


if __name__ == "__main__":
    main()
