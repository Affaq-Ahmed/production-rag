"""Measure the AND trap (Step 7.2): how many questions keyword search answers with zero rows.

uv run python scripts/keyword_and_trap.py

Counts only. It prints no ranks or paths, so it says nothing about retrieval quality, which is
measured later against predictions written in advance (NOTES.md, Step 7.1).
"""

import statistics
import sys
from pathlib import Path

from psycopg import sql

from rag.db import connect
from rag.ingest.models import Strategy
from rag.retrieve.keyword import Mode, build_keyword_sql

# eval/ is scripts, not a package; pytest reaches it through pythonpath for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from validate_questions import QUESTIONS_PATH, parse

STRATEGIES: tuple[Strategy, ...] = ("fixed", "structural")
MODES: tuple[Mode, ...] = ("and", "or")


def main() -> None:
    questions, errors = parse(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if errors:
        sys.exit("eval/questions.jsonl does not parse; run eval/validate_questions.py")
    # websearch_to_tsquery reads " -word" as negation, which "or" turns into "| !word".
    negated = [q.id for q in questions if " -" in f" {q.question}"]
    print(f"questions with a '-word' negation: {negated or 'none'}")

    with connect(autocommit=True) as conn:
        for strategy in STRATEGIES:
            total = conn.execute(
                "select count(*) from chunks where strategy = %s", (strategy,)
            ).fetchone()
            assert total is not None
            for mode in MODES:
                # Same tsquery and filter as the search, with the limit lifted: every match.
                count_sql = sql.SQL("select count(*) from ({}) matches").format(
                    build_keyword_sql(strategy, mode)
                )
                matches = []
                for q in questions:
                    row = conn.execute(count_sql, {"q": q.question, "k": total[0]}).fetchone()
                    assert row is not None
                    matches.append(row[0])
                zero = [q.id for q, n in zip(questions, matches, strict=True) if n == 0]
                print(
                    f"{strategy:<10} {mode:<3}  zero rows: {len(zero):>2}/{len(questions)}"
                    f"  median matching chunks: {statistics.median(matches):>6.0f}"
                    f" of {total[0]}  ({', '.join(zero) or 'none'})"
                )


if __name__ == "__main__":
    main()
