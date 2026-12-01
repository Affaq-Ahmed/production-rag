"""Keyword search: Postgres full-text search over chunks.tsv, ranked with ts_rank_cd.

ts_rank_cd is cover density ranking: it rewards chunks that match more of the query's terms and
match them closer together. It is BM25-like, not BM25: it has no inverse document frequency, so
a rare term counts no more than a common one, and with the default normalisation (0) it ignores
chunk length. Higher is better, the opposite of cosine distance, which is why fusion uses ranks.
"""

from typing import Any, Literal, get_args

import psycopg
from psycopg import sql

from rag.ingest.models import Strategy
from rag.retrieve.models import Hit

Mode = Literal["and", "or"]

# websearch_to_tsquery joins every term with AND, so a full-sentence question only matches a
# chunk containing all of its stems, which is usually none. "or" swaps the operators in the
# parsed query and leaves ranking to ts_rank_cd. Phrases ("a b" -> 'a' <-> 'b') survive the
# swap. A `-word` negation does not: it becomes `| !'word'`, which matches almost every chunk.
_TSQUERY: dict[Mode, str] = {
    "and": "websearch_to_tsquery('english', %(q)s)",
    "or": "cast(replace(websearch_to_tsquery('english', %(q)s)::text, ' & ', ' | ') as tsquery)",
}


def build_keyword_sql(strategy: Strategy, mode: Mode = "or") -> sql.Composed:
    """Top-k chunks of one strategy by ts_rank_cd. Parameters: %(q)s str, %(k)s int.

    - The tsquery is a FROM item, so it is built once per query, not once per row.
    - `c.tsv @@ q` is what chunks_tsv_idx (GIN) serves; the rank only orders the matches.
    - The strategy is a literal, as in vector search, so both searches filter the same way.
    - Ties in ts_rank_cd are common (short chunks with one match each), so c.id breaks them
      and the same query always returns the same list.
    """
    _check_strategy(strategy)
    return sql.SQL(
        "select c.id, d.path, c.heading_path, c.text,\n"
        "       ts_rank_cd(c.tsv, q) as score\n"
        "from chunks c\n"
        "join documents d on d.id = c.document_id,\n"
        "     {tsquery} as q\n"
        "where c.strategy = {strategy}\n"
        "  and c.tsv @@ q\n"
        "order by score desc, c.id\n"
        "limit %(k)s"
    ).format(tsquery=tsquery_sql(mode), strategy=sql.Literal(strategy))


def tsquery_sql(mode: Mode) -> sql.SQL:
    """The tsquery expression for `mode`, with %(q)s as the question. Used by the search, and
    by tests that look at the tsquery Postgres actually builds."""
    if mode not in get_args(Mode):
        raise ValueError(f"unknown mode {mode!r}")
    return sql.SQL(_TSQUERY[mode])


def search_keyword(
    conn: psycopg.Connection[Any],
    query: str,
    strategy: Strategy,
    k: int = 10,
    *,
    mode: Mode = "or",
) -> list[Hit]:
    """The k best full-text matches for `query`, ranked from 1. May return fewer than k.

    Zero rows is a normal result, not an error: in "and" mode most questions get none, and a
    query of only stop words gets none in either mode.
    """
    if not query.strip():
        raise ValueError("query is empty")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    statement = build_keyword_sql(strategy, mode)
    rows = conn.execute(statement, {"q": query, "k": k}).fetchall()
    return [
        Hit(
            chunk_id=chunk_id,
            path=path,
            heading_path=heading_path,
            text=text,
            score=score,
            rank=rank,
            source="keyword",
        )
        for rank, (chunk_id, path, heading_path, text, score) in enumerate(rows, start=1)
    ]


def _check_strategy(strategy: Strategy) -> None:
    # A typo would match no rows and look like "no keyword hits", the failure this step measures.
    if strategy not in get_args(Strategy):
        raise ValueError(f"unknown strategy {strategy!r}")
