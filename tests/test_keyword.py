"""Keyword search: SQL shape and hits with a fake connection; AND vs OR on a real database."""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

from rag.ingest.models import Strategy
from rag.retrieve.keyword import Mode, build_keyword_sql, search_keyword, tsquery_sql
from rag.retrieve.models import Hit

EXPECTED_SQL = """
select c.id, d.path, c.heading_path, c.text,
       ts_rank_cd(c.tsv, q) as score
from chunks c
join documents d on d.id = c.document_id,
     {tsquery} as q
where c.strategy = '{strategy}'
  and c.tsv @@ q
order by score desc, c.id
limit %(k)s
"""
AND_TSQUERY = "websearch_to_tsquery('english', %(q)s)"
OR_TSQUERY = "cast(replace(websearch_to_tsquery('english', %(q)s)::text, ' & ', ' | ') as tsquery)"


@pytest.mark.parametrize("strategy", ["fixed", "structural"])
@pytest.mark.parametrize(("mode", "tsquery"), [("and", AND_TSQUERY), ("or", OR_TSQUERY)])
def test_keyword_sql_matches_the_index_rules(strategy: Strategy, mode: Mode, tsquery: str) -> None:
    rendered = build_keyword_sql(strategy, mode).as_string(None)
    assert rendered == EXPECTED_SQL.strip().format(strategy=strategy, tsquery=tsquery)


def test_or_is_the_default_mode() -> None:
    assert build_keyword_sql("fixed") == build_keyword_sql("fixed", "or")


def test_keyword_sql_strategy_is_a_literal_and_only_q_and_k_are_parameters() -> None:
    rendered = build_keyword_sql("structural").as_string(None)
    assert "where c.strategy = 'structural'\n" in rendered
    assert "  and c.tsv @@ q\n" in rendered  # the match the GIN index serves
    assert re.findall(r"%\(?\w*\)?s", rendered) == ["%(q)s", "%(k)s"]
    assert "order by score desc" in rendered


@pytest.mark.parametrize(
    ("strategy", "mode", "message"),
    [("structual", "or", "unknown strategy 'structual'"), ("fixed", "any", "unknown mode 'any'")],
)
def test_keyword_sql_refuses_unknown_strategy_or_mode(
    strategy: str, mode: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_keyword_sql(cast(Strategy, strategy), cast(Mode, mode))


@dataclass
class _Rows:
    rows: list[tuple[Any, ...]]

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.rows


@dataclass
class KeywordConnection:
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def execute(self, query: sql.Composable, params: dict[str, Any]) -> _Rows:
        self.calls.append((query.as_string(None), params))
        return _Rows(self.rows)


def test_hits_are_ranked_from_one_with_text_rank_as_score() -> None:
    conn = KeywordConnection([(7, "a.md", "A", "x", 0.5), (3, "b.md", "B", "y", 0.1)])
    hits = search_keyword(cast(psycopg.Connection[Any], conn), "pods", "fixed", 5)

    assert hits == [
        Hit(
            chunk_id=7, path="a.md", heading_path="A", text="x", score=0.5, rank=1, source="keyword"
        ),
        Hit(
            chunk_id=3, path="b.md", heading_path="B", text="y", score=0.1, rank=2, source="keyword"
        ),
    ]
    assert conn.calls == [(build_keyword_sql("fixed", "or").as_string(None), {"q": "pods", "k": 5})]


def test_and_mode_sends_the_and_query() -> None:
    conn = KeywordConnection()
    search_keyword(cast(psycopg.Connection[Any], conn), "pods", "fixed", mode="and")
    assert conn.calls[0][0] == build_keyword_sql("fixed", "and").as_string(None)
    assert conn.calls[0][1]["k"] == 10


def test_no_matches_is_an_empty_list_not_an_error() -> None:
    conn = KeywordConnection()
    assert search_keyword(cast(psycopg.Connection[Any], conn), "pods", "fixed") == []


@pytest.mark.parametrize(
    ("query", "k", "message"), [(" \n ", 10, "empty"), ("pods", 0, "at least 1")]
)
def test_bad_search_is_refused_before_any_sql(query: str, k: int, message: str) -> None:
    conn = KeywordConnection()
    with pytest.raises(ValueError, match=message):
        search_keyword(cast(psycopg.Connection[Any], conn), query, "fixed", k)
    assert conn.calls == []


# Integration tests: made-up words, so whatever else is in the test database can't match.
@pytest.fixture
def conn(integration_database_url: str) -> Iterator[psycopg.Connection[Any]]:
    with psycopg.connect(integration_database_url) as connection:
        try:
            yield connection
        finally:
            connection.rollback()


def _seed(conn: psycopg.Connection[Any], chunks: list[tuple[Strategy, str]]) -> str:
    """One document with these chunks, inside the fixture's rolled-back transaction."""
    path = f"test/{uuid4()}.md"
    row = conn.execute(
        "insert into documents (path, source_url, title, content_hash, corpus_commit) "
        "values (%s, 'u', 'T', 'h', 'c') returning id",
        (path,),
    ).fetchone()
    assert row is not None
    with conn.cursor() as cur:
        cur.executemany(
            "insert into chunks (document_id, strategy, ord, heading_path, text, token_count,"
            " source_hash) values (%s, %s, %s, '', %s, 1, 'h')",
            [(row[0], strategy, ord_, text) for ord_, (strategy, text) in enumerate(chunks)],
        )
    return path


def test_and_needs_every_term_in_one_chunk_or_does_not(conn: psycopg.Connection[Any]) -> None:
    _seed(conn, [("fixed", "the quokkapod restarts"), ("fixed", "a wombatprobe deadlocks")])
    question = "Why does my quokkapod restart when the wombatprobe fails?"

    assert search_keyword(conn, question, "fixed", mode="and") == []
    assert len(search_keyword(conn, question, "fixed", mode="or")) == 2


def test_more_matched_terms_rank_higher(conn: psycopg.Connection[Any]) -> None:
    _seed(
        conn,
        [
            ("fixed", "the quokkapod restarts"),
            ("fixed", "the quokkapod restarts after the wombatprobe fails"),
        ],
    )
    hits = search_keyword(conn, "quokkapod wombatprobe", "fixed")
    assert [hit.text for hit in hits] == [
        "the quokkapod restarts after the wombatprobe fails",
        "the quokkapod restarts",
    ]
    assert hits[0].score > hits[1].score


def test_only_the_requested_strategy_is_searched(conn: psycopg.Connection[Any]) -> None:
    _seed(conn, [("fixed", "quokkapod in fixed"), ("structural", "quokkapod in structural")])
    assert [hit.text for hit in search_keyword(conn, "quokkapod", "structural")] == [
        "quokkapod in structural"
    ]


Q01 = (
    "What is the default value of terminationGracePeriodSeconds, and what happens when it runs out?"
)


def _tsquery_text(conn: psycopg.Connection[Any], mode: Mode, question: str) -> str:
    row = conn.execute(sql.SQL("select ({})::text").format(tsquery_sql(mode)), {"q": question})
    found = row.fetchone()
    assert found is not None
    return str(found[0])


def test_or_mode_tsquery_has_only_or_operators(conn: psycopg.Connection[Any]) -> None:
    # The swap happens in Postgres, so the string worth checking is the one Postgres builds.
    or_query = _tsquery_text(conn, "or", Q01)
    assert "|" in or_query and "&" not in or_query
    assert or_query.count("|") == _tsquery_text(conn, "and", Q01).count("&")


IDENTIFIER_CHUNK = "Set terminationGracePeriodSeconds in the Pod spec."


def test_a_known_identifier_finds_its_chunk(conn: psycopg.Connection[Any]) -> None:
    _seed(
        conn,
        [
            ("fixed", "Pods run on nodes."),
            ("fixed", IDENTIFIER_CHUNK),
            ("fixed", "Access control decides who can call the API."),
        ],
    )
    hits = search_keyword(conn, "What does terminationGracePeriodSeconds control?", "fixed")
    assert hits[0].text == IDENTIFIER_CHUNK
    assert "Pods run on nodes." not in [h.text for h in hits]


def test_no_idf_a_repeated_common_word_outranks_a_rare_identifier(
    conn: psycopg.Connection[Any],
) -> None:
    # Expected behaviour, not a bug: ts_rank_cd is BM25-like, not BM25, and has no inverse
    # document frequency. "Controllers control" matches the stem `control` twice (0.2), the
    # identifier once (0.1). This is how q02 lost images.md in Step 7.5 (NOTES.md).
    _seed(
        conn,
        [("fixed", "Controllers control the state of the cluster."), ("fixed", IDENTIFIER_CHUNK)],
    )
    hits = search_keyword(conn, "What does terminationGracePeriodSeconds control?", "fixed")
    assert [h.text for h in hits] == [
        "Controllers control the state of the cluster.",
        IDENTIFIER_CHUNK,
    ]
    assert hits[0].score == pytest.approx(2 * hits[1].score)


def test_and_finds_nothing_for_a_long_question_that_or_answers(
    conn: psycopg.Connection[Any],
) -> None:
    # The chunk holds the answer but not "value", "happens" or "runs", which AND also demands.
    _seed(conn, [("fixed", "terminationGracePeriodSeconds defaults to 30 seconds.")])
    assert search_keyword(conn, Q01, "fixed", mode="and") == []
    assert [h.text for h in search_keyword(conn, Q01, "fixed", mode="or")] == [
        "terminationGracePeriodSeconds defaults to 30 seconds."
    ]


def test_camel_case_identifier_is_one_token(conn: psycopg.Connection[Any]) -> None:
    # Expected behaviour, not a bug (AGENTS.md section 8): the parser keeps the field whole.
    _seed(conn, [("fixed", "set quokkaGracePeriodSeconds to 30")])
    assert search_keyword(conn, "quokka grace period", "fixed") == []
    assert len(search_keyword(conn, "quokkaGracePeriodSeconds", "fixed")) == 1
