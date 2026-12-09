import psycopg
import pytest

pytestmark = pytest.mark.db


def test_contract_applied(clean_db):
    with psycopg.connect(clean_db) as conn:
        n = conn.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema IN ('raw','ml') AND table_type='BASE TABLE'"
        ).fetchone()[0]
    assert n == 10
