from harness import db
from harness.models.llm.cache import ResponseCache, cache_key


def _conn(tmp_path):
    conn = db.connect(tmp_path / "cache.db")
    db.migrate(conn)
    return conn


BASE = dict(model_id="m", base_url="http://x/v1", temperature=0.0,
            max_tokens=64, prompt="What is 7 + 5?", repeat=1)


def test_miss_returns_none(tmp_path):
    conn = _conn(tmp_path)
    assert ResponseCache(conn).get(cache_key(**BASE)) is None
    conn.close()


def test_put_get_roundtrip(tmp_path):
    conn = _conn(tmp_path)
    cache = ResponseCache(conn)
    key = cache_key(**BASE)
    resp = {"text": "12", "total_tokens": 7, "raw": {"model": "m"}}
    cache.put(key, "m", resp)
    assert cache.get(key) == resp
    conn.close()


def test_key_is_deterministic():
    assert cache_key(**BASE) == cache_key(**BASE)


def test_key_changes_with_every_field():
    base = cache_key(**BASE)
    for field, value in [("model_id", "m2"), ("base_url", "http://y/v1"),
                         ("temperature", 0.7), ("max_tokens", 128),
                         ("prompt", "other"), ("repeat", 2)]:
        assert cache_key(**{**BASE, field: value}) != base, field
