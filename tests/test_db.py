import pytest

from cta import config, db


def test_url_parsing():
    assert db.is_postgres("postgresql://u:p@h:5432/d") and db.is_postgres("postgres://h/d")
    assert not db.is_postgres("data/out/results.db") and not db.is_postgres("sqlite:///x.db")
    assert str(db.sqlite_path("sqlite:///data/x.db")) == "data\\x.db" or str(db.sqlite_path("sqlite:///data/x.db")) == "data/x.db"


def test_placeholders_are_rewritten_for_postgres_only():
    pg, lite = db.Database(None, "postgresql"), db.Database(None, "sqlite")
    assert pg._sql("SELECT ? , ?") == "SELECT %s , %s"
    assert lite._sql("SELECT ? , ?") == "SELECT ? , ?"


def test_create_replaces_previous_run_and_roundtrips_rows(tmp_path):
    url = tmp_path / "sub" / "r.db"
    d = db.create(url)
    d.insert_many("run_info", [{"key": "a", "value": "1"}])
    d.commit()
    d.close()
    d = db.create(url)  # a second run starts from an empty schema
    assert d.query("SELECT * FROM run_info") == []
    d.insert_many("run_info", [{"key": "a", "value": "2"}, {"key": "b", "value": "x"}])
    d.commit()
    assert d.one("SELECT value FROM run_info WHERE key=?", "b") == {"value": "x"}
    assert d.one("SELECT value FROM run_info WHERE key=?", "zzz") is None
    ro = db.connect_ro(url)
    assert len(ro.query("SELECT * FROM run_info")) == 2


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("CTA_DB_URL", "postgresql://x/y")
    monkeypatch.setenv("CTA_PROM_URL", "http://prom:9090")
    s = config.Settings.from_env()
    assert s.db_url == "postgresql://x/y" and s.prom_url == "http://prom:9090" and str(s.raw_dir).replace("\\", "/") == "data/raw"


def test_postgres_without_driver_gives_a_clear_error(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("psycopg"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match="postgres"):
        db.connect("postgresql://u@h/d")


def test_postgres_rewrite_rejects_percent_in_sql():
    pg = db.Database(None, "postgresql")
    assert pg._sql("SELECT ? , ?") == "SELECT %s , %s"
    import pytest

    with pytest.raises(ValueError):
        pg._sql("SELECT 1 WHERE x LIKE 'cpu%'")
