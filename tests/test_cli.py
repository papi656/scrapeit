import pytest

from scrapeit import __main__ as cli
from scrapeit.models import RunRecord


def record(source_id="s", error=None):
    return RunRecord(
        source_id=source_id,
        started_at="2026-01-01T00:00:00+00:00",
        mode="explore",
        sort="latest",
        count_cap=0,
        error=error,
    )


def patch_run_all(monkeypatch, records):
    calls = []

    def fake_run_all(*args, **kwargs):
        calls.append((args, kwargs))
        return records

    monkeypatch.setattr(cli, "run_all", fake_run_all)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    return calls


def test_defaults_forwarded(monkeypatch):
    calls = patch_run_all(monkeypatch, [record()])
    assert cli.main([]) == 0
    assert calls == [
        (
            ("latest", 10, "sources.yaml", "data_model.yaml"),
            {"do_extract": True, "do_post": True, "use_replay": True},
        )
    ]


def test_all_flags_forwarded(monkeypatch):
    calls = patch_run_all(monkeypatch, [record()])
    code = cli.main(
        [
            "--sort",
            "hottest",
            "--count",
            "3",
            "--sources",
            "s.yaml",
            "--data-model",
            "d.yaml",
            "--no-extract",
            "--no-post",
        ]
    )
    assert code == 0
    assert calls == [
        (
            ("hottest", 3, "s.yaml", "d.yaml"),
            {"do_extract": False, "do_post": False, "use_replay": True},
        )
    ]


def test_no_replay_flag_forwarded(monkeypatch):
    calls = patch_run_all(monkeypatch, [record()])
    assert cli.main(["--no-replay"]) == 0
    assert calls[0][1]["use_replay"] is False


def test_partial_failure_exits_zero(monkeypatch, capsys):
    patch_run_all(monkeypatch, [record("ok"), record("bad", error="boom")])
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "1/2 sources OK" in out
    assert "failures:" in out
    assert "  - bad: boom" in out


def test_all_failures_exit_one(monkeypatch, capsys):
    patch_run_all(monkeypatch, [record("bad", error="boom")])
    assert cli.main([]) == 1
    out = capsys.readouterr().out
    assert "0/1 sources OK" in out


def test_no_sources_exits_zero(monkeypatch):
    patch_run_all(monkeypatch, [])
    assert cli.main([]) == 0


def test_invalid_sort_rejected(monkeypatch):
    patch_run_all(monkeypatch, [])
    with pytest.raises(SystemExit) as exc:
        cli.main(["--sort", "oldest"])
    assert exc.value.code == 2
