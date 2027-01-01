import pytest

from scrapeit import config
from scrapeit.config import ConfigError, LLMConfig, llm_config, sink_config


def test_llm_config_requires_all_scrape_fields():
    with pytest.raises(ConfigError) as exc:
        llm_config("scrape")
    message = str(exc.value)
    assert "LLM_SCRAPE_BASE_URL" in message
    assert "LLM_SCRAPE_API_KEY" in message
    assert "LLM_SCRAPE_MODEL" in message


def test_llm_config_strips_trailing_slash(monkeypatch):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://example.com/v1/")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "k")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "m")
    cfg = llm_config("scrape")
    assert cfg == LLMConfig("scrape", "http://example.com/v1", "k", "m")


def test_extract_falls_back_to_scrape_values(monkeypatch):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://scrape/v1")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "sk")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "scrape-model")
    cfg = llm_config("extract")
    assert cfg.base_url == "http://scrape/v1"
    assert cfg.api_key == "sk"
    assert cfg.model == "scrape-model"


def test_extract_can_override_one_field(monkeypatch):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://scrape/v1")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "sk")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "scrape-model")
    monkeypatch.setenv("LLM_EXTRACT_MODEL", "extract-model")
    cfg = llm_config("extract")
    assert cfg.base_url == "http://scrape/v1"
    assert cfg.api_key == "sk"
    assert cfg.model == "extract-model"


def test_extract_without_any_config_reports_scrape_names_via_fallback():
    with pytest.raises(ConfigError) as exc:
        llm_config("extract")
    assert "LLM_SCRAPE_BASE_URL" in str(exc.value)

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://scrape/v1")
        with pytest.raises(ConfigError) as exc2:
            llm_config("extract")
        assert "LLM_EXTRACT_API_KEY" in str(exc2.value) or "LLM_SCRAPE_API_KEY" in str(exc2.value)
    finally:
        monkeypatch.undo()


def test_sink_config_defaults():
    cfg = sink_config()
    assert cfg.endpoint_url is None
    assert cfg.auth_header == "Authorization"
    assert cfg.auth_scheme == "Bearer"
    assert cfg.auth_token is None
    assert cfg.mode == "batch"
    assert cfg.max_retries == 3
    assert cfg.timeout == 30.0


def test_sink_config_reads_env(monkeypatch):
    monkeypatch.setenv("SINK_ENDPOINT_URL", "http://localhost:8010/questions")
    monkeypatch.setenv("SINK_AUTH_HEADER", "X-Api-Key")
    monkeypatch.setenv("SINK_AUTH_SCHEME", "Token")
    monkeypatch.setenv("SINK_AUTH_TOKEN", "secret")
    monkeypatch.setenv("SINK_MODE", "ITEM")
    monkeypatch.setenv("SINK_MAX_RETRIES", "5")
    monkeypatch.setenv("SINK_TIMEOUT", "2.5")
    cfg = sink_config()
    assert cfg.endpoint_url == "http://localhost:8010/questions"
    assert cfg.auth_header == "X-Api-Key"
    assert cfg.auth_scheme == "Token"
    assert cfg.auth_token == "secret"
    assert cfg.mode == "item"
    assert cfg.max_retries == 5
    assert cfg.timeout == 2.5


@pytest.mark.parametrize(
    ("name", "value", "fragment"),
    [
        ("SINK_MODE", "weird", "SINK_MODE"),
        ("SINK_MAX_RETRIES", "lots", "SINK_MAX_RETRIES"),
        ("SINK_TIMEOUT", "soon", "SINK_TIMEOUT"),
    ],
)
def test_sink_config_rejects_malformed_values(monkeypatch, name, value, fragment):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError) as exc:
        sink_config()
    assert fragment in str(exc.value)
