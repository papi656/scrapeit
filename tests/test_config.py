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


def test_llm_config_parses_extra_headers(monkeypatch):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://example.com/v1")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "k")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "m")
    monkeypatch.setenv(
        "LLM_SCRAPE_HEADERS", '{"x-opencode-session": "scrapeit"}'
    )
    cfg = llm_config("scrape")
    assert cfg.headers == {"x-opencode-session": "scrapeit"}


def test_extract_inherits_scrape_headers_when_block_incomplete(monkeypatch):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://example.com/v1")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "k")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "m")
    monkeypatch.setenv("LLM_SCRAPE_HEADERS", '{"x-test": "yes"}')
    monkeypatch.setenv("LLM_EXTRACT_MODEL", "extract-model")
    cfg = llm_config("extract")
    assert cfg.headers == {"x-test": "yes"}
    assert cfg.model == "extract-model"


def test_extract_can_override_headers(monkeypatch):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://example.com/v1")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "k")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "m")
    monkeypatch.setenv("LLM_SCRAPE_HEADERS", '{"x-test": "scrape"}')
    monkeypatch.setenv("LLM_EXTRACT_MODEL", "extract-model")
    monkeypatch.setenv("LLM_EXTRACT_HEADERS", '{"x-test": "extract"}')
    cfg = llm_config("extract")
    assert cfg.headers == {"x-test": "extract"}


@pytest.mark.parametrize(
    "raw",
    ["not json", "[]", '"string"', '{"": "x"}', '{"x": 1}'],
)
def test_llm_config_rejects_malformed_headers(monkeypatch, raw):
    monkeypatch.setenv("LLM_SCRAPE_BASE_URL", "http://example.com/v1")
    monkeypatch.setenv("LLM_SCRAPE_API_KEY", "k")
    monkeypatch.setenv("LLM_SCRAPE_MODEL", "m")
    monkeypatch.setenv("LLM_SCRAPE_HEADERS", raw)
    with pytest.raises(ConfigError, match="LLM_SCRAPE_HEADERS"):
        llm_config("scrape")


def test_scrape_and_extract_clients_pass_default_headers(monkeypatch):
    from scrapeit import extract as extract_mod
    from scrapeit import reader as reader_mod
    from scrapeit.config import LLMConfig

    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return object()

    cfg = LLMConfig(
        "extract",
        "https://opencode.ai/inference/go/openai/v1",
        "k",
        "deepseek-v4.1-flash",
        {"x-opencode-session": "scrapeit"},
    )
    monkeypatch.setattr(extract_mod, "OpenAI", fake_openai)
    extract_mod._client(cfg)
    assert captured["default_headers"] == {"x-opencode-session": "scrapeit"}
    assert captured["base_url"] == "https://opencode.ai/inference/go/openai/v1"

    captured.clear()
    monkeypatch.setattr(reader_mod, "OpenAI", fake_openai)
    reader_mod._client(cfg)
    assert captured["default_headers"] == {"x-opencode-session": "scrapeit"}
