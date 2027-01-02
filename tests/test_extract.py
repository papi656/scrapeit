import json

import pytest

from conftest import fake_response, llm_cfg
from scrapeit import extract
from scrapeit.datamodel import DataModel, Field
from scrapeit.models import Item


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(extract.time, "sleep", lambda seconds: None)


def model():
    return DataModel(
        name="thing",
        description="A test thing.",
        fields=[
            Field("name", "string", required=True, description="The name."),
            Field("age", "int"),
            Field("tags", "list", of="string"),
        ],
    )


def item(**overrides):
    values = dict(
        title="A post",
        url="https://example.com/post/1",
        body="Alice is 30 and likes a and b.",
        author="someone",
        published_at="2026-01-01",
    )
    values.update(overrides)
    return Item(**values)


def test_extract_valid_json_and_prompt(make_fake_client):
    client = make_fake_client(
        [fake_response(json.dumps({"name": "Alice", "age": 30, "tags": ["a", "b"]}), total_tokens=17)]
    )
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())

    assert result.rows == [
        {"name": "Alice", "age": 30, "tags": ["a", "b"], "_source_url": "https://example.com/post/1"}
    ]
    assert result.errors == []
    assert result.llm_calls == 1
    assert result.tokens == 17

    call = client.completions.calls[0]
    assert call["model"] == "fake-model"
    assert call["temperature"] == 0
    system = call["messages"][0]["content"]
    user = call["messages"][1]["content"]
    assert "Return the JSON object and nothing else" in system
    assert "WHAT THIS IS: A test thing." in user
    assert "- name (type=string, REQUIRED): The name." in user
    assert "title: A post" in user
    assert "url: https://example.com/post/1" in user
    assert "body:\nAlice is 30 and likes a and b." in user


def test_extract_accepts_json_code_fence(make_fake_client):
    fenced = "```json\n" + json.dumps({"name": "Alice"}) + "\n```"
    client = make_fake_client([fake_response(fenced, total_tokens=5)])
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows[0]["name"] == "Alice"
    assert result.errors == []


def test_extract_accepts_json_wrapped_in_prose(make_fake_client):
    content = "Here you go: " + json.dumps({"name": "Alice"}) + " done."
    client = make_fake_client([fake_response(content)])
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows[0]["name"] == "Alice"


def test_extract_unparseable_json_is_retried_then_reported(make_fake_client):
    client = make_fake_client(
        [fake_response("not json", total_tokens=3) for _ in range(extract.MAX_ATTEMPTS)]
    )
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows == []
    assert result.llm_calls == extract.MAX_ATTEMPTS
    assert result.tokens == 3 * extract.MAX_ATTEMPTS
    assert len(result.errors) == 1
    assert "extract returned unparseable JSON" in result.errors[0]


def test_extract_recovers_from_one_malformed_response(make_fake_client):
    client = make_fake_client(
        [
            fake_response("not json", total_tokens=3),
            fake_response(json.dumps({"name": "Alice"}), total_tokens=4),
        ]
    )
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows[0]["name"] == "Alice"
    assert result.llm_calls == 2
    assert result.tokens == 7
    assert result.errors == []


def test_extract_drops_row_missing_required_fields(make_fake_client):
    client = make_fake_client([fake_response(json.dumps({"age": 30}))])
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows == []
    assert any("required field 'name' is missing" in e for e in result.errors)


def test_extract_drops_invalid_enum_value(make_fake_client):
    enum_model = DataModel(
        "thing",
        "",
        [
            Field("name", "string", required=True),
            Field("kind", "enum", values=["a", "b"]),
        ],
    )
    client = make_fake_client([fake_response(json.dumps({"name": "Alice", "kind": "z"}))])
    result = extract.extract([item()], enum_model, client=client, llm_cfg=llm_cfg())
    assert result.rows == [{"name": "Alice", "_source_url": "https://example.com/post/1"}]
    assert any("field 'kind' is 'z', not one of ['a', 'b']" in e for e in result.errors)


def test_extract_empty_object_produces_no_row(make_fake_client):
    client = make_fake_client([fake_response("{}")])
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows == []
    assert any("required field 'name' is missing" in e for e in result.errors)


def test_extract_unknown_fields_are_dropped(make_fake_client):
    client = make_fake_client([fake_response(json.dumps({"name": "Alice", "bogus": 1}))])
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.rows == [{"name": "Alice", "_source_url": "https://example.com/post/1"}]
    assert any("dropped unknown field 'bogus'" in e for e in result.errors)


def test_extract_retries_transient_call_failure(make_fake_client):
    client = make_fake_client(
        [
            RuntimeError("upstream 500"),
            fake_response(json.dumps({"name": "Bob"})),
        ]
    )
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert len(result.rows) == 1
    assert result.rows[0]["name"] == "Bob"
    assert result.llm_calls == 1
    assert result.errors == []


def test_extract_failure_is_isolated_per_item(make_fake_client):
    client = make_fake_client(
        [RuntimeError("upstream 500") for _ in range(extract.MAX_ATTEMPTS)]
        + [fake_response(json.dumps({"name": "Bob"}))]
    )
    result = extract.extract(
        [item(), item(url="https://example.com/post/2")],
        model(),
        client=client,
        llm_cfg=llm_cfg(),
    )
    assert len(result.rows) == 1
    assert result.rows[0]["name"] == "Bob"
    assert result.llm_calls == 1
    assert len(result.errors) == 1
    assert "extract call failed: RuntimeError: upstream 500" in result.errors[0]


def test_extract_handles_missing_usage(make_fake_client):
    resp = fake_response(json.dumps({"name": "Alice"}))
    resp.usage = None
    client = make_fake_client([resp])
    result = extract.extract([item()], model(), client=client, llm_cfg=llm_cfg())
    assert result.tokens == 0


def test_extract_one_call_per_item(make_fake_client):
    client = make_fake_client(
        [
            fake_response(json.dumps({"name": "A"})),
            fake_response(json.dumps({"name": "B"})),
        ]
    )
    result = extract.extract(
        [item(), item(url="https://example.com/post/2", title="Second")],
        model(),
        client=client,
        llm_cfg=llm_cfg(),
    )
    assert result.llm_calls == 2
    assert len(client.completions.calls) == 2
    assert [r["name"] for r in result.rows] == ["A", "B"]
