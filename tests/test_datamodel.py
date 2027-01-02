import pytest

from scrapeit.datamodel import DataModel, DataModelError, Field, load_data_model, validate


def write(path, text):
    path.write_text(text)
    return path


def sample_model():
    return DataModel(
        name="thing",
        description="A thing.",
        fields=[
            Field("name", "string", required=True, description="The name."),
            Field("kind", "enum", values=["a", "b"]),
            Field("tags", "list", of="string"),
            Field("count", "int"),
            Field("score", "float"),
            Field("flag", "bool"),
            Field("when", "date"),
            Field("meta", "object"),
        ],
    )


def test_load_valid_model(tmp_path):
    p = write(
        tmp_path / "model.yaml",
        """
name: thing
description: A thing.
fields:
  - name: name
    type: string
    required: true
    description: The name.
  - name: kind
    type: enum
    values: [a, b]
  - name: tags
    type: list
    of: string
""",
    )
    model = load_data_model(p)
    assert model.name == "thing"
    assert model.description == "A thing."
    assert model.fields[0] == Field("name", "string", True, "The name.", [], None)
    assert model.fields[1].values == ["a", "b"]
    assert model.fields[2].of == "string"


def test_load_defaults_name_and_description(tmp_path):
    p = write(tmp_path / "model.yaml", "fields:\n  - name: x\n")
    model = load_data_model(p)
    assert model.name == "record"
    assert model.description == ""
    assert model.fields[0].type == "string"


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("- a list\n", "must contain a mapping"),
        ("name: x\nfields: []\n", "'fields' must be a non-empty list"),
        ("name: x\nfields:\n  - type: string\n", "missing 'name'"),
        ("name: x\nfields:\n  - name: a\n  - name: a\n", "duplicate field 'a'"),
        ("name: x\nfields:\n  - name: a\n    type: weird\n", "unknown type 'weird'"),
        ("name: x\nfields:\n  - name: a\n    type: enum\n", "needs 'values'"),
    ],
)
def test_load_rejects_malformed_models(tmp_path, text, fragment):
    p = write(tmp_path / "model.yaml", text)
    with pytest.raises(DataModelError, match=fragment):
        load_data_model(p)


def test_load_missing_file(tmp_path):
    with pytest.raises(DataModelError, match="data model not found"):
        load_data_model(tmp_path / "nope.yaml")


def test_prompt_block_lists_types_required_and_values():
    text = sample_model().prompt_block()
    assert "- name (type=string, REQUIRED): The name." in text
    assert "- kind (type=enum, one of [a, b], optional)" in text
    assert "- tags (type=list, of string, optional)" in text


def test_validate_non_object():
    clean, problems = validate(sample_model(), ["not", "an", "object"])
    assert clean == {}
    assert problems == ["expected an object, got list"]


def test_validate_full_row_and_coercion():
    payload = {
        "name": "x",
        "kind": "a",
        "tags": ["one", "two"],
        "count": "3",
        "score": 4,
        "flag": True,
        "when": "2026-01-01",
        "meta": {"a": 1},
    }
    clean, problems = validate(sample_model(), payload)
    assert problems == []
    assert clean == {
        "name": "x",
        "kind": "a",
        "tags": ["one", "two"],
        "count": 3,
        "score": 4.0,
        "flag": True,
        "when": "2026-01-01",
        "meta": {"a": 1},
    }


def test_validate_reports_unknown_and_missing_required():
    clean, problems = validate(sample_model(), {"bogus": 1})
    assert clean == {}
    assert "dropped unknown field 'bogus'" in problems
    assert "required field 'name' is missing" in problems


def test_validate_empty_values_are_omitted():
    payload = {"name": "x", "tags": [], "meta": {}, "kind": ""}
    clean, problems = validate(sample_model(), payload)
    assert clean == {"name": "x"}
    assert problems == []


def test_validate_bad_values_are_reported():
    payload = {
        "name": "x",
        "kind": "z",
        "count": "nope",
        "score": "nope",
        "flag": "yes",
        "tags": "single",
    }
    clean, problems = validate(sample_model(), payload)
    assert "field 'kind' is 'z', not one of ['a', 'b']" in problems
    assert "field 'count' is not an int: 'nope'" in problems
    assert "field 'score' is not a float: 'nope'" in problems
    assert "field 'flag' is not a bool: 'yes'" in problems
    assert "kind" not in clean
    assert clean == {"name": "x", "tags": ["single"]}
