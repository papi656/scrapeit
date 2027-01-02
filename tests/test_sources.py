import pytest

from scrapeit.sources import SourceError, load_sources


def write(path, text):
    path.write_text(text)
    return path


def test_load_sources_valid(tmp_path):
    p = write(
        tmp_path / "sources.yaml",
        """
- id: reddit:r/Test
  url: https://www.reddit.com/r/Test/
  sort_urls:
    latest: https://www.reddit.com/r/Test/new/
- id: plain:site
  url: https://example.com/
""",
    )
    sources = load_sources(p)
    assert [s.id for s in sources] == ["reddit:r/Test", "plain:site"]
    assert sources[0].sort_urls == {"latest": "https://www.reddit.com/r/Test/new/"}
    assert sources[1].sort_urls == {}


def test_load_sources_empty_file_is_empty_list(tmp_path):
    p = write(tmp_path / "sources.yaml", "")
    assert load_sources(p) == []


def test_missing_file_raises(tmp_path):
    with pytest.raises(SourceError, match="source list not found"):
        load_sources(tmp_path / "nope.yaml")


def test_top_level_must_be_list(tmp_path):
    p = write(tmp_path / "sources.yaml", "id: x\nurl: https://example.com\n")
    with pytest.raises(SourceError, match="must contain a list"):
        load_sources(p)


def test_entry_must_be_mapping(tmp_path):
    p = write(tmp_path / "sources.yaml", "- just-a-string\n")
    with pytest.raises(SourceError, match="entry 0 is not a mapping"):
        load_sources(p)


@pytest.mark.parametrize("missing", ["id", "url"])
def test_missing_required_keys(tmp_path, missing):
    entry = {"id": "x", "url": "https://example.com"}
    entry.pop(missing)
    p = write(tmp_path / "sources.yaml", f"- {entry}\n")
    with pytest.raises(SourceError, match=f"missing '{missing}'"):
        load_sources(p)


def test_duplicate_ids_rejected(tmp_path):
    p = write(
        tmp_path / "sources.yaml",
        "- id: x\n  url: https://a.example\n- id: x\n  url: https://b.example\n",
    )
    with pytest.raises(SourceError, match="duplicate source id 'x'"):
        load_sources(p)
