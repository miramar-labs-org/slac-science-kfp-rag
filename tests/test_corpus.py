"""The web corpus: only URLs and hashes are committed; deploy must use exactly that text."""

import json

import pytest

from conftest import ROOT
from scripts import corpus, deploy_pipeline as deploy

URL = "https://example.org/news/some-page"


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A project with one docs_src file, and a fake web page behind page_text."""
    root, store = tmp_path / "repo", tmp_path / "store"
    (root / "docs_src").mkdir(parents=True)
    (root / "docs_src" / "own.txt").write_text("own doc")
    pages = {URL: "x" * corpus.MIN_CHARS}
    monkeypatch.setattr(corpus, "page_text", lambda url, _dir: pages[url])
    return root, store, pages


def test_committed_manifest_is_sound():
    rows = corpus.load_manifest(ROOT)
    assert len(rows) > 200
    ids = [r["doc_id"] for r in rows] + [f.stem for f in (ROOT / "docs_src").iterdir()]
    assert len(set(ids)) == len(ids)  # ingest uses the filename stem as doc_id
    for r in rows:
        assert set(r) == {"doc_id", "url", "sha256", "chars"}  # never the page text
        assert r["doc_id"] == corpus.doc_id_for(r["url"])


def test_add_then_restore_missing_text(site):
    root, store, _ = site
    assert corpus.add([URL, URL], root, store) == 1
    f = corpus.text_path("news-some-page", store)
    f.unlink()
    assert corpus.restore(root, store) == [f]


def test_add_skips_short_pages_and_rejects_a_used_doc_id(site):
    root, store, pages = site
    pages["https://example.org/short"] = "x"
    assert corpus.add(["https://example.org/short"], root, store) == 0
    pages["https://example.org/own"] = "x" * corpus.MIN_CHARS
    with pytest.raises(ValueError, match="own"):
        corpus.add(["https://example.org/own"], root, store)


def test_restore_rejects_a_page_that_changed_online(site):
    root, store, pages = site
    corpus.add([URL], root, store)
    corpus.text_path("news-some-page", store).unlink()
    pages[URL] += "edited"
    with pytest.raises(RuntimeError, match="changed"):
        corpus.restore(root, store)


@pytest.mark.parametrize("damage", [lambda f: f.unlink(), lambda f: f.write_text("altered")])
def test_deploy_fails_on_missing_or_altered_text(site, tmp_path, damage):
    root, store, _ = site
    corpus.add([URL], root, store)
    damage(corpus.text_path("news-some-page", store))
    with pytest.raises(RuntimeError, match="news-some-page"):
        deploy._sync_docs(tmp_path / "pvc", root, store)
    assert not (tmp_path / "pvc").exists()


def test_deploy_copies_both_sources_and_removes_dropped_docs(site, tmp_path):
    root, store, _ = site
    corpus.add([URL], root, store)
    pvc = tmp_path / "pvc"
    pvc.mkdir()
    (pvc / "dropped.txt").write_text("no longer in the repo")
    deploy._sync_docs(pvc, root, store)
    assert {str(f.relative_to(pvc)) for f in pvc.rglob("*.txt")} == {"own.txt", "corpus/news-some-page.txt"}


def test_input_hash_covers_the_corpus(site):
    root, store, _ = site
    before = deploy.input_hash(root)
    corpus.add([URL], root, store)
    assert deploy.input_hash(root) != before
    assert json.loads(corpus.manifest_path(root).read_text())["url"] == URL
