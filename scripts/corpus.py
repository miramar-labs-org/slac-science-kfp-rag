#!/usr/bin/env python3
"""
The SLAC web corpus: public pages ingested next to docs_src/.

The page text is SLAC's, so it is not committed. corpus/manifest.jsonl lists each page's
URL and the hash of its extracted text; the text itself lives on the DGX in CORPUS_DIR.

Usage:
  python3 scripts/corpus.py                  # restore any missing text, then check every hash
  python3 scripts/corpus.py --add urls.txt   # add new pages (one URL per line) to the manifest

Needs trafilatura==2.4.0 (another version can extract different text and fail the hash check).
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.parse
import urllib.request

CORPUS_DIR = pathlib.Path(os.path.expanduser("~/shared/slac-science-corpus"))
TRAFILATURA_VERSION = "2.4.0"
MIN_CHARS = 1500  # shorter pages are navigation or stubs
_MANIFEST = pathlib.Path("corpus") / "manifest.jsonl"
_ROOT = pathlib.Path(__file__).resolve().parent.parent


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def manifest_path(root: pathlib.Path = _ROOT) -> pathlib.Path:
    return root / _MANIFEST


def load_manifest(root: pathlib.Path = _ROOT) -> list:
    path = manifest_path(root)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def text_path(doc_id: str, corpus_dir: pathlib.Path) -> pathlib.Path:
    return corpus_dir / "docs" / f"{doc_id}.txt"


def corpus_files(root: pathlib.Path = _ROOT, corpus_dir: pathlib.Path = CORPUS_DIR) -> list:
    """Text file of every page in the manifest. Raises if one is missing or altered."""
    files, bad = [], []
    for row in load_manifest(root):
        f = text_path(row["doc_id"], corpus_dir)
        if not f.exists():
            bad.append(f"{row['doc_id']}: missing")
        elif hashlib.sha256(f.read_bytes()).hexdigest() != row["sha256"]:
            bad.append(f"{row['doc_id']}: text does not match the manifest")
        files.append(f)
    if bad:
        raise RuntimeError(
            f"{len(bad)} corpus page(s) unusable in {corpus_dir} — run scripts/corpus.py:\n  " + "\n  ".join(bad[:10])
        )
    return files


def doc_id_for(url: str) -> str:
    return urllib.parse.urlparse(url).path.strip("/").replace("/", "-")


def page_text(url: str, corpus_dir: pathlib.Path) -> str:
    """Extracted text of a page, from the saved HTML when there is one."""
    import trafilatura

    if trafilatura.__version__ != TRAFILATURA_VERSION:
        raise RuntimeError(f"need trafilatura=={TRAFILATURA_VERSION}, found {trafilatura.__version__}")
    html = corpus_dir / "html" / f"{sha256(url)[:16]}.html"
    if not html.exists():
        # An HTTP error (e.g. 403 when the site limits us) propagates and stops the run.
        req = urllib.request.Request(url, headers={"User-Agent": "corpus-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read()
        html.parent.mkdir(parents=True, exist_ok=True)
        html.write_bytes(body)
        time.sleep(1)
    return trafilatura.extract(html.read_bytes(), include_comments=False) or ""


def _write_text(doc_id: str, text: str, corpus_dir: pathlib.Path):
    f = text_path(doc_id, corpus_dir)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(text.encode())


def restore(root: pathlib.Path = _ROOT, corpus_dir: pathlib.Path = CORPUS_DIR) -> list:
    """Write the text of missing pages, then check all of them."""
    for row in load_manifest(root):
        if text_path(row["doc_id"], corpus_dir).exists():
            continue
        text = page_text(row["url"], corpus_dir)
        if sha256(text) != row["sha256"]:
            raise RuntimeError(f"{row['url']} no longer matches the manifest — the page has changed")
        _write_text(row["doc_id"], text, corpus_dir)
    return corpus_files(root, corpus_dir)


def add(urls: list, root: pathlib.Path = _ROOT, corpus_dir: pathlib.Path = CORPUS_DIR) -> int:
    """Add pages to the manifest. Returns how many were added; short pages are skipped."""
    rows = load_manifest(root)
    known = {r["url"] for r in rows}
    ids = {r["doc_id"] for r in rows} | {f.stem for f in (root / "docs_src").rglob("*") if f.is_file()}
    added = 0
    for url in urls:
        if url in known:
            continue
        text, doc_id = page_text(url, corpus_dir), doc_id_for(url)
        if len(text) < MIN_CHARS:
            print(f"skipped ({len(text)} chars): {url}")
            continue
        if doc_id in ids:
            raise ValueError(f"doc_id '{doc_id}' is already used ({url})")
        _write_text(doc_id, text, corpus_dir)
        rows.append({"doc_id": doc_id, "url": url, "sha256": sha256(text), "chars": len(text)})
        known.add(url)
        ids.add(doc_id)
        added += 1
    rows.sort(key=lambda r: r["doc_id"])
    path = manifest_path(root)
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--add", metavar="URLS_TXT", help="file of page URLs to add to the manifest")
    args = parser.parse_args()
    if args.add:
        urls = [u.strip() for u in pathlib.Path(args.add).read_text().splitlines() if u.strip()]
        print(f"Added {add(urls)} page(s)")
    print(f"{len(restore())} page(s) present and matching the manifest in {CORPUS_DIR}")


if __name__ == "__main__":
    sys.exit(main())
