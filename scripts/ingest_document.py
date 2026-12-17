#!/usr/bin/env python3
"""
ingest_document.py — load a paper/book/document into PHOTON-LSA L3 memory.

Extracts text from PDF / DOCX / TXT / Markdown, splits it into semantically
coherent episodes (~max-chunk-chars, paragraph-aware), and ingests each via
`POST /v1/memory/ingest`. After ingest the knowledge is recallable from chat
through the `lsa_memory_recall` tool (hybrid LSA+BM25 RRF) or auto-recall.

Usage:
  python3 ingest_document.py --file paper.pdf
  python3 ingest_document.py --file book.docx --source "My Book" --kind book --compact
  python3 ingest_document.py --file notes.md --max-chunk-chars 2000

Config is read from ~/.hermes/lsa_memory.json (url + token), overridable via
LSA_URL / LSA_TOKEN env vars. Writes go to the token's write_scope.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any

DEFAULT_CFG = Path.home() / ".hermes" / "lsa_memory.json"


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #
def extract_text(path: Path) -> str:
    """Return plain text for PDF / DOCX / TXT / Markdown."""
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix in (".docx", ".doc"):
        return _extract_docx(path)
    # .txt, .md, .markdown, anything else -> read directly
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_pdf(path: Path) -> str:
    try:
        import pdfplumber  # available in this env
    except ImportError:
        raise SystemExit(
            "PDF support needs `pdfplumber` (pip install pdfplumber). "
            "Or convert the PDF to .txt first."
        )
    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(txt)
    return "\n\n".join(pages)


def _extract_docx(path: Path) -> str:
    """Dependency-free DOCX text extraction (docx = zip with word/document.xml)."""
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml")
    except KeyError:
        raise SystemExit("Not a valid .docx (missing word/document.xml).")

    root = ET.fromstring(xml)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for p in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
        runs = [t.text or "" for t in p.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")]
        text = "".join(runs).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, max_chunk_chars: int = 1600) -> list[str]:
    """Paragraph-aware packing into <=max_chunk_chars episodes.

    Keeps whole paragraphs together when possible; hard-splits oversized
    paragraphs at a sentence/word boundary near the limit.
    """
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if buf:
            chunks.append("\n\n".join(buf))
            buf, buf_len = [], 0

    for para in paragraphs:
        # Oversized paragraph: hard-split at ~max_chunk_chars on a word boundary.
        while len(para) > max_chunk_chars:
            cut = para.rfind(" ", 0, max_chunk_chars)
            if cut <= 0:
                cut = max_chunk_chars
            buf.append(para[:cut].strip())
            flush()
            para = para[cut:].strip()

        add_len = len(para) + (2 if buf else 0)
        if buf and buf_len + add_len > max_chunk_chars:
            flush()
        buf.append(para)
        buf_len += add_len

    flush()
    return [c for c in chunks if c.strip()]


# --------------------------------------------------------------------------- #
# Ingest
# --------------------------------------------------------------------------- #
def lsa_post(url: str, token: str, path: str, payload: dict[str, Any], timeout: int = 120):
    req = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def load_cfg() -> tuple[str, str]:
    url = os.environ.get("LSA_URL")
    token = os.environ.get("LSA_TOKEN")
    if url and token:
        return url, token
    cfg = json.loads(DEFAULT_CFG.read_text())
    return cfg["url"], cfg["token"]


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "document"


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest a paper/book/document into PHOTON-LSA L3 memory.")
    ap.add_argument("--file", required=True, help="Path to PDF / DOCX / TXT / Markdown file")
    ap.add_argument("--source", default=None, help="Source label (default: file stem)")
    ap.add_argument("--kind", default="document", help="Kind label, e.g. paper/book/notes (default: document)")
    ap.add_argument("--max-chunk-chars", type=int, default=1600, help="Target episode size in chars (default: 1600)")
    ap.add_argument("--compact", action="store_true", help="Call /v1/memory/compact after ingest")
    args = ap.parse_args()

    path = Path(args.file).expanduser()
    if not path.exists():
        raise SystemExit(f"File not found: {path}")

    url, token = load_cfg()
    source = args.source or path.stem
    slug = slugify(source)

    print(f"Extracting text from {path.name} ...")
    text = extract_text(path)
    if not text.strip():
        raise SystemExit("No extractable text found (empty or image-only document?).")
    chunks = chunk_text(text, args.max_chunk_chars)
    print(f"  {len(text):,} chars -> {len(chunks)} episodes (~{args.max_chunk_chars} chars each)")

    total_toks = 0
    scope = None
    today = date.today().isoformat()
    for i, chunk in enumerate(chunks):
        payload = {
            "episode_id": f"{slug}::p{i:03d}",
            "timestamp": today,
            "text": chunk,
            "use_photon": True,
            "metadata": {"source": source, "kind": args.kind, "chunk": i, "of": len(chunks)},
        }
        resp = lsa_post(url, token, "/v1/memory/ingest", payload)
        scope = resp.get("scope", scope)
        total_toks += int(resp.get("n_tokens", 0))
        if (i + 1) % 10 == 0 or i == len(chunks) - 1:
            print(f"  [{i + 1}/{len(chunks)}] ingested (scope={scope}, {total_toks:,} tokens so far)")

    print(f"\nDone: {len(chunks)} episodes, {total_toks:,} tokens -> scope `{scope}`")

    if args.compact:
        c = lsa_post(url, token, "/v1/memory/compact", {})
        print(f"Compacted: {c}")

    print("\nRecall it from chat with: lsa_memory_recall(query=..., mode='hybrid')")


if __name__ == "__main__":
    main()