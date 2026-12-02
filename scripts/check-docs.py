#!/usr/bin/env python3
"""Check local Markdown file links and mdBook chapter coverage."""

from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "docs" / "src"
INLINE_LINK = re.compile(r"!?\[[^\]\n]+\]\(([^\s)]+)\)")
REFERENCE_LINK = re.compile(r"^\s*\[[^\]\n]+\]:\s*(\S+)", re.MULTILINE)


def destinations(path):
    text = path.read_text(encoding="utf-8")
    # Fenced examples describe syntax; they do not link to repository files.
    text = re.sub(r"^```[^\n]*\n.*?^```\s*$", "", text, flags=re.MULTILINE | re.DOTALL)
    for destination in INLINE_LINK.findall(text) + REFERENCE_LINK.findall(text):
        parts = urlsplit(destination.strip("<>"))
        if parts.scheme or parts.netloc or not parts.path:
            continue
        yield (path.parent / unquote(parts.path)).resolve()


def main():
    pages = sorted(ROOT.glob("*.md")) + sorted(BOOK.rglob("*.md"))
    errors = []
    links = 0
    for page in pages:
        for destination in destinations(page):
            links += 1
            if not destination.is_file():
                errors.append("{}: missing file {}".format(page.relative_to(ROOT), destination))

    summary = BOOK / "SUMMARY.md"
    if not summary.is_file():
        errors.append("docs/src/SUMMARY.md is missing")
    else:
        chapters = set(destinations(summary))
        for page in BOOK.rglob("*.md"):
            if page != summary and page.resolve() not in chapters:
                errors.append("{}: absent from SUMMARY.md".format(page.relative_to(ROOT)))

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Checked {} Markdown files and {} local file links.".format(len(pages), links))
    return 0


if __name__ == "__main__":
    sys.exit(main())
