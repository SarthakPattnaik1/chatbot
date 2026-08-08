"""Utility for collecting content from the Stetson Law OCPD site."""

from __future__ import annotations

import argparse
import json
import re
from collections import deque
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urldefrag, urlparse

import requests

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
DEFAULT_BASE_URL = "https://connect.stetson.edu/career-and-professional-development/index.php"
DEFAULT_OUTPUT = Path("data/stetson_ocpd_pages.json")
EXCLUDED_EXTENSIONS = {"pdf", "jpg", "jpeg", "png", "gif", "doc", "docx"}


@dataclass
class Page:
    url: str
    title: str
    content: str
    heading: str | None = None

    def to_dict(self) -> dict:
        data = {
            "url": self.url,
            "title": self.title,
            "content": self.content,
        }
        if self.heading:
            data["heading"] = self.heading
        return data


def normalize_whitespace(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join([line for line in lines if line])


class _ContentParser(HTMLParser):
    """Collect paragraph, list, and heading text from a HTML document."""

    _TEXT_TAGS = {"p", "li"}
    _HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self, prefer_main: bool):
        super().__init__()
        self.prefer_main = prefer_main
        self._main_depth = 0
        self._body_depth = 0
        self._tag_stack: list[str] = []
        self._buffers: list[list[str]] = []
        self.sections: list[str] = []
        self.headings: list[str] = []

    def _in_scope(self) -> bool:
        if self.prefer_main:
            return self._main_depth > 0
        return self._main_depth > 0 or self._body_depth > 0

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: D401 - HTMLParser signature
        if tag == "main":
            self._main_depth += 1
        elif tag == "body":
            self._body_depth += 1

        if not self._in_scope():
            return

        if tag in self._TEXT_TAGS or tag in self._HEADING_TAGS:
            self._tag_stack.append(tag)
            self._buffers.append([])

    def handle_endtag(self, tag: str) -> None:  # noqa: D401 - HTMLParser signature
        if tag == "main" and self._main_depth:
            self._main_depth -= 1
        elif tag == "body" and self._body_depth:
            self._body_depth -= 1

        if not self._tag_stack or self._tag_stack[-1] != tag:
            return

        text = "".join(self._buffers.pop()).strip()
        self._tag_stack.pop()
        if not text:
            return

        text = re.sub(r"\s+", " ", text)
        if tag in self._HEADING_TAGS:
            self.headings.append(text)
        else:
            self.sections.append(text)

    def handle_data(self, data: str) -> None:  # noqa: D401 - HTMLParser signature
        if not self._buffers:
            return
        self._buffers[-1].append(data)


class _LinkParser(HTMLParser):
    """Extract anchor href attributes."""

    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: D401 - HTMLParser signature
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self.links.append(href)


class _TitleParser(HTMLParser):
    """Extract the page title text."""

    def __init__(self):
        super().__init__()
        self._in_title = False
        self.title_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: D401 - HTMLParser signature
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:  # noqa: D401 - HTMLParser signature
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:  # noqa: D401 - HTMLParser signature
        if self._in_title:
            self.title_parts.append(data)

    @property
    def title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.title_parts)).strip()


def extract_main_text(html: str) -> tuple[str, list[str]]:
    prefer_main = "<main" in html.lower()
    parser = _ContentParser(prefer_main=prefer_main)
    parser.feed(html)
    text = normalize_whitespace("\n".join(parser.sections))
    return text, parser.headings


def should_follow(url: str, base_domain: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.netloc != base_domain:
        return False
    if parsed.path.split(".")[-1].lower() in EXCLUDED_EXTENSIONS:
        return False
    return True


def chunk_text(text: str, max_chars: int = 1500) -> Iterable[str]:
    paragraphs = [para.strip() for para in text.split("\n") if para.strip()]
    buffer: list[str] = []
    length = 0
    for paragraph in paragraphs:
        paragraph_length = len(paragraph) + 1
        if length + paragraph_length > max_chars and buffer:
            yield " ".join(buffer)
            buffer = [paragraph]
            length = len(paragraph)
        else:
            buffer.append(paragraph)
            length += paragraph_length
    if buffer:
        yield " ".join(buffer)


def crawl_site(base_url: str) -> list[Page]:
    start_url = base_url.rstrip("/")
    base_domain = urlparse(start_url).netloc
    visited: set[str] = set()
    queue: deque[str] = deque([start_url])
    pages: list[Page] = []

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    while queue:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)
        try:
            response = session.get(current, timeout=20)
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Skipping {current}: {exc}")
            continue

        text, headings = extract_main_text(response.text)
        title_parser = _TitleParser()
        title_parser.feed(response.text)
        page_title = title_parser.title or current

        for index, chunk in enumerate(chunk_text(text)):
            heading = headings[index] if index < len(headings) else None
            pages.append(Page(url=current, title=page_title, content=chunk, heading=heading))

        link_parser = _LinkParser()
        link_parser.feed(response.text)
        for href in link_parser.links:
            href = urljoin(current, href)
            href, _ = urldefrag(href)
            if should_follow(href, base_domain) and href not in visited:
                queue.append(href)
    return pages


def run(base_url: str, output_path: Path) -> None:
    pages = crawl_site(base_url)
    if not pages:
        print("No pages collected; the output file was not modified.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump([page.to_dict() for page in pages], file, ensure_ascii=False, indent=2)
    print(f"Saved {len(pages)} sections to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Starting page to crawl. Defaults to the OCPD landing page.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Where to store the collected JSON data.",
    )
    args = parser.parse_args()
    run(args.base_url, args.output)


if __name__ == "__main__":
    main()
