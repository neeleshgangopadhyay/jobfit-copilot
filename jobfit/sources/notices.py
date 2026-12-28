"""Notice watcher: spots new recruitment notices on official pages (DRDO, EME, ...).

Government pages have no API and each is laid out differently, so this does
not parse any one site's layout. It reads every link on the page and keeps the
ones that look like openings, which works on any page and survives redesigns:

  1. collect each <a> link with its text and the text just before it;
  2. a link whose own text is generic ("View", "Advertisement", "Download")
     takes its title from the text before it, which is where tables put the
     notice's name;
  3. keep links whose title, nearby text or address matches the keywords
     (internship, apprentice, JRF, recruitment, ...);
  4. a notice's id is a hash of its address, so tomorrow's run reports only
     what is new.

The text before each link is stored as `context`: dates and advertisement
numbers sit there, and Day 6's field extractor reads them.
"""
from __future__ import annotations

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlparse

from ..core.normalise import clean_whitespace
from .http import fetch_bytes, get_text

DEFAULT_KEYWORDS = (
    "intern", "internship", "apprentice", "trainee", "fellow", "jrf", "srf",
    "research associate", "project associate", "recruitment", "vacancy", "vacancies",
    "walk-in", "walk in", "engagement", "advertisement", "advt", "scientist",
    "engineer", "young professional",
)
# Link texts that say nothing about the notice itself.
_GENERIC = {"view", "open", "download", "click here", "here", "pdf", "advertisement",
            "advertisement and application form", "application form", "details",
            "more", "read more", "link", "english", "hindi", "advertisement in hindi",
            "view more", "view details", "know more", "see more", "more details",
            "apply", "apply now", "apply online", "apply here", "corrigendum"}
# Links that are never notices: site navigation, social media, mail.
_SKIP_SCHEMES = ("mailto:", "tel:", "javascript:", "#")


class _LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[dict[str, str]] = []
        self._text: list[str] = []         # all text seen so far (for context)
        self._since: list[str] = []        # text since the previous link only
        self._href: Optional[str] = None
        self._anchor: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "nav", "header", "footer"):
            self._skip += 1
        elif tag == "a" and not self._skip:
            self._href = dict(attrs).get("href")
            self._anchor = []
        elif tag in ("td", "th", "li", "p", "div", "tr", "br"):
            self._text.append("\n")
            self._since.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "nav", "header", "footer") and self._skip:
            self._skip -= 1
        elif tag == "a" and self._href is not None:
            # Only text since the previous link belongs to this link. Without this,
            # the heading of notice 1 leaks into notice 2 (an "Annual Report"
            # link right after a JRF notice would look like a JRF notice).
            since = clean_whitespace("".join(self._since))[-400:]
            self.links.append({"href": self._href, "text": " ".join(self._anchor).strip(),
                               "before": since})
            self._href = None
            self._since = []

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._href is not None:
            self._anchor.append(data.strip())
            return
        self._text.append(data)
        self._since.append(data)


_META = re.compile(r"^(advt|advertisement no|due date|last date|closing date|date|s\.? ?no|sl\.? ?no)\b", re.I)


def _title_for(link: dict[str, str]) -> str:
    text = clean_whitespace(link["text"])
    if len(text) >= 8 and text.lower() not in _GENERIC:
        return text
    # Generic link text ("View"): the notice's name is the first real line of
    # text since the previous link, usually the heading above the table. Lines
    # holding a date, an advt number, a file size or a serial number are skipped.
    for line in link["before"].splitlines():
        line = line.strip()
        if (len(line) >= 15 and line.lower() not in _GENERIC and not _META.match(line)
                and not re.fullmatch(r"[\d\s./()KMB-]+", line)):
            return line
    return text or link["href"]


def parse_page(
    html: str, page_url: str, page_name: str, keywords: tuple[str, ...] = DEFAULT_KEYWORDS,
) -> list[dict[str, Any]]:
    collector = _LinkCollector()
    collector.feed(html)
    collector.close()
    page_host = urlparse(page_url).netloc
    seen: set[str] = set()
    notices: list[dict[str, Any]] = []
    for link in collector.links:
        href = (link["href"] or "").strip()
        if not href or href.lower().startswith(_SKIP_SCHEMES):
            continue
        url = urljoin(page_url, href)
        if url in seen or url.rstrip("/") == page_url.rstrip("/"):
            continue
        is_pdf = urlparse(url).path.lower().endswith(".pdf")
        title = _title_for(link)
        haystack = f"{title} {link['before']} {url}".lower()
        if not any(k in haystack for k in keywords):
            continue
        # A non-PDF link on another site is usually a logo or partner link.
        if not is_pdf and urlparse(url).netloc not in ("", page_host):
            continue
        seen.add(url)
        notices.append({
            "id": hashlib.sha256(url.encode()).hexdigest()[:16],
            "page_name": page_name, "page_url": page_url, "url": url,
            "title": title[:300], "context": link["before"], "is_pdf": is_pdf,
        })
    return notices


def fetch_page(
    page: dict[str, str], cache_dir: Optional[Path] = None,
    keywords: tuple[str, ...] = DEFAULT_KEYWORDS,
) -> list[dict[str, Any]]:
    """page: {"name": "DRDO vacancies", "url": "https://..."}"""
    html, _ = get_text(page["url"], cache_dir=cache_dir)
    return parse_page(html, page["url"], page["name"], keywords)


def pdf_text(url: str, max_pages: int = 15) -> str:
    """Download a notice PDF and return its text (first `max_pages` pages).
    Needs `pypdf`; returns "" if it is missing or the PDF is a scan with no text."""
    try:
        from io import BytesIO

        from pypdf import PdfReader
    except ImportError:
        return ""
    body = fetch_bytes(url, accept="application/pdf", max_bytes=15_000_000)
    reader = PdfReader(BytesIO(body))
    pages = reader.pages[:max_pages]
    return clean_whitespace("\n".join((p.extract_text() or "") for p in pages))