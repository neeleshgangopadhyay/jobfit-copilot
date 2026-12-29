"""Small text helpers shared by every source adapter.

Each portal sends text differently: Greenhouse sends HTML that is itself
HTML-escaped, Adzuna sends a truncated plain snippet, scrapers send markdown.
Cleaning it once here means the fit model and scam detector always see the
same kind of text, which matters: a model trained on clean text scores
"&lt;li&gt;Python&lt;/li&gt;" differently from "Python".
"""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_BLOCK_TAGS = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "tr", "section"}


class _TextExtractor(HTMLParser):
    """Keeps text, turns block tags into line breaks, drops scripts and styles."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
            if tag == "li":
                self.parts.append("- ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    """HTML (possibly entity-escaped, as Greenhouse sends it) -> readable plain text."""
    if not raw:
        return ""
    # Greenhouse's `content` is escaped HTML: "&lt;p&gt;Hello&lt;/p&gt;".
    # Some boards (Razorpay's) escape it TWICE ("&amp;lt;p&amp;gt;"): one
    # unescape left "<span style=...>" as text, and "span" and "style" ended up
    # among the scam model's top words (found on Day 5). So unescape until no
    # escaped tag is left, at most 3 times.
    text = raw
    for _ in range(3):
        if not re.search(r"&(amp;)*(lt|gt);", text):
            break
        text = html.unescape(text)
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    return clean_whitespace("".join(parser.parts))


def clean_whitespace(text: str) -> str:
    """Collapse runs of spaces, keep at most one blank line between paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_REMOTE_RE = re.compile(r"\b(remote|work from home|wfh|anywhere)\b", re.IGNORECASE)


def looks_remote(*texts: str) -> bool:
    """Cheap remote check on title/location. Deliberately not run on the full
    description: "our remote-first culture" in a description of an on-site
    role would give a false positive."""
    return any(_REMOTE_RE.search(t or "") for t in texts)


_INTERN_RE = re.compile(r"\b(intern|internship|trainee|apprentice)\b", re.IGNORECASE)


def guess_job_type(title: str, portal_value: str = "") -> str:
    """Map a portal's own value (or the title) onto our small set of job types.

    The title wins for internships: portals often file internships as
    "full_time" because the internship itself is full-time.
    """
    if _INTERN_RE.search(title or ""):
        return "internship"
    value = (portal_value or "").strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "full_time": "full_time", "fulltime": "full_time", "permanent": "full_time",
        "part_time": "part_time", "parttime": "part_time",
        "contract": "contract", "temporary": "contract", "freelance": "contract",
        "internship": "internship",
    }
    return mapping.get(value, "unknown")