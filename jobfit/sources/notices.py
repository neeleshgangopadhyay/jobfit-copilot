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
numbers sit there, and `notice_fields()` reads them (DRDO's listing gives
Advertisement No, Published Date, Start Date and End Date for every notice).

Which links count as a notice: a PDF, OR a link with a date (dd/mm/yyyy) in the
text just before it, OR a link whose own text names an opening (internship,
JRF, apprentice, ...). On DRDO's real page this keeps the 12 vacancies and
drops menu links such as "View Archive", "Know More About Vacancies" and
"Schemes and Services", which merely contain the word "vacancies".

Fixes from the first run over 13 official pages (2026-12-29):
  - links with spaces (IIT Delhi: "uploads/Advt. No. E-II.05.2025.pdf") are
    percent-encoded, otherwise Python refuses them ("InvalidURL");
  - dates written with month names ("Dec 20, 2022", "23 March 2026") count,
    as on ISRO's opportunities table;
  - notices that are not openings (results, shortlists, admit cards,
    syllabi, ...) are skipped by title: IIT Delhi lists 200 of those;
  - a generic link ("Advertisement") whose only description is the
    "Advt. No. ... for engaging 01 Consultant ..." line uses that line.
"""
from __future__ import annotations

import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urljoin, urlparse, urlsplit, urlunsplit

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
            "apply", "apply now", "apply online", "apply here", "corrigendum",
            "to apply online", "click here to apply", "detailed advertisement",
            "to access the online application.", "advertisement (english)", "notice"}
# Titles that are about a selection already under way, not an opening to apply to.
_NOT_OPENING = re.compile(
    r"\b(results?|short-?list(ed|ing)?|not[- ]shortlisted|admit card|response sheets?|answer key|"
    r"syllabus|scheme of examination|exam(ination)? pattern|selection panel|cancell?ation|"
    r"not paid fee|travell?ing allowance|ta reimbursement|schedule of (tier|presentation|interview)|"
    r"provisionally)\b", re.I)
# Words that name a real opening. "vacancy"/"advertisement" are left out on
# purpose: menu links such as "Know More About Vacancies" contain them.
_STRONG = ("intern", "apprentice", "trainee", "fellow", "jrf", "srf", "research associate",
           "project associate", "recruitment", "walk-in", "walk in", "engagement",
           "scientist", "young professional")
_DATE = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE_DMY_WORD = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MON},?\s+(\d{{4}})\b", re.I)
_DATE_MDY_WORD = re.compile(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)


def find_date(text: str) -> str | None:
    """First date in `text` as ISO: 31/12/2026, 31.12.2026, 31 Dec 2026, Dec 31, 2026."""
    found = []
    for rx, order in ((_DATE, "dmy"), (_DATE_DMY_WORD, "dWy"), (_DATE_MDY_WORD, "Wdy")):
        m = rx.search(text or "")
        if not m:
            continue
        g = m.groups()
        if order == "dmy":
            d, mo, y = int(g[0]), int(g[1]), int(g[2])
        elif order == "dWy":
            d, mo, y = int(g[0]), _MONTHS[g[1][:3].lower()], int(g[2])
        else:
            mo, d, y = _MONTHS[g[0][:3].lower()], int(g[1]), int(g[2])
        iso = _iso(str(d), str(mo), str(y))
        if iso:
            found.append((m.start(), iso))
    return min(found)[1] if found else None


def safe_url(url: str) -> str:
    """Percent-encode spaces and other unsafe characters, keep what is already encoded."""
    parts = urlsplit(url)
    path = quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    query = quote(parts.query, safe="=&%/:?+,;@!$'()*-._~")
    return urlunsplit((parts.scheme, parts.netloc, path, query, parts.fragment))


# Links that are never notices: site navigation, social media, mail.
_SKIP_SCHEMES = ("mailto:", "tel:", "javascript:", "#")


_INDIAN_2LEVEL = (".gov.in", ".nic.in", ".ac.in", ".res.in", ".co.in", ".org.in", ".edu.in", ".ernet.in")


def site_of(host: str) -> str:
    """'careers.cdac.in' -> 'cdac.in'; 'recruit.barc.gov.in' -> 'barc.gov.in'.
    Official sites put vacancies on sub-sites (C-DAC on careers.cdac.in, BARC
    on recruit.barc.gov.in), so links to the same organisation's sub-sites count
    as the page's own; links to other organisations still do not."""
    host = (host or "").lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    keep = 3 if any(host.endswith(sfx) for sfx in _INDIAN_2LEVEL) else 2
    return ".".join(parts[-keep:])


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
            since = clean_whitespace("".join(self._since))[-1500:]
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
    lines = [l.strip() for l in link["before"].splitlines()]
    for line in lines:
        if (len(line) >= 15 and line.lower() not in _GENERIC and not _META.match(line)
                and not re.fullmatch(r"[\d\s./()KMB-]+", line)):
            return line
    # Only an "Advt. No. ... for engaging 01 Consultant ..." line: long enough to be a description.
    for line in lines:
        if len(line) >= 40 and _META.match(line):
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
        url = safe_url(urljoin(page_url, href))
        if url in seen or url.rstrip("/") == page_url.rstrip("/"):
            continue
        is_pdf = urlparse(url).path.lower().endswith(".pdf")
        title = _title_for(link)
        if _NOT_OPENING.search(title):
            continue   # a result / shortlist / admit card, not something to apply to
        haystack = f"{title} {link['before']} {url}".lower()
        if not any(k in haystack for k in keywords):
            continue
        own_text = clean_whitespace(link["text"]).lower()
        evidence = (is_pdf or find_date(link["before"])
                    or any(k in own_text for k in _STRONG))
        if not evidence:
            continue   # menu / navigation link that only mentions vacancies
        # A non-PDF link on another site is usually a logo or partner link.
        if not is_pdf and urlparse(url).netloc and site_of(urlparse(url).netloc) != site_of(page_host):
            continue
        seen.add(url)
        notices.append({
            "id": hashlib.sha256(url.encode()).hexdigest()[:16],
            "page_name": page_name, "page_url": page_url, "url": url,
            "title": title[:300], "context": link["before"], "is_pdf": is_pdf,
        })
    return notices


_FIELD_LABELS = {
    "advt_no": r"advertisement no\.?|advt\.? no\.?",
    "published": r"published date|published on|date of publication",
    "start_date": r"start date|opening date",
    "end_date": r"end date|last date|due date|closing date",
}


def _iso(day: str, month: str, year: str) -> str | None:
    try:
        from datetime import date
        return date(int(year), int(month), int(day)).isoformat()
    except ValueError:
        return None


def notice_fields(context: str) -> dict[str, str | None]:
    """Read 'End Date 31/12/2026'-style fields from the text before a link.
    Dates come back as ISO (2026-12-31) so they sort and count down."""
    out: dict[str, str | None] = {}
    for field, labels in _FIELD_LABELS.items():
        m = re.search(rf"(?:{labels})\s*:?\s*([^\n]*\n?[^\n]*)", context, re.I)
        value = m.group(1).strip() if m else ""
        if field == "advt_no":
            first = value.splitlines()[0].strip() if value else ""
            # an empty field is followed straight by the next label
            out[field] = first if first and not re.match(r"published|start|end", first, re.I) else None
        else:
            out[field] = find_date(value)
    return out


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