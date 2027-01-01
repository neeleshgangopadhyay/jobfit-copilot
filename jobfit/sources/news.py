"""Off-campus hiring news sites (Freshershunt, Jobcode): big companies' fresher
and intern openings, posted daily, each pointing to the company's own page.

Such a site is a copy, not the source, and full of ads and social links. So:
  - robots.txt is read first and obeyed (Freshershunt disallows /feed/, so
    we read the category page and the posts, which it allows);
  - category pages are read newest first, page 1, 2, 3 ... up to `max_pages`
    (default 100, see PAGING). The first run BACKFILLS: it walks back until
    posts are older than `max_age_days` (old drives are closed anyway) or the
    pages end, fetching at most `backfill_posts` posts per run (a long
    backfill simply continues at the next run). After that, daily runs stop at the first
    page that holds a post already stored and fetch at most `max_posts`;
  - a pause before every request, so a backfill is slow on purpose;
  - each post's publication date (WordPress article:published_time) is kept
    as posted_at, so the ranking knows how recent it is;
  - the post's link to the company's own page (an external page that is not
    social media, an app store, a link shortener or the news site itself) is
    stored as the job's link, so you apply on the company's site. A post
    without such a link is still kept, with the post as its link and
    raw["official_link"] = False, and the dashboard marks it as third-party
    only (a "drive" with no company link is a common scam pattern);
  - the post's own fields ("Company", "Role", "Location", "Last date"...) are
    read from its text; the post stays linked as "via" for reference.
"""
from __future__ import annotations

import re
import time
import urllib.robotparser
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urljoin, urlparse

from ..core.normalise import clean_whitespace, guess_job_type, looks_remote
from ..core.schema import Job
from .http import USER_AGENT, FetchError, get_text

NOT_OFFICIAL = re.compile(
    r"(^|\.)(telegram\.me|t\.me|telegram\.org|whatsapp\.com|wa\.me|chat\.whatsapp\.com|instagram\.com|"
    r"twitter\.com|x\.com|facebook\.com|fb\.com|youtube\.com|youtu\.be|linkedin\.com|play\.google\.com|"
    r"apps\.apple\.com|googletagmanager\.com|google-analytics\.com|doubleclick\.net|googlesyndication\.com|"
    r"bit\.ly|tinyurl\.com|t\.ly|cutt\.ly|rb\.gy|shorturl\.at|ambitionbox\.com|glassdoor\.[a-z.]+|"
    r"wordpress\.org|gravatar\.com|w\.org|pinterest\.com|reddit\.com|discord\.gg|amzn\.to)$", re.I)
APPLY_WORDS = re.compile(r"apply|official|job page|career|registration|register|application", re.I)
LABELS = ("Company", "Company Name", "Role", "Job Role", "Job Title", "Location", "Job Location",
          "Experience", "Salary", "Stipend", "Last date", "Last Date to Apply", "Degree and batch",
          "Qualification", "Educational Qualification", "Eligibility", "Batch", "Job type")


class _Page(HTMLParser):
    """Links (with anchor text), the h1/h2 titles, and the text of <article>."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, str, bool]] = []      # href, anchor text, inside a heading
        self.article_links: list[tuple[str, str, bool]] = []
        self.h1: list[str] = []
        self.title: list[str] = []
        self.article: list[str] = []
        self.body: list[str] = []
        self._in_title = False
        self._a: Optional[str] = None
        self._atext: list[str] = []
        self._heading = 0
        self._in_h1 = False
        self._article = 0
        self._skip = 0
        self.published: Optional[str] = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and (a.get("property") or a.get("itemprop") or a.get("name")) in (
                "article:published_time", "datePublished", "og:published_time"):
            self.published = self.published or a.get("content")
        elif tag == "time" and a.get("datetime") and self._article:
            self.published = self.published or a.get("datetime")
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "a":
            self._a, self._atext = dict(attrs).get("href"), []
        elif tag in ("h1", "h2", "h3"):
            self._heading += 1
            self._in_h1 = tag == "h1"
        elif tag == "article":
            self._article += 1
        if tag in ("p", "li", "tr", "br", "div", "h1", "h2", "h3", "h4", "td"):
            self.body.append("\n")
            if self._article:
                self.article.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag == "a" and self._a is not None:
            link = (self._a, clean_whitespace(" ".join(self._atext)), self._heading > 0)
            self.links.append(link)
            if self._article:
                self.article_links.append(link)
            self._a = None
        elif tag in ("h1", "h2", "h3") and self._heading:
            self._heading -= 1
            self._in_h1 = False
        elif tag == "article" and self._article:
            self._article -= 1

    def handle_data(self, data):
        if self._in_title:
            self.title.append(data)
        if self._skip:
            return
        self.body.append(data)
        if self._a is not None:
            self._atext.append(data)
        if self._in_h1:
            self.h1.append(data)
        if self._article:
            self.article.append(data)


def _parse(html: str) -> _Page:
    p = _Page()
    p.feed(html)
    p.close()
    return p


def post_links(html: str, list_url: str) -> list[str]:
    """Posts on a category page: same-site links inside headings, in order."""
    host = urlparse(list_url).netloc
    out = []
    for href, _, in_heading in _parse(html).links:
        url = urljoin(list_url, href or "")
        u = urlparse(url)
        if (in_heading and u.netloc == host and u.path.strip("/")
                and not re.search(r"/(page|category|tag|author)/", u.path) and url not in out):
            out.append(url.split("#")[0])
    return out


def official_link(links: list[tuple[str, str, bool]], site_host: str) -> Optional[str]:
    """The company's own page: an external http(s) link that is not social,
    an app store, a shortener or the news site. Links whose text says
    apply/official/career come first."""
    candidates = []
    for href, text, _ in links:
        u = urlparse(href or "")
        host = u.netloc.lower().removeprefix("www.")
        if u.scheme not in ("http", "https") or not host:
            continue
        if host == site_host.removeprefix("www.") or host.endswith("." + site_host.removeprefix("www.")):
            continue
        if NOT_OFFICIAL.search(host):
            continue
        candidates.append((0 if APPLY_WORDS.search(text) else 1, href))
    return min(candidates)[1] if candidates else None


def fields(text: str) -> dict[str, str]:
    """'Company: MetLife' / 'Role  Software Engineer I' style lines."""
    out = {}
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for i, line in enumerate(lines):
        for label in LABELS:
            m = re.match(rf"{re.escape(label)}\s*[:\-–]\s*(.+)$", line, re.I)
            if m:
                out.setdefault(label.lower(), m.group(1).strip())
            elif line.lower() == label.lower() and i + 1 < len(lines):
                out.setdefault(label.lower(), lines[i + 1])            # label and value in two cells
    return out


# The news site's own furniture inside a post: where the post ends (related
# posts, share buttons...), and lines that are about the site, not the job.
_POST_END = re.compile(r"^(related (?:posts?|jobs?)|also read|you may also like|latest (?:jobs|posts|updates)|"
                       r"more (?:jobs|off campus|drives)|share (?:this|on)|disclaimer|leave a (?:reply|comment)|"
                       r"about the author|tags?\s*:|post navigation|previous post|next post)\b", re.I)
# (?<![a-z]) and not \b before the month: bylines come glued, "2026December 19, 2026 by Mahant"
_SITE_LINE = re.compile(r"((?<![a-z])(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}, \d{4}\s+by\b|"
                        r"\bjoin (?:our|us|the)\b|\btelegram\b|\bwhatsapp\b|\binstagram\b|\bfollow us\b|"
                        r"\bsubscribe\b|\bdownload (?:our|the) app\b|^click here\b|^apply now\.?$|"
                        r"\b\d[\d,]*\s+views\b|\bsee all (?:live )?(?:off[- ]campus )?drives\b|"
                        r"\bour free tools\b|^table of contents$|^(?:toggle|share|tweet|pin)$)", re.I)
# The news site's own note that a drive is over ("This drive has closed —
# applications are no longer accepted"). Such drives are hidden like drives
# whose last date has passed.
# Wording seen on real posts (graded 1 Jan 2027): "Honeywell Internship 2027 is
# closed", "now show 'This job is no longer available'", "Baxter has since
# removed the listing", "Zebra has taken the listing down", "were closed by
# 30 December 2026", and "Gurgaon, Bangalore — Closed" in the location.
# Not matched on purpose: "The SDE I Intern listings for 2027 graduates have
# closed" (that Amazon post has other roles still open).
_CLOSED = re.compile(r"\bthis (?:drive|job|opening|internship|hiring) (?:has|is) (?:now )?(?:been )?closed\b|"
                     r"\bapplications? (?:are|is) no longer (?:being )?accepted\b|"
                     r"\bno longer accepting applications\b|"
                     r"\b(?:registrations?|applications?) (?:are |is |has |have )?(?:now )?closed\b|"
                     r"\b(?:internships?|drives?|apprenticeships?|recruitment|hiring|jobs?|openings?|programm?e?s?|"
                     r"roles?|requisitions?)(?: 20\d\d)? (?:is|are|was|were|has been|have been) (?:now )?closed\b|"
                     r"\bno longer available\b|\b(?:was|were) closed by\b|"
                     r"\b(?:has|have) (?:since )?(?:removed|taken down) the (?:\w+ ){0,2}(?:listings?|pages?|jobs?)\b|"
                     r"\btaken the listing down\b|[—–]\s*closed\b", re.I)


def post_closed(text: str) -> bool:
    """True when the post itself says the drive is over."""
    return bool(_CLOSED.search(text or ""))


def clean_post_text(text: str, title: str = "") -> str:
    """The job part of a news post: stops at "Related posts"/"Share this"...,
    drops bylines ("December 31, 2026 by Mahant"), channel invitations and
    the post's title repeated. Also used on posts stored before this existed."""
    t = re.sub(r"\s+", " ", title or "").strip().lower()
    out = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if _POST_END.match(s):
            break
        low = re.sub(r"\s+", " ", s).lower()
        if _SITE_LINE.search(s) or _CLOSED.search(s) or (t and (low == t or low.startswith(t[:60]) and len(low) <= len(t) + 20)):
            continue
        out.append(s)
    return "\n".join(out)


_TITLE_SPLIT = re.compile(r"\s+(?:off campus drive|off-campus drive|internship|virtual drive|walk[- ]in drive|"
                          r"hiring|careers|recruitment|freshers? drive)\b", re.I)


def published_date(value: Optional[str]) -> Optional[str]:
    """'2026-12-29T10:15:00+05:30' -> '2026-12-29' (None if not a date)."""
    m = re.match(r"(\d{4}-\d{2}-\d{2})", (value or "").strip())
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1)).isoformat()
    except ValueError:
        return None


def parse_post(html: str, post_url: str, site: str) -> Job:
    page = _parse(html)
    # links inside the post itself first: sidebars and footers carry other links
    link = official_link(page.article_links or page.links, urlparse(post_url).netloc.lower())
    # No company link in the post: still kept (you asked to see every drive),
    # but its link is the post itself and it is marked as third-party only.
    official = link is not None
    link = link or post_url
    title = (clean_whitespace(" ".join(page.h1)) or clean_whitespace(" ".join(page.title)).split(" - ")[0]
             or post_url)
    raw_text = "".join(page.article) or "".join(page.body)
    text = "\n".join(l.strip() for l in raw_text.splitlines() if l.strip())
    f = fields(text)
    parts = [p.strip() for p in title.split("|")]
    company = f.get("company") or f.get("company name") or _TITLE_SPLIT.split(parts[0])[0].strip()
    role = (f.get("role") or f.get("job role") or f.get("job title")
            or (parts[1] if len(parts) > 1 else parts[0]))
    location = f.get("location") or f.get("job location") or (parts[2] if len(parts) > 2 else "India")
    # "India — Apply Now": a call to action glued to the value in some posts
    location = re.split(r"\s+[—–|-]\s*(?:apply|click|register)\b", location, flags=re.I)[0].strip() or "India"
    if "india" not in location.lower():
        location = f"{location}, India"
    return Job(
        source=f"news:{site.lower()}",
        source_id=post_url,
        title=clean_whitespace(role)[:200],
        company=clean_whitespace(company)[:120],
        url=link,
        description=clean_post_text(text, title)[:8000],
        location=location,
        is_remote=looks_remote(role, location),
        job_type=guess_job_type(f"{role} {title}"),
        posted_at=published_date(page.published),
        raw={"via": post_url, "news_site": site, "post_title": title, "official_link": official,
             "closed": post_closed(text),
             **{k: v for k, v in f.items() if k in ("experience", "salary", "last date",
                                                      "degree and batch", "qualification", "job type")},
             **({"qualification": f.get("educational qualification") or f["eligibility"]}
                if "qualification" not in f and ("educational qualification" in f or "eligibility" in f)
                else {}),
             **({"salary": f["stipend"]} if "salary" not in f and "stipend" in f else {})},
    )


def robots_allows(root: str, paths: list[str], cache_dir: Optional[Path], get=get_text) -> bool:
    rp = urllib.robotparser.RobotFileParser()
    try:
        text, _ = get(urljoin(root, "/robots.txt"), cache_dir=cache_dir, ttl_hours=24)
    except FetchError:
        return True                    # no robots.txt: nothing is disallowed
    rp.parse(text.splitlines())
    return all(rp.can_fetch(USER_AGENT, p) for p in paths)


# Category pages that moved. Freshershunt's /off-campus-drive/ shows the newest
# posts on every ".../page/N/" (checked 1 Jan 2027: page 2 = page 1); its real
# archive, with working pages, is /off-campus-drive-jobs/.
MOVED = {"https://freshershunt.in/off-campus-drive/": "https://freshershunt.in/off-campus-drive-jobs/"}


def list_urls(site: dict) -> list[str]:
    """A site has one category page ("list_url") or several ("list_urls"),
    e.g. Jobcode's internships and fresher-jobs categories."""
    return [MOVED.get(u, u) for u in (site.get("list_urls") or [site["list_url"]])]


def page_url(list_url: str, n: int) -> str:
    """WordPress paging: page 1 is the category page, page n is .../page/n/."""
    return list_url if n <= 1 else f"{list_url.rstrip('/')}/page/{n}/"


def next_page(html: str, current: str, n: int) -> Optional[str]:
    """The site's own link to page n + 1 ("Older posts", "Next", "2 3 ..."),
    so paging follows the site instead of guessing its addresses."""
    host = urlparse(current).netloc
    want = re.compile(rf"/page/{n + 1}/?$")
    for href, _, _ in _parse(html).links:
        url = urljoin(current, href or "")
        u = urlparse(url)
        if u.netloc == host and want.search(u.path):
            return url.split("#")[0]
    return None


OLD_IN_A_ROW = 3        # posts older than max_age_days in a row before a category is "done"
# Defaults for a site entry that does not set them (sources.json written before paging existed).
PAGING = {"max_pages": 100, "max_age_days": 90, "backfill_posts": 200, "max_posts": 40}


def fetch_site(site: dict, known: set[str], cache_dir: Optional[Path] = None, delay: float = 2.0,
               get=get_text, progress: Optional[Callable[[str], None]] = None,
               state: Optional[dict] = None, today: Optional[date] = None) -> list[Job]:
    """site: {"name": "Freshershunt", "list_url": ".../off-campus-drive/" (or
    "list_urls": [...]), "max_pages": 100, "max_age_days": 90, "max_posts": 15,
    "backfill_posts": 200}. `known` = post URLs already stored (never fetched
    again). `state` remembers per site whether the backfill is finished
    (state["backfilled"][name] = date); the caller keeps it between runs.
    Each category (list page) is paged and fetched on its own, newest first."""
    name = site["name"]
    state = state if state is not None else {}
    done = state.setdefault("backfilled", {})
    lists = list_urls(site)
    # a backfill counts only for the list pages it walked (a moved page starts again)
    backfilled = isinstance(done.get(name), dict) and done[name].get("lists") == lists
    opt = {k: int(site.get(k, v)) for k, v in PAGING.items()}
    max_pages = max(1, opt["max_pages"])
    max_age = opt["max_age_days"]
    cap = opt["max_posts"] if backfilled else opt["backfill_posts"]
    oldest = (today or date.today()) - timedelta(days=max_age)
    finished = True             # every category reached its last page, its page limit or old posts
    pages_read = dropped_old = 0
    repeats: list[str] = []
    jobs: list[Job] = []
    for list_url in lists:
        if not robots_allows(list_url, [list_url], cache_dir, get):
            raise FetchError(f"robots.txt of {urlparse(list_url).netloc} disallows {list_url}")
        # 1. page through the category, newest first, collecting posts not seen before
        queue: list[str] = []
        capped = False
        url, previous = list_url, None
        for n in range(1, max_pages + 1):
            if n > 1 and not robots_allows(list_url, [url], cache_dir, get):
                break
            if pages_read and delay:
                time.sleep(delay)
            try:
                html, _ = get(url, cache_dir=cache_dir, ttl_hours=6)
            except FetchError:
                if n == 1:
                    raise
                break                                   # past the last page (404)
            pages_read += 1
            links = post_links(html, list_url)
            if not links:
                break
            if links == previous:                       # the "next" page showed the same posts
                repeats.append(list_url)
                break
            previous = links
            new = [u for u in links if u not in known and u not in queue
                   and not any(u == j.source_id for j in jobs)]
            queue += new
            if backfilled and any(u in known for u in links):
                break                                   # daily run: reached what we already have
            if len(queue) >= cap:
                capped = True                           # more to read at the next run
                break
            url = next_page(html, url, n) or page_url(list_url, n + 1)
        # 2. fetch the posts, newest first; stop the category at old posts
        old_in_a_row, reached_old = 0, False
        for url in queue[:cap]:
            if not robots_allows(list_url, [url], cache_dir, get):
                continue
            if delay:
                time.sleep(delay)
            try:
                page, _ = get(url, cache_dir=cache_dir, ttl_hours=72)
            except FetchError:
                continue
            job = parse_post(page, url, name)
            if job.posted_at and date.fromisoformat(job.posted_at) < oldest:
                dropped_old += 1                        # an old drive: closed long ago
                old_in_a_row += 1
                if old_in_a_row >= OLD_IN_A_ROW:
                    reached_old = True                  # newest first: the rest is older still
                    break
                continue
            old_in_a_row = 0
            jobs.append(job)
        if capped and not reached_old:
            finished = False
    if not backfilled and finished:
        done[name] = {"date": (today or date.today()).isoformat(), "lists": lists}
    if progress:
        direct = sum(j.raw["official_link"] for j in jobs)
        progress(f"news:{name.lower()} {pages_read} list pages, {len(jobs)} new drives, "
                 f"{direct} with the company's own link"
                 + (f", {len(jobs) - direct} with only the news post" if len(jobs) > direct else "")
                 + (f", {dropped_old} older than {max_age} days skipped" if dropped_old else "")
                 + ("" if backfilled else (" (backfill finished)" if finished
                                          else " (backfill continues at the next collect)"))
                 + "".join(f"; WARNING: {u} shows the same posts on page 2, so its older pages "
                           "cannot be read at that address" for u in repeats))
    return jobs


def fetch(sites: list[dict], known: set[str], cache_dir: Optional[Path] = None, delay: float = 2.0,
          progress: Optional[Callable[[str], None]] = None, state: Optional[dict] = None) -> list[Job]:
    jobs, errors = [], []
    for s in sites:
        try:
            jobs.extend(fetch_site(s, known, cache_dir, delay, progress=progress, state=state))
        except FetchError as exc:
            errors.append(f"{s.get('name')}: {exc}")
            if progress:
                progress(f"news:{s.get('name', '?').lower()} failed: {exc}")
    if errors and len(errors) == len(sites):
        raise FetchError("; ".join(errors)[:300])
    return jobs