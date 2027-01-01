"""Why are no news jobs showing? Checks each step and says where it stops.

    python -m jobfit.sources.news_check

Read-only: it changes nothing in sources.json or the database. It reads the
news site the same polite way collect does (robots.txt first, a pause before
each post, the same cache in data/cache/news), and looks at only 3 posts.
"""
from __future__ import annotations

import json
import time
from urllib.parse import urlparse

from .. import config
from ..core.db import Database
from ..ml.ranker.features import is_technical
from . import news
from .http import FetchError, get_text


def say(ok: bool | None, text: str) -> None:
    print({True: "[ok]  ", False: "[STOP]", None: "[info]"}[ok], text)


def main() -> None:
    path = config.CONFIG_DIR / "sources.json"
    src = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    nw = src.get("news", {})
    if not nw.get("enabled"):
        say(False, f"news is OFF in {path}. Turn it on: dashboard -> Setup -> step 4 -> 'Off-campus news'.")
        return
    sites = nw.get("sites", [])
    say(True, f"news is on in sources.json, sites: {[s.get('name') for s in sites]}")

    cache = config.CACHE_DIR / "news"
    for site in sites:
        posts: list[str] = []
        for url in news.list_urls(site):
            print(f"\n--- {site['name']}: {url}")
            if not news.robots_allows(url, [url], cache):
                say(False, "robots.txt disallows this page, so collect skips it")
                continue
            say(True, "robots.txt allows it")
            try:
                html, cached = get_text(url, cache_dir=cache, ttl_hours=6)
            except FetchError as exc:
                say(False, f"could not download the list page: {exc}")
                continue
            say(True, f"list page downloaded ({len(html):,} characters{', from cache' if cached else ''})")
            found = news.post_links(html, url)
            if not found:
                heads = sum(1 for _, _, h in news._parse(html).links if h)
                say(False, f"found 0 posts on the list page ({heads} links inside headings). "
                           "The site's layout is not what the reader expects.")
            posts += [p for p in found if p not in posts]
        if not posts:
            continue
        say(True, f"{len(posts)} posts found on {site['name']}, first ones:")
        for p in posts[:5]:
            print("        ", p)
        for p in posts[:3]:
            time.sleep(2)
            try:
                page, _ = get_text(p, cache_dir=cache, ttl_hours=72)
            except FetchError as exc:
                say(False, f"{p}: {exc}")
                continue
            parsed = news._parse(page)
            job = news.parse_post(page, p, site["name"])
            print(f"\n   post: {p}")
            print(f"     links in the post body: {len(parsed.article_links)}, on the whole page: {len(parsed.links)}")
            if not job.raw["official_link"]:
                say(None, f"   kept with only the post link (no company link found): {job.title} | {job.company}")
                print("         external links in the post body:")
                host = urlparse(p).netloc
                for href, text, _ in (parsed.article_links or parsed.links):
                    h = urlparse(href or "").netloc
                    if h and h != host:
                        print(f"         {text.strip()[:40]!r:44} {href[:90]}")
            else:
                say(True, f"   kept: {job.title} | {job.company} | {job.location}")
                print(f"         apply link: {job.url}")
                print(f"         technical role? {is_technical(job.title)}")

    print("\n--- in your database")
    db = Database(config.DB_PATH)
    try:
        rows = db.conn.execute("SELECT title, company, location, first_seen FROM jobs "
                               "WHERE source LIKE 'news:%' ORDER BY first_seen DESC").fetchall()
    finally:
        db.close()
    if not rows:
        say(False, "0 news jobs stored. Run collect in Windows cmd: python -m jobfit.collect")
        return
    say(True, f"{len(rows)} news jobs stored")
    tech = sum(is_technical(r[0]) for r in rows)
    say(None, f"{tech} of them pass 'Only technical roles' (the Feed hides the rest unless you switch it off)")
    for r in rows[:15]:
        print(f"         {'tech ' if is_technical(r[0]) else 'other'}  {r[0][:50]:50} | {r[1][:25]:25} | {r[3][:10]}")


if __name__ == "__main__":
    main()