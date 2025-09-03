#!/usr/bin/env python3
"""
Fetch recent physics(-adjacent) papers from arXiv that contain a 'Future work'
(or similar) section, extracting abstract, introduction, and future-looking text
into JSONL. Queries categories one-by-one to avoid API boolean/query-length pitfalls.

"""

import argparse
import datetime as dt
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import feedparser
import requests
from bs4 import BeautifulSoup

ARXIV_API = "http://export.arxiv.org/api/query"
AR5IV_HTML = "https://ar5iv.org/html/{arxiv_id}"

# Be polite
ARXIV_API_DELAY_SEC = 3.0
AR5IV_DELAY_SEC = 0.5

USER_AGENT = "AI-Physicist-DataCollector/2.1 (contact: your-email@example.com)"

SPECIAL_CHAR_PATTERN = re.compile(r"[^\w\s.,;:!?()\[\]{}'\"-]")
SPECIAL_CHAR_LIMIT = 100

# Category sets
CORE_PHYS = [
    "physics.acc-ph","physics.ao-ph","physics.app-ph","physics.atom-ph",
    "physics.bio-ph","physics.chem-ph","physics.class-ph","physics.comp-ph",
    "physics.data-an","physics.ed-ph","physics.flu-dyn","physics.gen-ph",
    "physics.geo-ph","physics.hist-ph","physics.ins-det","physics.med-ph",
    "physics.optics","physics.plasm-ph","physics.pop-ph","physics.soc-ph",
    "physics.space-ph","quant-ph",
]
ADJ_HEP = ["hep-ph","hep-ex","hep-th"]
ADJ_CONDMAT = [
    "cond-mat.dis-nn","cond-mat.mes-hall","cond-mat.mtrl-sci","cond-mat.other",
    "cond-mat.quant-gas","cond-mat.soft","cond-mat.stat-mech","cond-mat.str-el",
    "cond-mat.supr-con",
]
ADJ_ASTRO = [
    "astro-ph.CO","astro-ph.EP","astro-ph.GA","astro-ph.HE","astro-ph.IM",
    "astro-ph.SR",
]
ADJ_OTHER = ["gr-qc","math-ph","nucl-ex","nucl-th"]

CATEGORY_SETS = {
    "core": CORE_PHYS,
    "hep": ADJ_HEP,
    "condmat": ADJ_CONDMAT,
    "astro": ADJ_ASTRO,
    "other": ADJ_OTHER,
    "all": CORE_PHYS + ADJ_HEP + ADJ_CONDMAT + ADJ_ASTRO + ADJ_OTHER,
}

ACCEPTED_PAT = re.compile(
    r"\b(accepted(?:\s+for\s+publication)?|to appear|in press|accepted at|accepted in|appearing in|published in)\b",
    re.I,
)

FUTURE_HEADINGS = [
    "future work","future direction","future directions",
    "outlook","summary and outlook","conclusions and outlook","discussion and outlook",
    "prospects","future prospects",
    "open questions","open problems",
    "perspectives","limitations and future work","roadmap",
]
INTRO_HEADINGS = ["introduction","background","overview","preliminaries"]
CONCLUSIONISH_HEADINGS = [
    "conclusion","conclusions","concluding remarks",
    "discussion","summary","summary and conclusions","closing remarks",
]
FUTURE_CUES_IN_CONTENT = [
    "future work","future experiment","open question","remain open","open problem",
    "future direction","will explore","to be explored","further work",
    "follow-up","next step","roadmap","in subsequent work","in a future study"
]
FILTER_WORDS = []#["Fig.","Figure","Table"]

HEAD_TAG_PATTERN = re.compile(r"^h[1-6]$", re.IGNORECASE)


def retry_get(session: requests.Session, url: str, *, max_tries=4, delay=1.0, **kwargs) -> requests.Response:
    last_exc = None
    for attempt in range(max_tries):
        try:
            resp = session.get(url, timeout=30, **kwargs)
            # Retry on 5xx and 429
            if resp.status_code >= 500 or resp.status_code == 429:
                raise requests.HTTPError(f"Server/rate error: {resp.status_code}")
            return resp
        except Exception as e:
            last_exc = e
            # Honor Retry-After if available
            retry_after = None
            if isinstance(e, requests.HTTPError) and hasattr(e, "response") and e.response is not None:
                retry_after = e.response.headers.get("Retry-After")
            if retry_after:
                try:
                    sleep_for = float(retry_after)
                except Exception:
                    sleep_for = delay * (2 ** attempt)
            else:
                sleep_for = delay * (2 ** attempt)
            logging.warning(f"GET failed ({attempt+1}/{max_tries}) for {url}: {e}. Retrying in {sleep_for:.1f}s")
            time.sleep(sleep_for)
    raise last_exc


def parse_arxiv_datetime(s: Optional[str]) -> Optional[dt.datetime]:
    if not s:
        return None
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except Exception:
        return None


def is_recent(entry, since_days: int, by: str) -> bool:
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=since_days)
    if by == "updated":
        d = parse_arxiv_datetime(entry.get("updated")) or parse_arxiv_datetime(entry.get("published"))
    else:
        d = parse_arxiv_datetime(entry.get("published")) or parse_arxiv_datetime(entry.get("updated"))
    return bool(d and d >= cutoff)


def is_physics_primary(entry) -> bool:
    prim = entry.get("arxiv_primary_category", {})
    term = prim.get("term", "") if isinstance(prim, dict) else ""
    return (
        term.startswith("physics.")
        or term in {"quant-ph","hep-ph","hep-ex","hep-th","gr-qc","math-ph","nucl-ex","nucl-th"}
        or term.startswith("cond-mat.")
        or term.startswith("astro-ph.")
    )

def has_quality(entry, mode: str) -> bool:
    jr = (entry.get("arxiv_journal_ref", "") or "").strip()
    doi = (entry.get("arxiv_doi", "") or "").strip()
    comments = (entry.get("arxiv_comment") or entry.get("arxiv_comments") or "") or ""
    comments_ok = bool(ACCEPTED_PAT.search(comments))
    entry['comments'] = comments.strip() or ""
    
    if mode == "journal":
        return bool(jr)
    elif mode == "journal_or_doi":
        return bool(jr or doi)
    elif mode == "comments":
        return bool(jr or doi or comments_ok)
    else:
        entry['comments'] = "Low quality"
        return True
        #return False

def get_arxiv_id(entry) -> str:
    raw_id = entry.get("id", "")
    m = re.search(r"arxiv\.org/(abs|pdf)/([0-9]+\.[0-9]+)(v[0-9]+)?", raw_id)
    if m:
        return m.group(2)
    return raw_id.rsplit("/", 1)[-1]


def collect_section_text_from_heading(h) -> str:
    title = h.get_text(separator=" ", strip=True)
    norm = title.strip().lower()
    # climb to enclosing <section> if present
    section = None
    parent = h
    while parent is not None:
        if getattr(parent, "name", None) == "section":
            section = parent
            break
        parent = parent.parent
    if section is None:
        level = int(re.sub(r"[^\d]", "", h.name) or "6")
        texts = []
        for sib in h.next_siblings:
            if getattr(sib, "name", None) and HEAD_TAG_PATTERN.match(sib.name):
                nxt_level = int(re.sub(r"[^\d]", "", sib.name) or "6")
                if nxt_level <= level:
                    break
            if hasattr(sib, "get_text"):
                texts.append(sib.get_text(separator="\n", strip=True))
            elif isinstance(sib, str):
                texts.append(sib.strip())
        content = "\n".join(t for t in texts if t).strip()
    else:
        content = section.get_text(separator="\n", strip=True)
        if content.lower().startswith(norm):
            content = content[len(title):].strip()
    return content


def find_section_by_keywords(soup: BeautifulSoup, keywords: List[str]) -> Optional[Tuple[str, str]]:
    for h in soup.find_all(HEAD_TAG_PATTERN):
        title = h.get_text(separator=" ", strip=True)
        if any(k in title.lower() for k in keywords):
            content = collect_section_text_from_heading(h)
            return (title, content)
    return None


def find_future_section(soup: BeautifulSoup) -> Optional[Tuple[str, str]]:
    direct = find_section_by_keywords(soup, FUTURE_HEADINGS)
    if direct and direct[1] and len(direct[1].strip()) > 40:
        special_count = len(SPECIAL_CHAR_PATTERN.findall(direct[1]))
        if special_count > SPECIAL_CHAR_LIMIT:
            return None
        if any(w in direct[1] for w in FILTER_WORDS):
            return None
        body_low = direct[1].lower()
        if any(cue in body_low for cue in FUTURE_CUES_IN_CONTENT):
            return direct
    # Fallback: conclusion-ish + explicit cues
    for h in soup.find_all(HEAD_TAG_PATTERN):
        title = h.get_text(separator=" ", strip=True)
        if any(k in title.lower() for k in CONCLUSIONISH_HEADINGS):
            content = collect_section_text_from_heading(h)
            special_count = len(SPECIAL_CHAR_PATTERN.findall(content))
            if special_count > SPECIAL_CHAR_LIMIT:
                return None
            if any(w in content for w in FILTER_WORDS):
                return None
            body_low = content.lower()
            if any(cue in body_low for cue in FUTURE_CUES_IN_CONTENT) and len(content.strip()) > 40:
                return (title, content)
    return None


def fetch_arxiv_feed(session: requests.Session, category: str, start: int, max_results: int, sortBy="submittedDate", sortOrder="descending"):
    params = {
        "search_query": f"cat:{category}",
        "start": start,
        "max_results": max_results,
        "sortBy": sortBy,
        "sortOrder": sortOrder,
    }
    resp = retry_get(session, ARXIV_API, params=params, headers={"User-Agent": USER_AGENT})
    time.sleep(ARXIV_API_DELAY_SEC)
    feed = feedparser.parse(resp.text)
    # Surface parsing errors and API error messages
    if getattr(feed, "bozo", 0):
        logging.warning(f"Feed parse issue for {category}@{start}: {getattr(feed, 'bozo_exception', None)}")
    feed_title = feed.get("feed", {}).get("title", "")
    if "Error" in (feed_title or ""):
        logging.warning(f"arXiv API signaled error for {category}@{start}: {feed_title}")
    return feed


def ensure_dir(p: Optional[str]) -> Optional[Path]:
    if not p:
        return None
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_cached_html(cache_dir: Optional[Path], arxiv_id: str) -> Optional[str]:
    if not cache_dir:
        return None
    f = cache_dir / f"{arxiv_id}.html"
    if f.exists():
        try:
            return f.read_text(encoding="utf-8")
        except Exception:
            return None
    return None


def write_cached_html(cache_dir: Optional[Path], arxiv_id: str, text: str) -> None:
    if not cache_dir:
        return
    f = cache_dir / f"{arxiv_id}.html"
    try:
        tmp = f.with_suffix(".html.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(f)
    except Exception as e:
        logging.debug(f"Failed to write cache for {arxiv_id}: {e}")


def extract_intro_and_future_from_ar5iv(session: requests.Session, arxiv_id: str, cache_dir: Optional[Path]) -> Tuple[Optional[Tuple[str, str]], Optional[Tuple[str, str]]]:
    cached = read_cached_html(cache_dir, arxiv_id)
    if cached is None:
        url = AR5IV_HTML.format(arxiv_id=arxiv_id)
        resp = retry_get(session, url, headers={"User-Agent": USER_AGENT})
        time.sleep(AR5IV_DELAY_SEC)
        if resp.status_code != 200:
            raise RuntimeError(f"ar5iv {arxiv_id} -> {resp.status_code}")
        html = resp.text
        write_cached_html(cache_dir, arxiv_id, html)
    else:
        html = cached

    soup = BeautifulSoup(html, "html.parser")
    future = find_future_section(soup)
    intro = find_section_by_keywords(soup, INTRO_HEADINGS)
    return intro, future


def entry_to_record(entry, intro: Optional[Tuple[str, str]], future: Tuple[str, str]) -> Dict:
    arxiv_id = get_arxiv_id(entry)
    title = entry.get("title", "").replace("\n", " ").strip()
    abstract = entry.get("summary", "").strip()
    authors = [a.get("name", "").strip() for a in entry.get("authors", [])]
    journal_ref = entry.get("arxiv_journal_ref", "") or ""
    doi = entry.get("arxiv_doi", "") or ""
    published = entry.get("published", entry.get("updated"))
    updated = entry.get("updated", "")
    categories = [t.get("term") for t in entry.get("tags", []) if t.get("term")]
    pdf_url = ""
    for link in entry.get("links", []):
        if link.get("type") == "application/pdf":
            pdf_url = link.get("href")
            break
    arxiv_abs_url = entry.get("id", "")
    lq = bool(entry.get("comments", "") == "Low quality")

    rec = {
        "arxiv_id": arxiv_id,
        "title": title,
        "authors": authors,
        "journal_ref": journal_ref,
        "doi": doi,
        "lq": lq,
        "published": published,
        "updated": updated,
        "categories": categories,
        "arxiv_url": arxiv_abs_url,
        "pdf_url": pdf_url,
        "abstract": abstract,
        "introduction_section_title": intro[0] if intro else None,
        "introduction": intro[1] if intro else None,
        "future_work_section_title": future[0],
        "future_work": future[1],
    }
    return rec


def load_seen_from_outfile(outfile: str) -> Tuple[Set[str], int]:
    seen_ids: Set[str] = set()
    count = 0
    p = Path(outfile)
    if not p.exists():
        return seen_ids, 0
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                aid = obj.get("arxiv_id")
                if aid:
                    seen_ids.add(aid)
                    count += 1
            except Exception:
                continue
    return seen_ids, count


def load_state(state_path: Path) -> Dict:
    if not state_path.exists():
        return {"categories": {}}
    try:
        with state_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logging.warning(f"Failed to read state file {state_path}: {e}")
        return {"categories": {}}


def save_state_atomic(state_path: Path, state: Dict) -> None:
    try:
        tmp = state_path.with_suffix(state_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        tmp.replace(state_path)
    except Exception as e:
        logging.warning(f"Failed to save state {state_path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Fetch physics papers with future-looking sections from arXiv.")
    parser.add_argument("--max-papers", type=int, default=10)
    parser.add_argument("--since-days", type=int, default=365)
    parser.add_argument("--date-field", choices=["published","updated"], default="published")
    parser.add_argument("--outfile", type=str, default="future_work_papers.jsonl")
    parser.add_argument("--page-size", type=int, default=200, help="arXiv API page size per category page.")
    parser.add_argument("--max-pages-per-cat", type=int, default=1000000, help="Safety cap per category.")
    parser.add_argument("--quality", choices=["journal","journal_or_doi", "comments", "any"], default="any")
    parser.add_argument("--category_sets", type=str, default="all",
                        help="Comma-separated from {core,hep,condmat,astro,other,all}")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional directory to cache ar5iv HTML by arxiv_id.")
    parser.add_argument("--state-file", type=str, default=None, help="Optional path for pagination state JSON; defaults to outfile+'.state.json'.")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s: %(message)s")

    # Build category list
    cats: List[str] = []
    for s in [t.strip() for t in args.category_sets.split(",") if t.strip()]:
        if s not in CATEGORY_SETS:
            logging.warning(f"Unknown category set '{s}', skipping.")
            continue
        cats.extend(CATEGORY_SETS[s])
    # Dedupe, preserve order
    seen_c = set()
    categories = [c for c in cats if not (c in seen_c or seen_c.add(c))]
    if not categories:
        logging.error("No valid categories selected. Exiting.")
        sys.exit(1)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    cache_dir = ensure_dir(args.cache_dir)

    # Resume from existing outfile
    seen_ids, collected = load_seen_from_outfile(args.outfile)
    mode = "a" if collected > 0 else "w"
    logging.info(f"Starting with {collected} records already in {args.outfile} (mode={mode}).")
    out_f = open(args.outfile, mode, encoding="utf-8")

    # Load or init state
    state_path = Path(args.state_file) if args.state_file else Path(args.outfile).with_suffix(".state.json")
    state = load_state(state_path)
    if "categories" not in state:
        state["categories"] = {}

    logging.info(f"Querying arXiv per-category over {len(categories)} categories")
    logging.info(f"Target: {args.max_papers} papers with quality={args.quality} and future-looking section in last {args.since_days} days (by {args.date_field}).")
    lqctr=0
    nppctr=0
    try:
        for category in categories:
            if collected >= args.max_papers:
                break

            cat_state = state["categories"].get(category, {"start": 0, "page": 0, "old_pages_in_row": 0})
            start = int(cat_state.get("start", 0))
            page = int(cat_state.get("page", 0))
            old_pages_in_row = int(cat_state.get("old_pages_in_row", 0))

            logging.info(f"[{category}] Resuming at start={start}, page={page}, old_pages_in_row={old_pages_in_row}")

            while collected < args.max_papers and page < args.max_pages_per_cat:
                try:
                    feed = fetch_arxiv_feed(session, category, start, args.page_size)
                except Exception as e:
                    logging.warning(f"[{category}] Failed to fetch feed at start={start}: {e}")
                    # Save state and continue to next page later
                    break

                entries = feed.get("entries", [])
                total_str = feed.get("feed", {}).get("opensearch_totalresults")
                if total_str:
                    try:
                        total = int(total_str)
                        if start >= total:
                            logging.info(f"[{category}] Reached totalresults={total}. Stopping category.")
                            break
                    except Exception:
                        pass

                if not entries:
                    logging.info(f"[{category}] No entries at start={start}. Stopping category.")
                    break

                page_has_recent = False

                for entry in entries:
                    if collected >= args.max_papers:
                        break
                    if is_recent(entry, args.since_days, args.date_field):
                        page_has_recent = True
                    else:
                        continue
                    if not is_physics_primary(entry):
                        nppctr+=1
                        print(f"Skipping non-physics-primary {nppctr}")
                        continue
                    if not has_quality(entry, args.quality):
                        lqctr+=1
                        print(f"Skipping low quality {lqctr}")
                        continue

                    arxiv_id = get_arxiv_id(entry)
                    if arxiv_id in seen_ids:
                        continue

                    try:
                        intro, future = extract_intro_and_future_from_ar5iv(session, arxiv_id, cache_dir)
                    except Exception as e:
                        logging.debug(f"ar5iv parse failed for {arxiv_id}: {e}")
                        continue

                    if intro and intro[1]:
                        special_count = len(SPECIAL_CHAR_PATTERN.findall(intro[1]))
                        if special_count > SPECIAL_CHAR_LIMIT:
                            continue

                    if not future or not future[1] or len(future[1].strip()) < 40:
                        continue

                    rec = entry_to_record(entry, intro, future)
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    seen_ids.add(arxiv_id)
                    collected += 1
                    logging.info(f"Collected {collected}/{args.max_papers}: {arxiv_id} | {rec['title'][:80]}")

                # Early-stop if pages are all old (2 consecutive old-only pages)
                if page_has_recent:
                    old_pages_in_row = 0
                else:
                    old_pages_in_row += 1
                    logging.info(f"[{category}] Page at start={start} had no recent entries ({old_pages_in_row} old pages in a row).")
                    if old_pages_in_row >= 2:
                        logging.info(f"[{category}] Stopping due to recency early-stop.")
                        # Update state before breaking
                        page += 1
                        start += args.page_size
                        state["categories"][category] = {"start": start, "page": page, "old_pages_in_row": old_pages_in_row}
                        save_state_atomic(state_path, state)
                        break

                # Advance pagination and persist state after each page
                page += 1
                start += args.page_size
                state["categories"][category] = {"start": start, "page": page, "old_pages_in_row": old_pages_in_row}
                save_state_atomic(state_path, state)

    finally:
        try:
            out_f.close()
        except Exception:
            pass
        # Final state save
        save_state_atomic(state_path, state)

    logging.info(f"Done. Wrote {collected} records to {args.outfile}. State saved to {state_path}")


if __name__ == "__main__":
    main()
