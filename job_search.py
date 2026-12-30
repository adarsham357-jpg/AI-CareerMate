import os
import re
import requests
import html
import time
from dotenv import load_dotenv
from urllib.parse import urlparse, urlunparse

load_dotenv()



try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


API_KEY = os.getenv("SEARCHAPI_API_KEY")
URL = "https://www.searchapi.io/api/v1/search"

EXCLUDED_WORDS = [
    "senior", "sr.", "lead", "principal",
    "staff", "director", "manager",
    "sde ii", "sde iii", "engineer iii",
]

BLOCKED_URL_PARTS = ("bing.com/aclick", "doubleclick.net")


def _extract_from_snippet(body: str):
    exp_match = re.search(
        r"(\d+\s*[-to]+\s*\d+\s*(?:yrs?|years?)|\d+\+?\s*(?:yrs?|years?)|fresher)",
        body,
        re.IGNORECASE,
    )
    sal_match = re.search(
        r"(₹\s?[\d.,]+\s*(?:lpa|k|lakh|lakhs|cr)?(?:\s*-\s*[\d.,]+\s*(?:lpa|k|lakh|lakhs|cr)?)?|[\d.,]+\s*-\s*[\d.,]+\s*lpa)",
        body,
        re.IGNORECASE,
    )
    posted_match = re.search(
        r"(\d+\s*(?:hour|hours|day|days|week|weeks|month|months)\s*ago|just now|today)",
        body,
        re.IGNORECASE,
    )

    return (
        exp_match.group(0) if exp_match else "Not specified",
        sal_match.group(0) if sal_match else "Not specified",
        posted_match.group(0) if posted_match else "Live web result",
    )




def _normalize_job(item: dict, default_source: str) -> dict:
    """Normalize jobs from Naukri, LinkedIn, Indeed, Google Jobs, ZipRecruiter, Glassdoor."""
    extensions = item.get("detected_extensions") or {}

    # Preserve dict structure for experience (matches filter_fresher_jobs & app.py)
    exp = item.get("experience")
    if isinstance(exp, dict):
        exp_dict = exp
    elif isinstance(exp, str) and exp.strip():
        exp_dict = {"text": exp.strip()}
    else:
        exp_dict = {"text": "Not specified"}

    # Preserve dict structure for salary
    sal = item.get("salary") or extensions.get("salary")
    if isinstance(sal, dict):
        sal_dict = sal
    elif isinstance(sal, str) and sal.strip():
        sal_dict = {"text": sal.strip()}
    else:
        sal_dict = {"text": "Not specified"}

    apply_options = item.get("apply_options") or []
    first_apply_link = apply_options[0].get("link") if apply_options and isinstance(apply_options[0], dict) else ""

    via = str(item.get("via") or "").replace("via ", "").strip()
    source = via if (default_source == "Google Jobs" and via) else default_source

    return {
        "title": item.get("title") or item.get("job_title") or "Untitled Role",
        "company_name": item.get("company_name") or item.get("company") or "Unknown Company",
        "location": item.get("location") or "Not specified",
        "source": source,
        "apply_link": item.get("apply_link") or item.get("link") or item.get("share_link") or first_apply_link or "",
        "experience": exp_dict,
        "salary": sal_dict,
        "posted_at": item.get("posted_at") or extensions.get("posted_at") or item.get("date") or "Not specified",
        "via": via,
    }

import time

_DDGS_BLOCKED_UNTIL = 0.0

def _ddgs_search(query: str, max_results: int = 5, retries: int = 0) -> list[dict]:
    global _DDGS_BLOCKED_UNTIL
    if time.monotonic() < _DDGS_BLOCKED_UNTIL:
        return []

    last_err = None
    for attempt in range(retries + 1):
        try:
            with DDGS(timeout=4) as ddgs:
                try:
                    rows = list(ddgs.text(query, max_results=max_results, backend="duckduckgo"))
                except TypeError:
                    rows = list(ddgs.text(query, max_results=max_results))
            time.sleep(0.6)
            return rows
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if any(k in msg for k in ("10061", "refused", "connecterror", "timed out", "timeout", "429", "ratelimit")):
                _DDGS_BLOCKED_UNTIL = time.monotonic() + 180
                return []
            if attempt < retries and ("h2" in msg or "reset" in msg):
                time.sleep(1.0)
                continue
            break

    print(f"[ddgs] failed for {query!r}: {last_err}")
    return []


def _ddgs_job_fallback(keyword: str, location: str = "Bengaluru") -> list[dict]:
    results = []
    seen = set()
    kw = (keyword or "").strip()
    loc = (location or "Bengaluru").strip()

    queries = [
        ("LinkedIn", f"site:linkedin.com/jobs {kw} {loc}"),
        ("Naukri", f"site:naukri.com {kw} {loc}"),
        ("Indeed", f"site:indeed.com {kw} {loc}"),
        ("Glassdoor", f"site:glassdoor.co.in {kw} {loc}"),
        ("Google Jobs", f"{kw} jobs {loc} apply"),
        ("Foundit", f"site:foundit.in {kw} {loc}"),
        ("Internshala", f"site:internshala.com {kw} {loc}"),
        ("Wellfound", f"site:wellfound.com/jobs {kw} {loc}"),
    ]

    for source, q in queries:
        try:
            hits = _ddgs_search(q, max_results=6)
        except Exception as e:
            print(f"[ddgs:{source}] failed: {e}")
            continue

        for r in hits:
            url = (r.get("href") or "").strip()
            title = (r.get("title") or "").strip()
            body = (r.get("body") or "").strip()

            canon = _canonical_url(url)
            if not canon or not title or canon in seen:
                continue

            url_l = canon.lower()
            title_l = title.lower()

            if any(bad in url_l for bad in BLOCKED_URL_PARTS):
                continue

            if "_is_directory_listing" in globals():
                if _is_directory_listing(title, canon, from_api=False):
                    continue
            else:
                if any(p in title_l for p in DIRECTORY_TITLE_PARTS) or any(
                    p in url_l for p in DIRECTORY_URL_PARTS
                ):
                    continue

            seen.add(canon)

            if "linkedin.com" in url_l:
                detected_source = "LinkedIn"
            elif "naukri.com" in url_l:
                detected_source = "Naukri"
            elif "indeed." in url_l:
                detected_source = "Indeed"
            elif "glassdoor." in url_l:
                detected_source = "Glassdoor"
            elif "ziprecruiter." in url_l:
                detected_source = "ZipRecruiter"
            elif "foundit.in" in url_l:
                detected_source = "Foundit"
            elif "wellfound.com" in url_l:
                detected_source = "Wellfound"
            elif "internshala.com" in url_l:
                detected_source = "Internshala"
            else:
                detected_source = source

            exp_text, sal_text, posted_text = _extract_from_snippet(body)

            results.append({
                "title": title,
                "company_name": detected_source,
                "location": loc,
                "source": detected_source,
                "link": url,
                "apply_link": url,
                "experience": {"text": exp_text},
                "salary": {"text": sal_text},
                "posted_at": posted_text,
                "description": body,
                "snippet": body,
                "via": detected_source,
            })

    return results

def _canonical_url(raw_url: str) -> str:
    url = (raw_url or "").strip()
    if not url:
        return ""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ""
        clean = parsed._replace(query="", fragment="")
        return urlunparse(clean).rstrip("/").lower()
    except Exception:
        return url.lower()


def search_jobs(engine, keyword, location="Bengaluru", default_source=None):
    api_key = (os.getenv("SEARCHAPI_API_KEY") or API_KEY or "").strip()
    if not api_key:
        raise ValueError("SEARCHAPI_API_KEY is missing from .env")

    clean_location = (location or "Bengaluru").strip()
    is_bengaluru = clean_location.lower() in {"bengaluru", "bangalore"}
    full_location = "Bengaluru, Karnataka, India" if is_bengaluru else clean_location

    params = {
        "engine": engine,
        "q": keyword.strip(),
        "location": full_location,
        "gl": "in",
        "hl": "en",
        "api_key": api_key,
    }

    if engine == "naukri_jobs":
        params["location"] = clean_location.lower()
    elif engine == "indeed_jobs":
        params["location"] = f"{clean_location}, India" if "india" not in clean_location.lower() else clean_location

    response = requests.get(URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    if data.get("error"):
        print(f"[{engine}] API error: {data['error']}")
        return []

    raw_jobs = data.get("jobs") or data.get("jobs_results") or []
    label = default_source or engine
    return [_normalize_job(item, label) for item in raw_jobs]


BLOCKED_URL_PARTS = (
    "bing.com/aclick",
    "doubleclick.net",
    "/login",
    "/signin",
    "/authwall",
    "/mnjuser",
)

DIRECTORY_TITLE_PARTS = (
    "jobs in india",
    "jobs in bengaluru",
    "jobs in bangalore",
    "jobs - naukri.com",
    "job openings",
    "job vacancies",
    "open roles",
    "find 38 vacancies",
    "vacancies in ",
    "fresher jobs",
    "python job",
    "django python jobs",
)

DIRECTORY_URL_PARTS = (
    "/jobs-in-",
    "-jobs-",
    "/job-listings-",
    "/python-django-jobs",
    "/jobs/python-django",
    "/q-python-django",
    "/jobs-l-",
    "naukri.com/python-",
    "naukri.com/django-",
)

_COUNT_PREFIX_RE = re.compile(
    r"^\s*\d[\d,]*\+?\s+(?:fresher\s+)?(?:python|django|backend|developer|jobs?|vacancies|roles)\b",
    re.I,
)
def _is_directory_listing(title: str, url: str, from_api: bool = False) -> bool:
    t = (title or "").strip().lower()
    u = (url or "").strip().lower()
    if not t:
        return True
    if _COUNT_PREFIX_RE.search(t):
        return True
    if any(p in t for p in DIRECTORY_TITLE_PARTS):
        return True
    if not u:
        return not from_api
    if any(p in u for p in DIRECTORY_URL_PARTS):
        return True

    # Only block obvious search/login/collection pages, not every non-/jobs/view/ URL
    if not from_api:
        if "linkedin.com/jobs/search" in u or "linkedin.com/jobs/collections" in u:
            return True
        if "indeed.com/q-" in u and "jk=" not in u and "vjk=" not in u:
            return True
        if "naukri.com/" in u and "-jobs-in-" in u and "-job-listings-" in u:
            return True
    return False


# --- PASTE #2: Replace your existing search_all_jobs() with this ---
def search_all_jobs(keyword, location="Bengaluru"):
    results = []
    seen_keys = set()
    covered_sources = set()

    sources = [
        ("naukri_jobs", "Naukri"),
        ("linkedin_jobs", "LinkedIn"),
        ("indeed_jobs", "Indeed"),
        ("google_jobs", "Google Jobs"),
        ("ziprecruiter_jobs", "ZipRecruiter"),
        ("glassdoor_jobs", "Glassdoor"),
    ]

    def _add_unique(job_list):
        added = 0
        for job in job_list or []:
            canon = _canonical_url(job.get("apply_link") or job.get("link") or "")
            key = canon or (
                f"{(job.get('company_name') or '').lower().strip()}|"
                f"{(job.get('title') or '').lower().strip()}|"
                f"{(job.get('location') or '').lower().strip()}"
            )
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            results.append(job)
            src = str(job.get("source") or "").strip().lower()
            if src:
                covered_sources.add(src)
            added += 1
        return added

    load_dotenv(override=True)
    api_key = (os.getenv("SEARCHAPI_API_KEY") or "").strip()
    searchapi_exhausted = not api_key or api_key.lower() in {"none", "null", "disabled"}

    if not searchapi_exhausted:
        for engine, label in sources:
            try:
                jobs = search_jobs(engine, keyword, location, default_source=label)
                print(f"[searchapi:{engine}] count={len(jobs or [])}")
                _add_unique(jobs)
            except requests.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                if status == 429:
                    print(f"[{engine}] rate limited (429) — stopping SearchApi calls.")
                    searchapi_exhausted = True
                    break
                print(f"[{engine}] failed: {e}")
            except Exception as e:
                msg = str(e).lower()
                if "429" in msg or "rate limit" in msg or "quota" in msg:
                    print(f"[{engine}] rate limited/quota error — stopping SearchApi calls.")
                    searchapi_exhausted = True
                    break
                print(f"[{engine}] failed: {e}")

    now = time.monotonic()
    ddgs_blocked_until = globals().get("_DDGS_BLOCKED_UNTIL", 0.0)
    ddgs_available = now >= ddgs_blocked_until

    # Dedicated Naukri fallback only when DDGS is not currently in timeout cooldown
    if "naukri" not in covered_sources and ddgs_available:
        naukri_fallback = []
        for r in _ddgs_search(f"site:naukri.com {keyword} jobs {location}", max_results=6):
            url = (r.get("href") or "").strip()
            title = (r.get("title") or "").strip()
            body = (r.get("body") or "").strip()
            canon = _canonical_url(url)
            if not canon or not title or "naukri.com" not in canon:
                continue
            if any(bad in canon for bad in BLOCKED_URL_PARTS):
                continue

            if "_is_directory_listing" in globals():
                if _is_directory_listing(title, canon, from_api=False):
                    continue
            else:
                title_l = title.lower()
                url_l = canon.lower()
                if any(p in title_l for p in DIRECTORY_TITLE_PARTS) or any(
                    p in url_l for p in DIRECTORY_URL_PARTS
                ):
                    continue

            exp_text, sal_text, posted_text = _extract_from_snippet(body)
            naukri_fallback.append({
                "title": title,
                "company_name": "Naukri",
                "location": location,
                "source": "Naukri",
                "link": url,
                "apply_link": url,
                "experience": {"text": exp_text},
                "salary": {"text": sal_text},
                "posted_at": posted_text,
                "description": body,
                "snippet": body,
                "via": "Naukri",
            })
        _add_unique(naukri_fallback)

    # Fill remaining portals via DuckDuckGo when SearchApi is exhausted or missing sources
    missing_sources = [label for _, label in sources if label.lower() not in covered_sources]
    if ddgs_available and (searchapi_exhausted or not results or missing_sources):
        _add_unique(_ddgs_job_fallback(keyword, location))

    # Free, no-key public job APIs (Arbeitnow, Remotive, Jobicy)
    try:
        free_jobs = fetch_free_public_jobs(keyword, location)
        print(f"[free_public_apis] count={len(free_jobs)}")
        _add_unique(free_jobs)
    except Exception as e:
        print(f"[free_public_apis] failed: {e}")

    # Drop postings older than ~1 month
    stale_words = (
        "year ago", "years ago",
        "2 months ago", "3 months ago", "4 months ago", "5 months ago",
        "6 months ago", "7 months ago", "8 months ago", "9 months ago",
        "10 months ago", "11 months ago",
    )
    results = [
        j for j in results
        if not any(w in str(j.get("posted_at") or "").lower() for w in stale_words)
    ]

    return results


def filter_fresher_jobs(jobs):
    filtered = []
    seen = set()

    for job in jobs or []:
        title = (job.get("title") or "").lower()

        if any(
            re.search(rf"(?<!\w){re.escape(word)}(?!\w)", title)
            for word in EXCLUDED_WORDS
        ):
            continue

        experience = job.get("experience")
        min_exp = experience.get("min") if isinstance(experience, dict) else None
        exp_label = experience.get("text") if isinstance(experience, dict) else (experience or "")

        exp_text = " ".join([
            str(exp_label or ""),
            str(job.get("description") or ""),
            str(job.get("snippet") or ""),
            title,
        ]).lower()

        # Exclude jobs explicitly requiring more than 1 year.
        if min_exp is not None and min_exp > 1:
            continue
        if re.search(r"\b([2-9]|\d{2,})\s*\+\s*(?:yrs?|years?)\b", exp_text):
            continue

        link = job.get("apply_link") or job.get("link") or ""
        canon = _canonical_url(link)
        unique_key = canon or (
            f"{(job.get('company_name') or '').lower().strip()}|{title.strip()}"
        )

        if unique_key in seen:
            continue

        seen.add(unique_key)
        filtered.append(job)

    return filtered



def _clean_html(text: str) -> str:
    if not text:
        return ""
    unescaped = html.unescape(text)
    cleaned = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()[:300]


def fetch_free_public_jobs(keyword: str, location: str = "") -> list:
    """Fetch live tech jobs from Arbeitnow, Remotive, and Jobicy (no API keys required)."""
    kw_words = [w for w in (keyword or "").lower().split() if len(w) > 1]
    loc_lower = (location or "").strip().lower()
    results = []
    seen_links = set()

    def _matches(title: str, desc: str, job_loc: str) -> bool:
        blob = f"{title} {desc}".lower()
        if kw_words and not any(w in blob for w in kw_words):
            return False
        if loc_lower and "remote" not in job_loc.lower():
            if loc_lower not in job_loc.lower() and "india" not in job_loc.lower():
                return True
        return True

    # 1. Arbeitnow
    try:
        r = requests.get("https://www.arbeitnow.com/api/job-board-api", timeout=15)
        r.raise_for_status()
        for j in r.json().get("data", []):
            link = j.get("url", "")
            title = j.get("title", "")
            desc = j.get("description", "")
            jloc = j.get("location") or "Remote"
            if link and link not in seen_links and _matches(title, desc, jloc):
                seen_links.add(link)
                results.append({
                    "title": title,
                    "company_name": j.get("company_name", ""),
                    "location": jloc,
                    "source": "Arbeitnow",
                    "link": link,
                    "apply_link": link,
                    "description": _clean_html(desc),
                })
    except Exception as e:
        print(f"[arbeitnow] failed: {e}")

    # 2. Remotive
    try:
        r = requests.get("https://remotive.com/api/remote-jobs", params={"search": keyword}, timeout=15)
        r.raise_for_status()
        for j in r.json().get("jobs", []):
            link = j.get("url", "")
            title = j.get("title", "")
            desc = j.get("description", "")
            jloc = j.get("candidate_required_location") or "Remote"
            if link and link not in seen_links and _matches(title, desc, jloc):
                seen_links.add(link)
                results.append({
                    "title": title,
                    "company_name": j.get("company_name", ""),
                    "location": jloc,
                    "source": "Remotive",
                    "link": link,
                    "apply_link": link,
                    "description": _clean_html(desc),
                })
    except Exception as e:
        print(f"[remotive] failed: {e}")

    # 3. Jobicy
    try:
        r = requests.get("https://jobicy.com/api/v2/remote-jobs", params={"count": 30}, timeout=15)
        r.raise_for_status()
        for j in r.json().get("jobs", []):
            link = j.get("url", "")
            title = j.get("jobTitle", "")
            desc = j.get("jobDescription", "")
            jloc = j.get("jobGeo") or "Remote"
            if link and link not in seen_links and _matches(title, desc, jloc):
                seen_links.add(link)
                results.append({
                    "title": title,
                    "company_name": j.get("companyName", ""),
                    "location": jloc,
                    "source": "Jobicy",
                    "link": link,
                    "apply_link": link,
                    "description": _clean_html(desc),
                })
    except Exception as e:
        print(f"[jobicy] failed: {e}")

    return results