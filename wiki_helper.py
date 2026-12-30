import requests

WIKI_HEADERS = {
    "User-Agent": "PrepPilotAI/1.0 (https://example.com/contact; student@example.com)"
}


def search_wikipedia_summary(topic: str) -> dict:
    query = (topic or "").strip()
    if not query:
        return {}
    resp = requests.get(
        "https://en.wikipedia.org/w/rest.php/v1/search/page",
        params={"q": query, "limit": 3},
        headers=WIKI_HEADERS,
        timeout=10,
    )
    resp.raise_for_status()
    pages = resp.json().get("pages") or []
    if not pages:
        return {}

    title = pages[0].get("title", query)
    summary_resp = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{requests.utils.quote(title)}",
        headers=WIKI_HEADERS,
        timeout=10,
    )
    summary_resp.raise_for_status()
    return summary_resp.json()