"""
Reddit thread scraper (Arctic Shift) — usage guide
=============================================

Original bulk scraper by Sonia Tyburczy. Single-thread retrieval and bounded
HTTP handling added during Rohan's December integration work.

Import fetch_and_save_threads() from this module and call it directly.

    from utils.reddit_scraper import fetch_and_save_threads
    fetch_and_save_threads("news", after="2026-08-01", before="2026-08-11")

For a single day, set after/before as adjacent dates:
    fetch_and_save_threads("news", after="2026-08-29", before="2026-08-30")
    # -> all of Aug 29

Output: one JSON object per line (JSONL), one line per thread
(post + its full nested comment tree). Defaults to a file named
"{subreddit}_{after}_{before}.jsonl" unless you pass out_path=.

This uses Arctic Shift (arctic-shift.photon-reddit.com), a free
community-run mirror of Reddit data, not the official Reddit API.
No signup or API key needed. Two things to know because of that:
  - It's a mirror, so very recent posts (last few hours/days) may
    lag behind live Reddit or not show up yet.
  - No uptime guarantee — it's one person's infra. If it's slow or
    down, that's expected.

The HTTP helper waits at least 0.5s before each request attempt.
Bulk exports retain an additional `delay=` between threads (default
0.5s) to be a good citizen on free infrastructure. The archive can
still collapse large trees; the canonical adapter reports those gaps.
"""

import json
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

BASE = "https://arctic-shift.photon-reddit.com/api"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_COMMENTS = 25_000


class ArcticShiftError(ValueError):
    """Archive unavailable, incomplete response, or bounded request failed."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_open = build_opener(_NoRedirect()).open


def parse_submission_id(value: str) -> str:
    """Extract a base36 submission ID; never fetch the supplied URL itself."""
    if not isinstance(value, str) or len(value) > 2048:
        raise ValueError("Expected a Reddit submission ID or supported Reddit URL")
    value = value.strip()
    match = re.fullmatch(r"(?:t3_)?([A-Za-z0-9]{1,13})", value)
    if match:
        return match[1].lower()
    url = urlsplit(value)
    if url.scheme not in {"http", "https"} or url.username or url.password or url.port:
        raise ValueError("Expected an http(s) Reddit discussion URL without credentials or port")
    if url.hostname in {"redd.it", "www.redd.it"}:
        match = re.fullmatch(r"/([A-Za-z0-9]{1,13})/?", url.path)
    elif url.hostname in {
        "reddit.com",
        "www.reddit.com",
        "old.reddit.com",
        "np.reddit.com",
        "m.reddit.com",
    }:
        match = re.fullmatch(
            r"/(?:r/[A-Za-z0-9_]+/)?comments/([A-Za-z0-9]{1,13})(?:/[^/\s]*){0,2}/?",
            url.path,
        )
    else:
        match = None
    if not match:
        raise ValueError(
            "Unsupported Reddit URL; use a /comments/ URL, redd.it URL, or submission ID"
        )
    return match[1].lower()


def _request_data(endpoint, params, *, timeout=15, retries=2):
    """GET only documented archive endpoints, with limits and no redirects.

    TLS verification stays enabled. No credentials, arbitrary URL fetching,
    automatic expansion of collapsed comments, or fallback to restricted APIs.
    """
    if endpoint not in {"posts/ids", "posts/search", "comments/tree"}:
        raise ValueError("Unsupported Arctic Shift endpoint")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout <= 30
        or isinstance(retries, bool)
        or not isinstance(retries, int)
        or retries not in range(3)
    ):
        raise ValueError("timeout must be in (0, 30] and retries must be 0, 1, or 2")
    request = Request(
        f"{BASE}/{endpoint}?{urlencode(params)}",
        headers={"User-Agent": "DiscussionIntelligenceToolkit/0.1", "Accept": "application/json"},
    )
    for attempt in range(retries + 1):
        time.sleep(0.5 * 2**attempt)
        try:
            with _open(request, timeout=timeout) as response:
                payload = response.read(MAX_RESPONSE_BYTES + 1)
            if len(payload) > MAX_RESPONSE_BYTES:
                raise ArcticShiftError("Archive response exceeds 16 MiB; use a smaller raw export")
            result = json.loads(payload)
            if not isinstance(result, dict) or not isinstance(result.get("data"), list):
                raise ArcticShiftError("Archive response must contain a data list")
            return result["data"]
        except HTTPError as exc:
            transient = exc.code in {408, 429, 500, 502, 503, 504}
            retry_after = exc.headers.get("Retry-After", "0") if exc.headers else "0"
            try:
                wait = float(retry_after)
            except ValueError:
                wait = float("inf")  # Do not retry earlier than an unparsed HTTP date.
            if transient and attempt < retries and 0 <= wait <= 5:
                time.sleep(wait)
                continue
            raise ArcticShiftError(
                f"Arctic Shift returned HTTP {exc.code}; archive access may be unavailable. "
                "Use an existing raw export."
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                continue
            raise ArcticShiftError(
                f"Arctic Shift request failed ({type(exc).__name__}); use an existing raw export"
            ) from exc
        except (ValueError, RecursionError) as exc:
            raise ArcticShiftError(f"Invalid or oversized archive JSON: {exc}") from exc


def fetch_posts(subreddit, after, before, limit="auto"):
    """Fetch posts from a subreddit within a date range.

    Args:
        subreddit: Name of the subreddit (no 'r/' prefix).
        after: Earliest date to include, e.g. "2026-08-01".
        before: Latest date to include, e.g. "2026-08-30".
        limit: Max results per request, or "auto" for 100-1000.

    Returns:
        List of post dicts matching the query.
    """
    params = {
        "subreddit": subreddit,
        "after": after,
        "before": before,
        "limit": limit,
        "fields": "id,title,selftext,url,permalink,subreddit,created_utc,score,num_comments,author",
    }
    return _request_data("posts/search", params)


def fetch_comment_tree(post_id, *, limit=MAX_COMMENTS, timeout=15, retries=2):
    """Fetch the full nested comment tree for a post, by its ID."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_COMMENTS:
        raise ValueError("Comment limit must be between 1 and 25000")
    params = {
        "link_id": f"t3_{parse_submission_id(post_id)}",
        "limit": limit,
        "start_breadth": limit,
        "start_depth": limit,
    }
    return _request_data("comments/tree", params, timeout=timeout, retries=retries)


def fetch_single_thread(source, *, limit=MAX_COMMENTS, timeout=15, retries=2):
    """Retrieve one archived discussion in Sonia's original {post, comments} format.

    Completeness is assessed by the canonical adapter, including `kind: more`
    nodes and the archived submission's comment count. An archive is a snapshot,
    never a guarantee of current or complete Reddit content.
    """
    post_id = parse_submission_id(source)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_COMMENTS:
        raise ValueError("Comment limit must be between 1 and 25000")
    posts = _request_data("posts/ids", {"ids": post_id}, timeout=timeout, retries=retries)
    if len(posts) != 1 or not isinstance(posts[0], dict):
        raise ArcticShiftError("Submission is unavailable or ambiguous in the archive")
    if parse_submission_id(posts[0].get("id", "")) != post_id:
        raise ArcticShiftError("Archive returned a different submission ID")
    comments = fetch_comment_tree(post_id, limit=limit, timeout=timeout, retries=retries)
    return {"post": posts[0], "comments": comments}


def fetch_and_save_threads(subreddit, after, before, out_path=None, delay=0.5):
    """Fetch full threads (posts + comment trees) and save them to JSONL.

    Writes one JSON object per line, each containing a post and its
    full nested comment tree. Writes incrementally, so a partial run
    still leaves completed threads saved to disk.

    Args:
        subreddit: Name of the subreddit (no 'r/' prefix).
        after: Earliest post date to include, e.g. "2026-08-01".
        before: Latest post date to include, e.g. "2026-08-30".
        out_path: Output file path. Defaults to
            "{subreddit}_{after}_{before}.jsonl" if not given.
        delay: Seconds to wait between comment-tree requests.
    """
    if out_path is None:
        out_path = f"{subreddit}_{after}_{before}.jsonl"

    posts = fetch_posts(subreddit, after, before)
    print(f"Found {len(posts)} posts, fetching comment trees...")

    with open(out_path, "w", encoding="utf-8") as f:
        for i, post in enumerate(posts, 1):
            comments = fetch_comment_tree(post["id"])
            thread = {"post": post, "comments": comments}
            f.write(json.dumps(thread, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"[{i}/{len(posts)}] saved post {post['id']} ({len(comments)} top-level comments)"
            )
            time.sleep(delay)

    print(f"Done. Saved {len(posts)} threads to {out_path}")
