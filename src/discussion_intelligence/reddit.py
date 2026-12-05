"""Normalize Sonia Tyburczy's Arctic Shift JSON/JSONL exports, without network IO."""

import re
from collections import deque
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from artifacts.schema import Conversation, Speaker, Utterance
from utils.modeling_data.normalize import DELETED_MARKERS, MISSING_TIMESTAMP, canonical_id
from utils.reddit_scraper import MAX_COMMENTS, parse_submission_id

from .validation import validate_conversation


def _fullname(value, kind):
    if not isinstance(value, str) or not re.fullmatch(rf"(?:{kind}_)?[A-Za-z0-9]{{1,13}}", value):
        raise ValueError(f"Invalid {kind} source ID: {value!r}")
    return value.lower() if value.startswith(f"{kind}_") else f"{kind}_{value.lower()}"


def _text(row, key):
    value = row.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be text or null")
    return value or ""


def _integer(row, key):
    value = row.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(f"{key} must be an integer or null")
    return value


def _children(value):
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and value.get("kind") == "Listing":
        data = value.get("data")
        if isinstance(data, dict) and isinstance(data.get("children"), list):
            return data["children"]
    raise ValueError("Expected a comment list or Reddit Listing with data.children")


def _source_url(row, thread_id, comment_id=None):
    """Normalize a supplied Reddit permalink; never construct one from IDs."""
    value = row.get("permalink") or row.get("url")
    if not isinstance(value, str):
        return None
    url = f"https://www.reddit.com{value}" if value.startswith("/") else value
    try:
        if parse_submission_id(url) != thread_id.removeprefix("t3_"):
            return None
    except ValueError:
        return None
    if comment_id and urlsplit(url).path.rstrip("/").split("/")[-1] != comment_id.removeprefix(
        "t1_"
    ):
        return None
    return url


def adapt_reddit_thread(
    record: dict[str, Any], *, max_comments: int = MAX_COMMENTS
) -> Conversation:
    """Preserve source values and repair only absent parents, explicitly.

    Duplicate IDs, cycles, conflicting thread IDs, and malformed records raise.
    Empty/deleted nodes remain structural nodes; retrieval excludes their text.
    Missing timestamps use the established flagged epoch sentinel. Missing
    authors share an unknown speaker, without claiming deletion or identity.
    """
    if (
        isinstance(max_comments, bool)
        or not isinstance(max_comments, int)
        or not 1 <= max_comments <= MAX_COMMENTS
    ):
        raise ValueError("max_comments must be between 1 and 25000")
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("post"), dict)
        or "comments" not in record
    ):
        raise ValueError("Raw Reddit thread requires a post object and comments list")
    post = record["post"]
    root_id = _fullname(post.get("id"), "t3")
    conv_id = canonical_id(root_id)
    speakers = {}
    utterances = []
    repairs = []
    collapsed = []

    def make(row, uid, parent, root=False):
        author = row.get("author")
        if author is not None and not isinstance(author, str):
            raise ValueError("author must be text or null")
        missing_author = not author
        speaker = Speaker(
            id="reddit:unknown-author" if missing_author else f"reddit:u/{author}",
            handle="[unknown]" if missing_author else author,
            source="reddit",
            is_deleted=author == "[deleted]",
        )
        speakers.setdefault(speaker.id, speaker)
        meta = {
            key: row[key]
            for key in ("permalink", "url", "subreddit", "created_utc", "depth", "name")
            if key in row
        }
        meta["speaker_missing"] = missing_author
        meta["source_fullname"] = uid
        raw_time = row.get("created_utc")
        if raw_time is None:
            created_at = MISSING_TIMESTAMP
            meta["timestamp_missing"] = True
        else:
            if isinstance(raw_time, bool) or not isinstance(raw_time, (int, float, str)):
                raise ValueError("created_utc must be a Unix timestamp or null")
            try:
                created_at = datetime.fromtimestamp(float(raw_time), tz=timezone.utc)
            except (ValueError, OSError, OverflowError) as exc:
                raise ValueError("Invalid created_utc timestamp") from exc
        text = _text(row, "selftext" if root else "body")
        deleted = text.strip().lower() in DELETED_MARKERS
        if root:
            title = _text(row, "title")
            meta.update(title=title, selftext=text)
            text = f"{title}\n\n{text}" if title and text else title or text
        url = _source_url(row, root_id, None if root else uid)
        if url:
            meta["source_url"] = url
        # `url` can be an outbound article. It must not override the verified
        # evidence permalink in EvidenceIndex's existing metadata convention.
        if "url" in meta:
            meta["original_url"] = meta.pop("url")
        if not root:
            meta["source_parent_id"] = row.get("parent_id")
        return Utterance(
            id=canonical_id(uid),
            source_id=row["id"],
            conversation_id=conv_id,
            parent_id=parent,
            speaker_id=speaker.id,
            text=text,
            created_at=created_at,
            depth=0,
            score=_integer(row, "score"),
            is_deleted=deleted,
            metadata=meta,
        )

    root = make(post, root_id, None, True)
    utterances.append(root)
    by_id = {root.id: root}
    stack = [(node, root.id) for node in reversed(_children(record["comments"]))]
    nodes = 0
    while stack:
        node, enclosing_parent = stack.pop()
        nodes += 1
        if nodes > max_comments:
            raise ValueError("Comment/node limit exceeded; use a smaller export")
        if not isinstance(node, dict):
            raise ValueError("Each comment must be an object")
        kind = node.get("kind")
        row = node.get("data") if kind else node
        if not isinstance(row, dict) or kind not in {None, "t1", "more"}:
            raise ValueError("Unsupported or malformed Reddit tree node")
        if kind == "more":
            children = row.get("children", [])
            if not isinstance(children, list) or any(not isinstance(c, str) for c in children):
                raise ValueError("Collapsed children must be source ID strings")
            collapsed.append(
                {"parent_id": row.get("parent_id"), "children": children, "count": row.get("count")}
            )
            continue
        uid = _fullname(row.get("id"), "t1")
        canonical = canonical_id(uid)
        if canonical in by_id:
            raise ValueError(f"Duplicate source comment ID: {uid}")
        if row.get("link_id") is not None and _fullname(row["link_id"], "t3") != root_id:
            raise ValueError(f"Comment {uid} belongs to a different submission")
        parent = row.get("parent_id")
        if parent is not None:
            if not isinstance(parent, str) or not re.fullmatch(r"t[13]_[A-Za-z0-9]{1,13}", parent):
                raise ValueError(f"Invalid parent_id for {uid}; expected a Reddit fullname")
            parent = canonical_id(parent.lower())
            if parent.startswith("reddit:t3_") and parent != root.id:
                raise ValueError(f"Comment {uid} references a different submission")
        utterance = make(row, uid, parent or enclosing_parent)
        if parent is None:
            utterance.metadata["parent_inferred_from_tree"] = True
            repairs.append({"id": canonical, "reason": "parent_missing_inferred_from_tree"})
        elif parent != enclosing_parent:
            utterance.metadata["enclosing_parent_id"] = enclosing_parent
        utterances.append(utterance)
        by_id[canonical] = utterance
        stack.extend((child, canonical) for child in reversed(_children(row.get("replies"))))

    children = {}
    for u in utterances[1:]:
        if u.parent_id not in by_id:
            u.metadata["orphan_reparented"] = True
            repairs.append({"id": u.id, "reason": "missing_parent_reparented_to_root"})
            u.parent_id = root.id
        children.setdefault(u.parent_id, []).append(u)
    queue = deque([root])
    visited = set()
    while queue:
        parent = queue.popleft()
        if parent.id in visited:
            raise ValueError("Cycle in Reddit reply tree")
        visited.add(parent.id)
        for child in children.get(parent.id, []):
            child.depth = parent.depth + 1
            queue.append(child)
    if len(visited) != len(utterances):
        raise ValueError("Cycle or disconnected Reddit reply tree")
    expected = _integer(post, "num_comments")
    reasons = []
    if collapsed:
        reasons.append("collapsed_comments")
    if repairs:
        reasons.append("structural_repairs")
    if expected is not None and expected != len(utterances) - 1:
        reasons.append("archived_comment_count_mismatch")
    metadata = {
        "ingestion_source": "arctic-shift-export",
        "subreddit": post.get("subreddit"),
        "source_fullname": root_id,
        "timestamp_missing": root.metadata.get("timestamp_missing", False),
        "structure_repairs": repairs,
        "collapsed_comments": collapsed,
        "archived_num_comments": expected,
        "observed_comments": len(utterances) - 1,
        "archive_completeness": "incomplete" if reasons else "unknown",
        "incompleteness_reasons": reasons,
        "archive_policy": "Archived snapshot; completeness and current Reddit availability are not guaranteed.",
    }
    return validate_conversation(
        Conversation(
            id=conv_id,
            source_id=post["id"],
            source="reddit",
            title=post.get("title"),
            url=_source_url(post, root_id),
            created_at=root.created_at,
            utterances=utterances,
            speakers=speakers,
            metadata=metadata,
        )
    )
