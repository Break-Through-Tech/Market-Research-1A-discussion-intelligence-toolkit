"""Deterministic, synthetic ingestion cases; no model or network results implied."""

import copy
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from discussion_intelligence import adapt_reddit_thread, analyze, load_conversations
from discussion_intelligence.cli import main
from discussion_intelligence.validation import usable_text
from utils import reddit_scraper as scraper

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_live_archive(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Tests must not use the network")

    monkeypatch.setattr(scraper, "_open", forbidden)
    monkeypatch.setattr(scraper.time, "sleep", lambda _: None)


@pytest.fixture
def thread():
    child = {
        "id": "bbb",
        "parent_id": "t1_aaa",
        "link_id": "t3_abc123",
        "body": "A smaller game helps you learn Python first.",
        "author": "same_author",
        "created_utc": "1725149100",
        "score": 3,
        "permalink": "/r/learnpython/comments/abc123/question/bbb/",
        "replies": "",
    }
    parent = {
        "id": "aaa",
        "parent_id": "t3_abc123",
        "link_id": "t3_abc123",
        "body": "Could you start with a small game?\n\nThen add features.",
        "author": "same_author",
        "created_utc": 1725149000.5,
        "score": -2,
        "permalink": "/r/learnpython/comments/abc123/question/aaa/",
        "replies": {"kind": "Listing", "data": {"children": [{"kind": "t1", "data": child}]}},
    }
    return {
        "post": {
            "id": "abc123",
            "title": "Learning game development",
            "selftext": "How should I begin?",
            "author": "question_author",
            "created_utc": 1725148000,
            "score": 4,
            "subreddit": "learnpython",
            "num_comments": 2,
            "permalink": "/r/learnpython/comments/abc123/question/",
            "url": "https://example.org/an-outbound-link",
        },
        "comments": [{"kind": "t1", "data": parent}],
    }


def comments(thread):
    parent = thread["comments"][0]["data"]
    return parent, parent["replies"]["data"]["children"][0]["data"]


def test_preserves_source_structure_content_and_metadata(thread):
    before = copy.deepcopy(thread)
    conv = adapt_reddit_thread(thread)
    assert thread == before
    assert conv.id == "reddit:t3_abc123" and conv.source_id == "abc123"
    assert conv.title == thread["post"]["title"]
    assert conv.root().text == "Learning game development\n\nHow should I begin?"
    assert conv.url == "https://www.reddit.com/r/learnpython/comments/abc123/question/"
    assert conv.metadata["subreddit"] == "learnpython"
    root, parent, child = list(conv.traverse())
    assert [u.depth for u in (root, parent, child)] == [0, 1, 2]
    assert [u.source_id for u in (root, parent, child)] == ["abc123", "aaa", "bbb"]
    assert parent.parent_id == root.id and child.parent_id == parent.id
    assert parent.speaker_id == child.speaker_id == "reddit:u/same_author"
    assert conv.speaker_of(parent).handle == "same_author"
    assert parent.score == -2 and child.score == 3
    assert parent.text == comments(thread)[0]["body"]
    assert parent.created_at.timestamp() == 1725149000.5
    assert child.created_at.timestamp() == 1725149100
    assert child.created_at.utcoffset().total_seconds() == 0
    assert conv.metadata["archive_completeness"] == "unknown"
    assert not conv.metadata["structure_repairs"]
    assert all(u.discourse_act is None and u.quality_score is None for u in conv.utterances)


@pytest.mark.parametrize("format", ["json", "array", "jsonl"])
def test_loads_raw_json_and_jsonl_multiple_discussions(thread, tmp_path, format):
    other = copy.deepcopy(thread)
    other["post"]["id"] = "def456"
    other["comments"] = []
    other["post"]["num_comments"] = 0
    records = [thread] if format == "json" else [thread, other]
    content = json.dumps(records[0] if format == "json" else records)
    if format == "jsonl":
        content = "\n\n" + "\n".join(json.dumps(r) for r in records) + "\n"
    path = tmp_path / "export.jsonl"
    path.write_text(content, encoding="utf-8-sig")
    assert [c.source_id for c in load_conversations(path)] == [r["post"]["id"] for r in records]
    assert len(load_conversations(path, input_format="reddit")) == len(records)


@pytest.mark.parametrize("marker", ["[deleted]", "[removed]", "  [REMOVED]  ", "", None])
def test_unusable_text_retains_structure_but_is_not_evidence(thread, marker):
    parent, _ = comments(thread)
    parent["body"] = marker
    parent["author"] = "[deleted]"
    conv = adapt_reddit_thread(thread)
    assert len(conv.utterances) == 3
    u = conv.utterances[1]
    assert u.text == (marker or "")
    assert conv.speaker_of(u).is_deleted
    assert conv.utterances[2].parent_id == u.id
    report = analyze(conv)
    assert u.id not in report.evidence
    assert "reddit:t1_bbb" in report.evidence


def test_missing_metadata_does_not_invent_values(thread):
    parent, child = comments(thread)
    for row in (thread["post"], parent, child):
        for key in ("author", "created_utc", "permalink", "url", "score"):
            row.pop(key, None)
    conv = adapt_reddit_thread(thread)
    assert conv.url is None
    assert len(conv.speakers) == 1
    assert not conv.speaker_of(conv.root()).is_deleted
    assert all(u.score is None and u.metadata["speaker_missing"] for u in conv.utterances)
    assert all(
        u.metadata["timestamp_missing"] and u.created_at.year == 1970 for u in conv.utterances
    )
    report = analyze(conv)
    assert all(e.source_url is None and e.created_at is None for e in report.evidence.values())


def test_deleted_author_does_not_delete_available_text(thread):
    comments(thread)[0]["author"] = "[deleted]"
    conv = adapt_reddit_thread(thread)
    assert not conv.utterances[1].is_deleted
    assert "reddit:t1_aaa" in analyze(conv).evidence


def test_missing_parent_inferred_and_orphan_repair_disclosed(thread):
    parent, child = comments(thread)
    parent["parent_id"] = "t1_absent"
    child.pop("parent_id")
    child["depth"] = 99
    conv = adapt_reddit_thread(thread)
    p, c = conv.utterances[1:]
    assert p.parent_id == conv.root().id and p.metadata["source_parent_id"] == "t1_absent"
    assert p.metadata["orphan_reparented"]
    assert c.parent_id == p.id and c.metadata["parent_inferred_from_tree"]
    assert c.depth == 2 and c.metadata["depth"] == 99
    assert len(conv.metadata["structure_repairs"]) == 2
    assert conv.metadata["archive_completeness"] == "incomplete"


def test_flat_unordered_deep_chain_uses_explicit_parents(thread):
    thread["comments"] = [
        {"id": f"c{i}", "parent_id": f"t1_c{i - 1}" if i else "t3_abc123", "body": "Python game"}
        for i in reversed(range(1500))
    ]
    thread["post"]["num_comments"] = 1500
    conv = adapt_reddit_thread(thread)
    ordered = list(conv.traverse())
    assert len(ordered) == 1501 and ordered[-1].depth == 1500
    assert ordered[-1].source_id == "c1499"
    assert analyze(conv, top_k=1).summary


def test_deep_nested_tree_normalizes_iteratively(thread, tmp_path):
    replies = []
    for i in reversed(range(1200)):
        replies = [
            {
                "kind": "t1",
                "data": {
                    "id": f"n{i}",
                    "parent_id": f"t1_n{i - 1}" if i else "t3_abc123",
                    "body": "Learning Python",
                    "replies": replies,
                },
            }
        ]
    thread["comments"] = replies
    thread["post"]["num_comments"] = 1200
    assert list(adapt_reddit_thread(thread).traverse())[-1].depth == 1200
    path = tmp_path / "too-nested.json"
    path.write_text("[" * 2000 + "0" + "]" * 2000)
    # Decoder nesting bounds vary by Python version. Either its nesting guard
    # or the non-conversation shape check must reject this unsupported input.
    with pytest.raises(ValueError):
        load_conversations(path)


def test_prefixed_ids_and_supplied_full_permalink(thread):
    thread["post"]["id"] = "t3_abc123"
    comments(thread)[0]["id"] = "t1_aaa"
    comments(thread)[0]["permalink"] = (
        "https://old.reddit.com/r/learnpython/comments/abc123/question/aaa/"
    )
    conv = adapt_reddit_thread(thread)
    assert conv.source_id == "t3_abc123" and conv.utterances[1].source_id == "t1_aaa"
    assert analyze(conv).evidence["reddit:t1_aaa"].source_url.startswith("https://old.reddit.com/")


@pytest.mark.parametrize(
    "permalink",
    [
        None,
        "/r/learnpython/comments/other/title/aaa/",
        "https://evil.org/comments/abc123/title/aaa/",
        "/r/learnpython/comments/abc123/title/wrong/",
    ],
)
def test_missing_or_mismatched_comment_links_are_not_invented(thread, permalink):
    comments(thread)[0]["permalink"] = permalink
    conv = adapt_reddit_thread(thread)
    assert analyze(conv).evidence["reddit:t1_aaa"].source_url is None


def test_nested_reply_arrays_and_empty_thread_are_supported(thread):
    parent, child = comments(thread)
    parent["replies"] = [child]
    thread["comments"] = [parent]
    assert adapt_reddit_thread(thread).utterances[-1].depth == 2
    thread["comments"] = []
    thread["post"]["num_comments"] = 0
    assert len(adapt_reddit_thread(thread).utterances) == 1


def test_collapsed_nodes_and_count_mismatch_are_not_fabricated_comments(thread):
    thread["comments"].append({"kind": "more", "data": {"children": ["missing"], "count": 1}})
    thread["post"]["num_comments"] = 3
    conv = adapt_reddit_thread(thread)
    assert len(conv.utterances) == 3
    assert conv.metadata["collapsed_comments"][0]["children"] == ["missing"]
    assert set(conv.metadata["incompleteness_reasons"]) == {
        "collapsed_comments",
        "archived_comment_count_mismatch",
    }


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "prefixed-duplicate",
        "cycle",
        "self-parent",
        "other-thread",
        "other-root",
        "bad-id",
        "bad-parent",
        "bad-time",
        "bad-body",
        "bad-score",
        "bad-author",
        "bad-replies",
        "bad-node",
        "missing-root",
        "missing-comments",
    ],
)
def test_malformed_records_fail_explicitly(thread, case):
    parent, child = comments(thread)
    if case == "duplicate":
        child["id"] = parent["id"]
    elif case == "prefixed-duplicate":
        child["id"] = "t1_aaa"
    elif case == "cycle":
        parent["parent_id"] = "t1_bbb"
    elif case == "self-parent":
        parent["parent_id"] = "t1_aaa"
    elif case == "other-thread":
        child["link_id"] = "t3_other"
    elif case == "other-root":
        child["parent_id"] = "t3_other"
    elif case == "bad-id":
        parent["id"] = "../oops"
    elif case == "bad-parent":
        parent["parent_id"] = "bareid"
    elif case == "bad-time":
        child["created_utc"] = "NaN"
    elif case == "bad-body":
        child["body"] = {"text": "oops"}
    elif case == "bad-score":
        child["score"] = True
    elif case == "bad-author":
        child["author"] = []
    elif case == "bad-replies":
        parent["replies"] = "not a listing"
    elif case == "bad-node":
        thread["comments"] = [{"kind": "t1", "data": []}]
    elif case == "missing-root":
        thread.pop("post")
    elif case == "missing-comments":
        thread.pop("comments")
    with pytest.raises(ValueError):
        adapt_reddit_thread(thread)


def test_comment_limit_rejects_without_truncating(thread):
    with pytest.raises(ValueError, match="limit"):
        adapt_reddit_thread(thread, max_comments=1)


@pytest.mark.parametrize(
    "payload", ["", "not JSON", '{"post":', "[1]", "{}", '{"post":{},"post":{}}', "null"]
)
def test_invalid_file_inputs_fail(tmp_path, payload):
    path = tmp_path / "invalid.json"
    path.write_text(payload)
    with pytest.raises(ValueError):
        load_conversations(path)


def test_file_resource_limits_and_duplicate_conversations(thread, tmp_path, monkeypatch):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps([thread, thread]))
    with pytest.raises(ValueError, match="Duplicate conversation"):
        load_conversations(path)
    path.write_text(json.dumps([thread] * 101))
    with pytest.raises(ValueError, match="100"):
        load_conversations(path)
    from discussion_intelligence import ingestion

    monkeypatch.setattr(ingestion, "MAX_RESPONSE_BYTES", 10)
    with pytest.raises(ValueError, match="16 MiB"):
        load_conversations(path)


@pytest.mark.parametrize(
    "value",
    [
        "abc123",
        "t3_abc123",
        "https://redd.it/abc123",
        "https://www.reddit.com/r/Python/comments/abc123/a_title/",
        "https://old.reddit.com/comments/abc123/title/aaa/?context=3#anchor",
    ],
)
def test_parse_supported_submission_sources(value):
    assert scraper.parse_submission_id(value) == "abc123"


@pytest.mark.parametrize(
    "value",
    [
        "",
        "t1_abc123",
        "https://reddit.com.evil.org/comments/abc123",
        "https://www.reddit.com@evil.org/comments/abc123",
        "https://user@reddit.com/comments/abc123",
        "file:///etc/passwd",
        "https://reddit.com:443/comments/abc123",
        "https://reddit.com/r/python/s/shared",
        "https://reddit.com/comments/%61bc123",
        "a" * 2049,
    ],
)
def test_rejects_unsupported_or_unsafe_sources(value):
    with pytest.raises(ValueError):
        scraper.parse_submission_id(value)


def test_mock_successful_single_thread_and_pipeline(thread, monkeypatch):
    calls = []

    def respond(request, timeout):
        calls.append((request.full_url, timeout))
        data = [thread["post"]] if "/posts/ids?" in request.full_url else thread["comments"]
        return io.BytesIO(json.dumps({"data": data}).encode())

    monkeypatch.setattr(scraper, "_open", respond)
    raw = scraper.fetch_single_thread("https://redd.it/abc123", timeout=3, limit=10)
    report = analyze(adapt_reddit_thread(raw))
    assert len(calls) == 2 and all(timeout == 3 for _, timeout in calls)
    assert calls[0][0] == scraper.BASE + "/posts/ids?ids=abc123"
    assert "limit=10" in calls[1][0] and "start_depth=10" in calls[1][0]
    assert report.components["retrieval"].state == "available"


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timeout"),
        URLError("offline"),
        HTTPError("fixed endpoint", 503, "unavailable", {}, None),
    ],
)
def test_transient_network_failures_are_bounded(monkeypatch, error):
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise error

    monkeypatch.setattr(scraper, "_open", fail)
    with pytest.raises(scraper.ArcticShiftError):
        scraper.fetch_single_thread("abc123")
    assert len(calls) == 3


@pytest.mark.parametrize("code", [302, 403, 404, 429])
def test_unavailable_restricted_redirect_and_long_rate_limit_fail(monkeypatch, code):
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise HTTPError("fixed endpoint", code, "unavailable", {"Retry-After": "120"}, None)

    monkeypatch.setattr(scraper, "_open", fail)
    with pytest.raises(scraper.ArcticShiftError, match=f"HTTP {code}"):
        scraper.fetch_single_thread("abc123")
    assert len(calls) == 1
    assert (
        scraper._NoRedirect().redirect_request(None, None, 302, "", {}, "http://evil.org") is None
    )


@pytest.mark.parametrize(
    "data",
    [b"not json", b'{"error":"not available"}', b'{"data":[]}', b'{"data":[{"id":"other"}]}'],
)
def test_invalid_or_unavailable_archive_responses(monkeypatch, data):
    monkeypatch.setattr(scraper, "_open", lambda *a, **kw: io.BytesIO(data))
    with pytest.raises(scraper.ArcticShiftError):
        scraper.fetch_single_thread("abc123")


def test_retry_can_recover_and_resource_bounds_apply(thread, monkeypatch):
    calls = []

    def respond(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError()
        return io.BytesIO(json.dumps({"data": [thread["post"]]}).encode())

    monkeypatch.setattr(scraper, "_open", respond)
    assert scraper._request_data("posts/ids", {"ids": "abc123"})[0]["id"] == "abc123"
    assert len(calls) == 2
    monkeypatch.setattr(scraper, "MAX_RESPONSE_BYTES", 5)
    with pytest.raises(scraper.ArcticShiftError, match="16 MiB"):
        scraper._request_data("posts/ids", {"ids": "abc123"})
    for kw in ({"limit": 25001}, {"timeout": 100}, {"retries": 5}):
        with pytest.raises(ValueError):
            scraper.fetch_single_thread("abc123", **kw)
    with pytest.raises(ValueError, match="endpoint"):
        scraper._request_data("https://evil.org/", {})


def test_cli_raw_reports_and_exact_source_citations(thread, tmp_path):
    path = tmp_path / "thread.json"
    path.write_text(json.dumps(thread))
    conv = load_conversations(path)[0]
    report = analyze(conv)
    originals = {u.id: u for u in conv.utterances}
    for point in report.summary + [p for s in report.sections for p in s.points]:
        for uid in point.evidence_ids:
            assert uid in originals
            assert point.text in usable_text(originals[uid].text)
            assert report.evidence[uid].source_id == originals[uid].source_id
    for format in ("json", "markdown"):
        output = tmp_path / f"report.{format}"
        assert (
            main(
                [
                    "--input",
                    str(path),
                    "--input-format",
                    "reddit",
                    "--format",
                    format,
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        assert "reddit:t1_aaa" in output.read_text()
    evidence = json.loads((tmp_path / "report.json").read_text())["evidence"]
    assert evidence["reddit:t1_aaa"]["source_url"].endswith("/aaa/")
    assert "url" not in conv.root().metadata  # Outbound URL must not override the permalink.
    assert conv.root().metadata["original_url"] == "https://example.org/an-outbound-link"


def test_cli_reference_and_canonical_compatibility(tmp_path, capsys):
    sample = ROOT / "data/coarse-discourse-reference-sample.jsonl"
    assert main(["--input", str(sample), "--query", "RAID data drives", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"][0]["evidence_ids"] == [
        "reddit:t1_c6fwalq"
    ]
    canonical = tmp_path / "canonical.json"
    canonical.write_text(load_conversations(sample)[0].model_dump_json())
    assert main(["--input", str(canonical), "--canonical"]) == 0
    assert main(["--input", str(canonical)]) == 0


def test_cli_network_opt_in_and_incomplete_warning(thread, monkeypatch, capsys):
    thread["post"]["num_comments"] = 5

    def respond(request, **kwargs):
        data = [thread["post"]] if "/posts/ids?" in request.full_url else thread["comments"]
        return io.BytesIO(json.dumps({"data": data}).encode())

    monkeypatch.setattr(scraper, "_open", respond)
    assert main(["--reddit", "abc123", "--format", "json"]) == 0
    result = capsys.readouterr()
    assert "incomplete archive" in result.err
    assert json.loads(result.out)["conversation_id"] == "reddit:t3_abc123"


@pytest.mark.parametrize(
    "args",
    [
        ["--input", "x", "--reddit", "abc"],
        ["--reddit", "abc", "--canonical"],
        ["--input", "x", "--canonical", "--input-format", "reddit"],
        ["--reddit", "abc", "--conversation-index", "-1"],
    ],
)
def test_cli_argument_conflicts_fail_before_network(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
