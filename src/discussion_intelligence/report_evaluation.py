"""Objective source checks and blank human-review worksheets, not human ratings."""

import csv
import re
from collections import Counter
from pathlib import Path

from .validation import usable_text, validate_conversation


def audit_report(conversation, report):
    conv = validate_conversation(conversation)
    originals = {u.id: u for u in conv.utterances}
    errors = []
    for uid, e in report.evidence.items():
        u = originals.get(uid)
        if u is None or not usable_text(u.text, u.is_deleted):
            errors.append(f"Unknown/unusable evidence: {uid}")
            continue
        expected = (
            u.source_id,
            u.conversation_id,
            u.parent_id,
            u.speaker_id,
            u.text,
            usable_text(u.text),
            u.metadata.get("url") or u.metadata.get("source_url"),
            conv.url,
            None if u.metadata.get("timestamp_missing") else u.created_at,
        )
        if (
            e.source_id,
            e.conversation_id,
            e.parent_id,
            e.speaker_id,
            e.text,
            e.text_clean,
            e.source_url,
            e.conversation_url,
            e.created_at,
        ) != expected:
            errors.append(f"Source identity/text/link drift: {uid}")
    # Summary references are intentionally repeated in JSON sections. Audit
    # unique claims rather than calling those repeated references hallucinations.
    points = (
        report.summary
        + report.agreements
        + report.disagreements
        + report.questions
        + [p for s in report.sections for p in s.points]
    )
    claims = {(p.text, tuple(p.evidence_ids)) for p in points}
    citations = 0
    for text, ids in claims:
        for uid in ids:
            citations += 1
            u = originals.get(uid)
            if u is None or text not in usable_text(u.text, u.is_deleted):
                errors.append(f"Quotation not supported by source: {uid}")
    body = report.to_markdown().split("## Source evidence", 1)[0]
    blocks = []
    current = []
    for line in body.splitlines() + [""]:
        if line.startswith(">"):
            current.append(line.removeprefix(">").strip())
        elif current:
            # Source anchor lines vary; compare the visible quotation lines.
            quote = " ".join(x for x in current if x and not x.startswith("Source:"))
            quote = re.sub(r"\s+", " ", quote)
            blocks.append(quote)
            current = []
    repeats = sum(n - 1 for n in Counter(blocks).values() if n > 1)
    return {
        "conversation_id": conv.id,
        "evidence_checked": len(report.evidence),
        "unique_claims": len(claims),
        "citations_checked": citations,
        "source_and_quote_errors": errors,
        "all_source_checks_passed": not errors,
        "main_body_quote_blocks": len(blocks),
        "exact_repeated_quote_blocks": repeats,
        "human_usefulness": None,
        "human_semantic_redundancy": None,
        "scope": "Automated identity/substring/exact-duplicate checks; not truth, semantic support or human usefulness.",
    }


def write_human_worksheets(output: Path, judgments, retrieval_results, report_files):
    """Pool candidates without backend/rank labels; all reviewer fields blank."""
    cases = {c.id: c for c in judgments.cases}
    pool = {(c.id, item.id) for c in judgments.cases for item in c.relevant}
    for result in retrieval_results:
        for row in result["cases"]:
            for hit in row["returned"]:
                pool.add((row["id"], hit["id"]))
    with (output / "human-relevance.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case_id",
                "conversation_id",
                "query",
                "candidate_id",
                "reviewer",
                "relevance_0_1_2",
                "citation_semantically_supports_query",
                "notes",
            ]
        )
        for case_id, uid in sorted(pool):
            case = cases[case_id]
            writer.writerow([case_id, case.conversation_id, case.query, uid, "", "", "", ""])
    with (output / "human-reports.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "report_file",
                "reviewer",
                "usefulness_1_to_5",
                "redundancy_1_to_5",
                "important_omissions",
                "notes",
            ]
        )
        for path in report_files:
            writer.writerow([str(path), "", "", "", "", ""])
