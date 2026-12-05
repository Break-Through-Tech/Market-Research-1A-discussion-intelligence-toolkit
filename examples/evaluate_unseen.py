"""Frozen, source-bound retrieval diagnostics plus separate blank human worksheets."""

import argparse
import json
import re
import sys
from pathlib import Path

from discussion_intelligence import analyze, load_conversations
from discussion_intelligence.report_evaluation import audit_report, write_human_worksheets
from discussion_intelligence.retrieval import EvidenceIndex
from discussion_intelligence.retrieval_evaluation import RetrievalJudgments, evaluate_retrieval
from discussion_intelligence.runtime import prepare_runtime, sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--trusted-models", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("output-dir must be new")
    judgments = RetrievalJudgments.model_validate_json(args.plan.read_text())
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", c.id) for c in judgments.cases):
        parser.error("Case IDs must be safe filename stems")
    if sha256(args.input) != judgments.source_sha256:
        parser.error("Frozen source SHA-256 differs; do not silently relabel a changed export")
    conversations = load_conversations(args.input)
    runtime = prepare_runtime(
        trusted_models=args.trusted_models, retrieval="semantic" if args.trusted_models else "tfidf"
    )
    for name, status in runtime.statuses.items():
        print(f"Warning: {name}: {status.detail}", file=sys.stderr)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "conversations.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in conversations), encoding="utf-8"
    )
    results = [evaluate_retrieval(conversations, judgments, ks=(1, 3, 5))]
    embedder = runtime.components.get("embedder")
    if embedder is not None:
        results.append(
            evaluate_retrieval(
                conversations,
                judgments,
                ks=(1, 3, 5),
                index_factory=lambda c: EvidenceIndex(c, embedder=embedder),
                retriever_name="Gia TextEmbedder/cosine",
            )
        )
    reports = []
    audits = []
    component_states = {}
    sources = {c.id: c for c in conversations}
    for case in judgments.cases:
        report = runtime.apply(
            analyze(sources[case.conversation_id], query=case.query, top_k=5, **runtime.components)
        )
        prefix = args.output_dir / case.id
        prefix.with_suffix(".json").write_text(report.to_json(), encoding="utf-8")
        prefix.with_suffix(".md").write_text(report.to_markdown(), encoding="utf-8")
        reports.append(prefix.with_suffix(".md").name)
        audits.append(audit_report(sources[case.conversation_id], report))
        component_states[case.id] = {n: s.model_dump() for n, s in report.components.items()}
    result = {
        "plan_sha256": sha256(args.plan),
        "source_sha256": sha256(args.input),
        "retrieval": results,
        "report_audits": audits,
        "annotation_status": "agent-drafted relevance proposals; independent human ratings pending",
        "human_judgments_completed": 0,
        "human_usefulness": None,
        "human_redundancy": None,
        "runtime_provenance": runtime.provenance,
        "provisioning_status": {n: s.model_dump() for n, s in runtime.statuses.items()},
        "report_component_states": component_states,
    }
    (args.output_dir / "automated-results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    write_human_worksheets(args.output_dir, judgments, results, reports)
    print(
        json.dumps(
            {
                "retrieval_metrics": [
                    {"backend": r["retriever"], "metrics": r["metrics"]} for r in results
                ],
                "all_source_checks_passed": all(a["all_source_checks_passed"] for a in audits),
                "human_judgments_completed": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
