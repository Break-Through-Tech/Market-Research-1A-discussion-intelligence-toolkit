"""Analyze local threaded discussion exports or opt in to archived Reddit retrieval."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .ingestion import add_input_arguments, conversations_from_args
from .pipeline import analyze
from .runtime import environment_receipt, prepare_runtime, sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--conversation-index", type=int, default=0, help="Zero-based JSONL record")
    parser.add_argument(
        "--query", help="Retrieve excerpts for this query; otherwise use centroid ranking"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output", type=Path, help="Output file; default is stdout")
    output.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for JSON, Markdown, canonical input and run receipt",
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument(
        "--trusted-bundle",
        type=Path,
        metavar="PATH",
        help="Opt in to loading fitted joblib objects from PATH. Only use trusted files: "
        "pickle/joblib deserialization can execute code.",
    )
    models.add_argument(
        "--trusted-models",
        type=Path,
        help="Opt in to trusted, checksummed local model manifest; hashes do not establish trust",
    )
    parser.add_argument(
        "--retrieval",
        choices=("tfidf", "semantic"),
        help="Default preserves supplied bundle embedder, otherwise TF-IDF",
    )
    parser.add_argument(
        "--llm",
        choices=("none", "gemini", "openai"),
        default="none",
        help="Explicit network opt-in to an existing owner provider",
    )
    parser.add_argument("--llm-model", help="Optional provider model override; requires --llm")
    args = parser.parse_args(argv)
    try:
        if args.conversation_index < 0:
            raise ValueError("conversation-index must be nonnegative")
        if args.output_dir and args.output_dir.exists():
            raise ValueError("output-dir must be a new directory; existing output is preserved")
        if args.llm_model and args.llm == "none":
            raise ValueError("--llm-model requires --llm gemini or openai")
        conversations = conversations_from_args(args)
        if args.conversation_index >= len(conversations):
            raise ValueError(
                f"conversation-index outside input containing {len(conversations)} conversations"
            )
        runtime = prepare_runtime(
            trusted_bundle=args.trusted_bundle,
            trusted_models=args.trusted_models,
            retrieval=args.retrieval,
            llm=args.llm,
            llm_model=args.llm_model,
        )
        conversation = conversations[args.conversation_index]
        report = runtime.apply(
            analyze(
                conversation,
                query=args.query,
                top_k=args.top_k,
                **runtime.components,
            )
        )
        for name, status in runtime.statuses.items():
            print(f"Warning: {name}: {status.detail}", file=sys.stderr)
        result = report.to_json() if args.format == "json" else report.to_markdown()
        if args.output_dir:
            canonical = conversation.model_dump_json(indent=2)
            args.output_dir.mkdir(parents=True)
            (args.output_dir / "conversation.json").write_text(canonical + "\n", encoding="utf-8")
            (args.output_dir / "report.json").write_text(report.to_json() + "\n", encoding="utf-8")
            (args.output_dir / "report.md").write_text(
                report.to_markdown() + "\n", encoding="utf-8"
            )
            receipt = {
                "receipt_version": "1",
                "environment": environment_receipt(),
                "toolkit_code_sha256": {
                    name: sha256(Path(__file__).with_name(name + ".py"))
                    for name in ("cli", "runtime", "pipeline", "reports", "llm_synthesis")
                },
                "conversation_id": conversation.id,
                "canonical_sha256": hashlib.sha256((canonical + "\n").encode()).hexdigest(),
                "query": args.query,
                "top_k": args.top_k,
                "model_provenance": runtime.provenance,
                "llm": args.llm,
                "llm_model": args.llm_model,
                "components": {n: s.model_dump() for n, s in report.components.items()},
                "citation_check": "report serialization validated exact quotation and evidence IDs",
            }
            (args.output_dir / "run.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Reports and receipt: {args.output_dir}")
        elif args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0
