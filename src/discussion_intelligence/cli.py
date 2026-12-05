"""Analyze local threaded discussion exports or opt in to archived Reddit retrieval."""

import argparse
from pathlib import Path

from .bundles import load_trusted_bundle
from .ingestion import add_input_arguments, conversations_from_args
from .pipeline import analyze


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--conversation-index", type=int, default=0, help="Zero-based JSONL record")
    parser.add_argument(
        "--query", help="Retrieve excerpts for this query; otherwise use centroid ranking"
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--output", type=Path, help="Output file; default is stdout")
    parser.add_argument(
        "--trusted-bundle",
        type=Path,
        metavar="PATH",
        help="Opt in to loading fitted joblib objects from PATH. Only use trusted files: "
        "pickle/joblib deserialization can execute code.",
    )
    args = parser.parse_args(argv)
    try:
        if args.conversation_index < 0:
            raise ValueError("conversation-index must be nonnegative")
        conversations = conversations_from_args(args)
        if args.conversation_index >= len(conversations):
            raise ValueError(
                f"conversation-index outside input containing {len(conversations)} conversations"
            )
        components = load_trusted_bundle(args.trusted_bundle) if args.trusted_bundle else {}
        report = analyze(
            conversations[args.conversation_index],
            query=args.query,
            top_k=args.top_k,
            **components,
        )
        result = report.to_json() if args.format == "json" else report.to_markdown()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0
