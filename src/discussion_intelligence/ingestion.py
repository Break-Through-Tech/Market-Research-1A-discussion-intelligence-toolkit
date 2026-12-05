"""Public input dispatch, shared by the CLI and combined demonstration."""

import json
import sys
from pathlib import Path

from artifacts.schema import Conversation
from utils.reddit_scraper import MAX_RESPONSE_BYTES, fetch_single_thread

from .reddit import adapt_reddit_thread
from .sample import adapt_reference
from .validation import validate_conversation

MAX_CONVERSATIONS = 100
INPUT_FORMATS = ("auto", "reference", "canonical", "reddit")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key}")
        result[key] = value
    return result


def load_conversations(path: str | Path, *, input_format: str = "auto") -> list[Conversation]:
    """Read bounded UTF-8 JSON or JSONL; reject malformed records without skipping.

    Supports the reference format, canonical Conversation objects, and Sonia's
    raw {post, comments} format. JSON arrays and JSONL may contain multiple
    conversations. Deep flat reply chains are supported; JSON nesting beyond
    the interpreter decoder limit raises a clear input error.
    """
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"Unsupported input format: {input_format}")
    with Path(path).open("rb") as stream:
        payload = stream.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("Input exceeds 16 MiB; select a smaller discussion export")
    try:
        text = payload.decode("utf-8-sig")
        try:
            parsed = json.loads(text, object_pairs_hook=_unique_keys)
            records = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            records = []
            for number, line in enumerate(text.splitlines(), 1):
                if line.strip():
                    try:
                        records.append(json.loads(line, object_pairs_hook=_unique_keys))
                    except ValueError as exc:
                        raise ValueError(f"Invalid JSON/JSONL at {path}:{number}: {exc}") from exc
                    if len(records) > MAX_CONVERSATIONS:
                        raise ValueError("Input exceeds 100 conversations")
    except (UnicodeError, RecursionError) as exc:
        raise ValueError("Input must be UTF-8 JSON/JSONL within the JSON nesting limit") from exc
    if not records or len(records) > MAX_CONVERSATIONS:
        raise ValueError("Input must contain between 1 and 100 conversations")
    conversations = []
    seen = set()
    for index, record in enumerate(records):
        try:
            if not isinstance(record, dict):
                raise ValueError("Each conversation must be an object")
            kind = input_format
            if kind == "auto":
                if "post" in record:
                    kind = "reddit"
                elif "speakers" in record and "utterances" in record:
                    kind = "canonical"
                elif record.get("source") == "convokit:reddit-coarse-discourse-corpus":
                    kind = "reference"
                else:
                    raise ValueError(
                        "Unsupported input; expected a canonical, reference, or raw Reddit thread"
                    )
            if kind == "canonical":
                conv = validate_conversation(Conversation.model_validate(record))
            elif kind == "reference":
                conv = adapt_reference(record)
            else:
                conv = adapt_reddit_thread(record)
            if conv.id in seen:
                raise ValueError(f"Duplicate conversation ID: {conv.id}")
            seen.add(conv.id)
            conversations.append(conv)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise ValueError(
                f"Invalid {input_format} conversation at {path}, record {index + 1}: {exc}"
            ) from exc
    return conversations


def add_input_arguments(parser, *, required=True):
    source = parser.add_mutually_exclusive_group(required=required)
    source.add_argument("--input", type=Path, help="Reference, canonical, or raw Reddit JSON/JSONL")
    source.add_argument(
        "--reddit",
        metavar="URL_OR_ID",
        help="Retrieve one discussion from Arctic Shift (network opt-in)",
    )
    parser.add_argument("--input-format", choices=INPUT_FORMATS, default="auto")
    parser.add_argument(
        "--canonical", action="store_true", help="Compatibility alias for --input-format canonical"
    )


def conversations_from_args(args, *, default_input=None):
    kind = args.input_format
    if args.canonical:
        if kind not in {"auto", "canonical"}:
            raise ValueError("--canonical conflicts with --input-format")
        kind = "canonical"
    if args.reddit:
        if kind not in {"auto", "reddit"}:
            raise ValueError("--reddit cannot be combined with canonical/reference input options")
        conversations = [adapt_reddit_thread(fetch_single_thread(args.reddit))]
    else:
        conversations = load_conversations(args.input or default_input, input_format=kind)
    for conv in conversations:
        if conv.metadata.get("archive_completeness") == "incomplete":
            print(
                f"Warning: {conv.id}: incomplete archive: "
                + ", ".join(conv.metadata["incompleteness_reasons"]),
                file=sys.stderr,
            )
    return conversations
