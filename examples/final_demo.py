"""One shared workflow; defaults to the free, offline reference demonstration."""

import sys
import tempfile
from pathlib import Path

from discussion_intelligence.cli import main

ROOT = Path(__file__).resolve().parents[1]


def demo(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not any(
        a in {"--input", "--reddit"} or a.startswith(("--input=", "--reddit=")) for a in args
    ):
        args += ["--input", str(ROOT / "data/coarse-discourse-reference-sample.jsonl")]
    if not any(
        a in {"--output", "--output-dir"} or a.startswith(("--output=", "--output-dir="))
        for a in args
    ):
        # CLI requires a fresh leaf; keep the parent created by tempfile.
        args += ["--output-dir", str(Path(tempfile.mkdtemp(prefix="final-demo-")) / "run")]
    return main(args)


if __name__ == "__main__":
    raise SystemExit(demo())
