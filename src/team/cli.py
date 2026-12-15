"""Command line: python -m team "question" --out report.md [--fake]"""
import argparse
import json
import sys

from .demo import EXAMPLE_QUESTION
from .factory import build_config, load_env_file
from .llm import LLMError
from .orchestrator import run
from .render import to_markdown


def main(argv=None):
    ap = argparse.ArgumentParser(prog="team", description="CiteCrew: a multi-agent research team that verifies its citations.")
    ap.add_argument("question", nargs="?", default=EXAMPLE_QUESTION)
    ap.add_argument("--out", default="report.md", help="where to write the markdown report")
    ap.add_argument("--save", help="also save the full result as JSON (e.g. examples/sample_run.json)")
    ap.add_argument("--fake", action="store_true", help="offline: scripted LLM and canned pages, costs nothing")
    ap.add_argument("--flawed", action="store_true", help="with --fake: make the first draft flawed to show the repair loop")
    ap.add_argument("--max-tasks", type=int, default=5)
    ap.add_argument("--budget", type=int, default=120_000, help="total token budget")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    load_env_file()

    def show(event):
        if args.quiet:
            return
        kind = event.get("event") or event.get("kind")
        detail = {k: v for k, v in event.items() if k not in ("t", "event", "kind")}
        print(f"[{event.get('t', '')}] {kind}: {detail}", file=sys.stderr)

    try:
        cfg = build_config(
            mode="fake" if args.fake else "live",
            flawed=args.flawed,
            total_tokens=args.budget,
            max_tasks=args.max_tasks,
            on_event=show,
        )
    except LLMError as exc:
        print(f"error: {exc}\nSet provider keys in .env / the environment, or use --fake.", file=sys.stderr)
        return 2

    result = run(args.question, cfg)
    md = to_markdown(result)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump(result.to_dict(), fh, indent=2)
    v = result.verification
    print(f"status={result.status} verified_ok={v['ok']} counts={v['counts']} tokens={result.budget.get('used')} -> {args.out}")
    return 0 if result.status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
