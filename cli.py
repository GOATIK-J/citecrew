"""Shim so `python cli.py "question"` works from a clone without installing."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from team.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
