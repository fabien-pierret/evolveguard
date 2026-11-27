#!/usr/bin/env python3
"""Standalone Hermes Skill runner for EvolveGuard (wraps `evolveguard` CLI cleanly)."""

from __future__ import annotations

import sys
from pathlib import Path

# Support both installed `evolveguard` package and local repo fallback
try:
    from evolveguard.cli import main as eg_main
except ImportError:
    repo_src = Path(__file__).resolve().parents[3] / "evolveguard" / "src"
    if repo_src.exists():
        sys.path.insert(0, str(repo_src))
    from evolveguard.cli import main as eg_main


def main() -> int:
    if len(sys.argv) < 2:
        return eg_main(["--help"])
    cmd = sys.argv[1]
    rest = sys.argv[2:]
    alias = {"run": "audit-run", "csv": "audit-csv", "numerai": "numerai-run"}.get(cmd, cmd)
    return eg_main([alias, *rest])


if __name__ == "__main__":
    sys.exit(main())
