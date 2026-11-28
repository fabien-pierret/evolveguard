#!/usr/bin/env python3
"""Verify lean/EvolveGuardCore.lean compiles with 0 sorry and standard kernel axioms only."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_FILE = ROOT / "lean" / "EvolveGuardCore.lean"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def find_lean() -> str:
    for cand in [shutil.which("lean"), "/opt/homebrew/bin/lean", str(Path.home() / ".elan" / "bin" / "lean")]:
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError("Lean 4 binary not found on PATH, /opt/homebrew/bin/lean, or ~/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments and -- line comments cleanly
    out = []
    i, n, depth = 0, len(src), 0
    while i < n:
        if depth == 0 and src[i:i+2] == "--":
            j = src.find("\n", i)
            i = n if j == -1 else j
            continue
        if src[i:i+2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and src[i:i+2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(src[i])
        i += 1
    return "".join(out)


def main() -> int:
    lean_bin = find_lean()
    src = LEAN_FILE.read_text(encoding="utf-8")
    code_only = strip_lean_comments(src)

    # Static check on non-comment Lean code: zero sorry / custom axiom declarations
    if re.search(r"\bsorry\b", code_only):
        print("FAIL: 'sorry' token found in Lean code", file=sys.stderr)
        return 1
    if re.search(r"^\s*axiom\b", code_only, re.M):
        print("FAIL: custom 'axiom' declaration found in Lean code", file=sys.stderr)
        return 1

    res = subprocess.run([lean_bin, str(LEAN_FILE)], capture_output=True, text=True)
    if res.returncode != 0:
        print("FAIL: Lean compilation failed:\n", res.stdout, res.stderr, file=sys.stderr)
        return res.returncode

    combined = res.stdout + "\n" + res.stderr
    if "sorryAx" in combined:
        print("FAIL: sorryAx detected in #print axioms output!", file=sys.stderr)
        return 1

    axiom_lines = re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", combined)
    if len(axiom_lines) < 14:
        print(f"FAIL: expected >= 14 #print axioms lines, got {len(axiom_lines)}", file=sys.stderr)
        return 1

    for decl, ax_str in axiom_lines:
        axioms = {a.strip() for a in ax_str.split(",") if a.strip()}
        disallowed = axioms - ALLOWED_AXIOMS
        if disallowed:
            print(f"FAIL: {decl} uses disallowed axioms: {disallowed}", file=sys.stderr)
            return 1

    print(f"PASS: {len(axiom_lines)} Lean 4 declarations verified with 0 sorry and standard kernel axioms only ({sorted(ALLOWED_AXIOMS)}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
