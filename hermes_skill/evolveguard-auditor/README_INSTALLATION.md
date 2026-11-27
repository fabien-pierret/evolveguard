# Installation Guide — `evolveguard-auditor` Skill

## 1. Local Hermes Agent Installation (macOS / Linux)

```zsh
cp -R ./hermes_skill/evolveguard-auditor ~/.hermes/skills/evolveguard-auditor
pip install -e ./evolveguard
```

## 2. Claude Code / Antigravity Installation

Copy `evolveguard-auditor/` into your `.claude/skills/` or `~/.gemini/antigravity/skills/` folder.

## 3. Verification Smoke Test

```zsh
python3 ~/.hermes/skills/evolveguard-auditor/scripts/audit_evolveguard.py run \
  --sharpe 3.2 --T 252 -G 50 -L 10 -B 16 --rho 0.90 --nu 3.0 --json
```

Expected output: `verdict_code: "GENEALOGICAL_MIRAGE"`, `slepian_reversal_detected: true`.
