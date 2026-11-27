#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Sync latest 300 DPI figures from ../sim/figures/
mkdir -p figures
cp -f ../sim/figures/fig*.png figures/

# Compile camera-ready PDF via tectonic (XeTeX + BibTeX automatic passes)
/opt/homebrew/bin/tectonic --keep-intermediates main.tex
cp -f main.pdf EvolveGuard_Preprint_Pierret_2026.pdf

# Build arXiv/Zenodo source archive (including .bbl so arXiv builds cleanly without bibtex)
rm -f EvolveGuard_arXiv_submission.tar.gz
tar -czf EvolveGuard_arXiv_submission.tar.gz main.tex main.bbl references.bib figures/

echo "Compiled: $DIR/EvolveGuard_Preprint_Pierret_2026.pdf ($(du -h EvolveGuard_Preprint_Pierret_2026.pdf | awk '{print $1}'))"
echo "Archive : $DIR/EvolveGuard_arXiv_submission.tar.gz ($(du -h EvolveGuard_arXiv_submission.tar.gz | awk '{print $1}'))"
