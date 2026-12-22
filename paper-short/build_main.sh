#!/bin/sh
# Build liquid-reputation-main.pdf, the arXiv version: main body and a focused appendix (sections-app/), with pdflatex + bibtex.
# Cross-references between the arXiv version and the supplement read each other's .aux: run build_supp.sh, build_main.sh, then build_supp.sh again for a clean build.
# usage: sh build_main.sh       (pdflatex/bibtex on PATH, or TinyTeX in ~/Library/TinyTeX)
set -e
cd "$(dirname "$0")"
# Reproducible PDFs: fixed CreationDate/ModDate and \today (override SOURCE_DATE_EPOCH to change the build date).
: "${SOURCE_DATE_EPOCH:=1797292800}"; FORCE_SOURCE_DATE=1; export SOURCE_DATE_EPOCH FORCE_SOURCE_DATE
command -v pdflatex >/dev/null || PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"
MAIN=liquid-reputation-main
python3 make_main_parts.py >/dev/null
python3 make_app_parts.py >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error "$MAIN" >/dev/null
bibtex "$MAIN" >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error "$MAIN" >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error "$MAIN" >/dev/null
grep -E "Warning|undefined|Overfull" "$MAIN.log" || echo "no warnings"
grep -E "^Warning" "$MAIN.blg" || true
echo "built $MAIN.pdf ($(pdfinfo "$MAIN.pdf" 2>/dev/null | awk '/Pages/{print $2}') pages)"
