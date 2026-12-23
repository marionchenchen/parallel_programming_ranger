#!/usr/bin/env bash
# Build report/main.pdf. Uses pdflatex from PATH, or MiKTeX on the Windows side when run in WSL.
# Usage: report/build.sh [tex file without extension, default main]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
name=${1:-main}
if command -v pdflatex >/dev/null; then
  work=$here/build tex=pdflatex bib=bibtex
else
  for bin in /mnt/c/Users/*/AppData/Local/Programs/MiKTeX/miktex/bin/x64 "/mnt/c/Program Files/MiKTeX/miktex/bin/x64"; do
    [[ -x $bin/pdflatex.exe ]] && break
  done
  [[ -x $bin/pdflatex.exe ]] || { echo "ERROR: no pdflatex found"; exit 1; }
  # MiKTeX cannot run inside a WSL path, so build in the Windows temp folder.
  work=$(wslpath "$(cd /mnt/c && cmd.exe /c 'echo %TEMP%' 2>/dev/null | tr -d '\r')")/ranger-report
  tex="$bin/pdflatex.exe" bib="$bin/bibtex.exe"
fi
mkdir -p "$work"
cp -r "$here"/*.tex "$here"/*.bib "$here"/figures "$here"/tables "$work"/
cd "$work"
run() { "$tex" -interaction=nonstopmode -halt-on-error "$name.tex" >"$name.build.txt" 2>&1 || { grep -aA4 '^!' "$name.build.txt" | head -30; exit 1; }; }
run
if grep -q '\\citation' "$name.aux"; then "$bib" "$name" | grep -iE 'warning|error' || true; run; fi
run
cp "$name.pdf" "$here/"
grep -aE 'Overfull|undefined|multiply|Output written' "$name.log" || true
