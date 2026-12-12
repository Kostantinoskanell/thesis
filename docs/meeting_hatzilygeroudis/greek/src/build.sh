#!/bin/sh
# Build paper_el.pdf (run from docs/meeting_hatzilygeroudis/greek/). Needs MiKTeX/TeX Live xelatex + bibtex.
set -e
xelatex -interaction=nonstopmode paper_el.tex > build.log 2>&1 || true
bibtex paper_el >> build.log 2>&1 || true
xelatex -interaction=nonstopmode paper_el.tex >> build.log 2>&1 || true
xelatex -interaction=nonstopmode paper_el.tex >> build.log 2>&1
rm -f paper_el.aux paper_el.out paper_el.blg paper_el.toc paper_el.bbl paper_el.log build.log
