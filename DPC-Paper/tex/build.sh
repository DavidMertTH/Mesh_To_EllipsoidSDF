#!/bin/bash
# Builds paper.pdf into build/. BIBINPUTS: BibTeX runs in the output folder.
cd "$(dirname "$0")"
export BIBINPUTS="$(pwd -W 2>/dev/null || pwd);"
latexmk -pdf -interaction=nonstopmode -outdir=build paper.tex > build/run.log 2>&1
echo "latexmk exit $?"
echo "undefined citations: $(grep -c 'Citation.*undefined' build/paper.log)"
echo "undefined references: $(grep -c 'Reference.*undefined' build/paper.log)"
echo "overfull boxes: $(grep -c 'Overfull' build/paper.log)"
grep "Output written" build/paper.log
# Supplement (reads build/paper.aux for references to the paper, so it is built second)
latexmk -pdf -interaction=nonstopmode -outdir=build supplement.tex > build/sup_run.log 2>&1
echo "supplement: latexmk exit $?, undefined references: $(grep -c 'Reference.*undefined' build/supplement.log)"
grep "Output written" build/supplement.log
