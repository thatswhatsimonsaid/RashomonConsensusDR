#!/bin/bash
# Export, score, and plot one finished manuscript results directory.
# Usage: postprocess.sh results_dir archive_dir figure_prefix
set -euo pipefail
SRC="$1"
DEST="$2"
PREFIX="$3"
export R_LIBS_USER=/home/ubuntu/R/library
export RENV_CONFIG_AUTOLOADER_ENABLED=false
ROOT=/agent/repos/RashomonConsensusDR
PY=/home/ubuntu/comds-py/bin/python
Rscript "$ROOT/research/checkpoint17b/export_embeddings.R" "$SRC" "$DEST"
Rscript "$ROOT/research/checkpoint17b/dump_tuning.R" "$SRC" "$DEST/locomds_tuning.csv"
Rscript "$ROOT/research/checkpoint17b/authors_eval.R" "$DEST" "$DEST/authors_eval.csv"
"$PY" "$ROOT/research/checkpoint17b/plot_gallery.py" --dir "$DEST" --out "$ROOT/research/checkpoint17b/figures/${PREFIX}_main.png"
"$PY" "$ROOT/research/checkpoint17b/plot_gallery.py" --dir "$DEST" --all-inputs --out "$ROOT/research/checkpoint17b/figures/${PREFIX}_gallery.png"
if [[ -f "$DEST/latent_t_height.csv" ]]; then
  PYTHONPATH="$ROOT/redr" /home/ubuntu/rashomon-venv/bin/python \
    "$ROOT/research/checkpoint17b/score_intrinsic.py" \
    --dir "$DEST" --out "$DEST/redr_diagnostic.csv"
fi
if [[ -f "$SRC/all_plots.pdf" ]]; then
  pdftoppm -png -r 100 "$SRC/all_plots.pdf" "$ROOT/research/checkpoint17b/figures/${PREFIX}_authors"
fi
echo "postprocess done $PREFIX"
