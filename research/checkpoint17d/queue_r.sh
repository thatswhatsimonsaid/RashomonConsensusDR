#!/bin/bash
# Resume-safe R queue. Tuned LoCoMDS is limited to the shared draws.
set -u
cd /agent/repos/RashomonConsensusDR
export R_LIBS_USER=/home/ubuntu/R/library
export RENV_CONFIG_AUTOLOADER_ENABLED=false
LOG=research/checkpoint17d/work/r_queue.log
run() {
  echo "START $* $(date -u +%H:%M:%S)" | tee -a "$LOG"
  Rscript research/checkpoint17d/run_r.R "$@" >> "$LOG" 2>&1 || echo "FAIL $* exit $?" | tee -a "$LOG"
  echo "END $* $(date -u +%H:%M:%S)" | tee -a "$LOG"
}
SUBSETS="unrestricted cutoff random_00 random_01 random_02 random_03 random_04 random_05 random_06 random_07 random_08 random_09"
SHARED="unrestricted cutoff random_00 random_01 random_02"
# The long grid goes first so a later interruption still keeps it.
for subset in unrestricted cutoff random_00 random_01 random_02; do
  run locomds_tuned "$subset"
done
for subset in $SUBSETS; do
  run comds "$subset"
  run locomds_fixed "$subset"
  run locomds_pilot_cell "$subset"
done
# Rashomon is a selection condition, not a random draw. Meta-Spec and Multi-SNE
# were not copied from Checkpoint 17C, so they run here. CoMDS and LoCoMDS on
# this subset already have embedding.csv and are skipped by run_r.R.
for subset in rashomon $SHARED; do
  run metaspec "$subset"
  run multisne "$subset"
done
# Extend Meta-Spec and Multi-SNE only when the first six-embedding fit was under 60 seconds.
python3 - <<'PY'
import pathlib, re, sys
root = pathlib.Path("research/checkpoint17d/work/outputs")
def seconds(method):
    text = (root / method / "random_00" / "record.txt").read_text()
    match = re.search(r"seconds\s+([0-9.]+)", text)
    return float(match.group(1)) if match else 1e9
meta = seconds("metaspec")
multi = seconds("multisne")
path = pathlib.Path("research/checkpoint17d/work/extend_draws.txt")
lines = []
if meta < 60:
    lines.append("metaspec")
if multi < 60:
    lines.append("multisne")
path.write_text("\n".join(lines) + ("\n" if lines else ""))
print("extend", lines, "metaspec", meta, "multisne", multi)
PY
if grep -qx metaspec research/checkpoint17d/work/extend_draws.txt; then
  for subset in random_03 random_04 random_05 random_06 random_07 random_08 random_09; do
    run metaspec "$subset"
  done
fi
if grep -qx multisne research/checkpoint17d/work/extend_draws.txt; then
  for subset in random_03 random_04 random_05 random_06 random_07 random_08 random_09; do
    run multisne "$subset"
  done
fi
echo QUEUE_DONE | tee -a "$LOG"
