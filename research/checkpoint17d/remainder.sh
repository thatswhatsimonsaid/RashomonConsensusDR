#!/bin/bash
# Meta-Spec rerun after sourcing methods-utils.R, then the Multi-SNE draws
# that the timing rule adds. Resume-safe: run_r.R skips an existing embedding.
set -u
cd /agent/repos/RashomonConsensusDR
export R_LIBS_USER=/home/ubuntu/R/library
export RENV_CONFIG_AUTOLOADER_ENABLED=false
LOG=research/checkpoint17d/work/r_remainder.log
run() {
  echo "START $* $(date -u +%H:%M:%S)" | tee -a "$LOG"
  Rscript research/checkpoint17d/run_r.R "$@" >> "$LOG" 2>&1 || echo "FAIL $* exit $?" | tee -a "$LOG"
  echo "END $* $(date -u +%H:%M:%S)" | tee -a "$LOG"
}
run metaspec random_00
python3 - <<'PY'
import pathlib, re
text = pathlib.Path("research/checkpoint17d/work/outputs/metaspec/random_00/record.txt").read_text()
match = re.search(r"seconds\s+([0-9.]+)", text)
seconds = float(match.group(1)) if match else 1e9
path = pathlib.Path("research/checkpoint17d/work/extend_metaspec.txt")
path.write_text("yes\n" if seconds < 60 else "no\n")
print("metaspec random_00 seconds", seconds)
PY
for subset in rashomon unrestricted cutoff random_01 random_02; do
  run metaspec "$subset"
done
if grep -qx yes research/checkpoint17d/work/extend_metaspec.txt; then
  for subset in random_03 random_04 random_05 random_06 random_07 random_08 random_09; do
    run metaspec "$subset"
  done
fi
# Multi-SNE random_00 finished in 45 seconds, under the 60-second rule.
for subset in random_03 random_04 random_05 random_06 random_07 random_08 random_09; do
  run multisne "$subset"
done
echo REMAINDER_DONE | tee -a "$LOG"
