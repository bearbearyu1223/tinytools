#!/usr/bin/env bash
# Link post 11's seed runs (runs/<run>/outputs/{epgrpo,epsft,epscore}/<label>) into
# outputs/ so `tinytools ep-report` reads all 12 experiments in one place. Symlinks only:
# nothing is copied or changed, and each label comes from exactly one run (the script
# stops if two runs hold the same label). seed2-sft's scorings come from
# post11-seed2-sft-rescore (the original run's scorings were lost; see runs/ledger.csv).
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS=(
  2026-12-12-post11-seed1-rl 2026-12-12-post11-seed1-control-2
  2026-12-12-post11-seed1-sft 2026-12-13-post11-seed1-sftrl
  2026-12-13-post11-seed2-rl 2026-12-13-post11-seed2-control
  2026-12-13-post11-seed2-sft 2026-12-13-post11-seed2-sft-rescore 2026-12-13-post11-seed2-sftrl
  2026-12-13-post11-seed3-rl 2026-12-13-post11-seed3-control
  2026-12-14-post11-seed3-sft 2026-12-14-post11-seed3-sftrl
)

n=0
for run in "${RUNS[@]}"; do
  for kind in epgrpo epsft epscore; do
    src="runs/$run/outputs/$kind"
    [ -d "$src" ] || continue
    mkdir -p "outputs/$kind"
    for d in "$src"/*/; do
      label=$(basename "$d")
      dst="outputs/$kind/$label"
      target="../../$src/$label"
      if [ -L "$dst" ]; then
        [ "$(readlink "$dst")" = "$target" ] && continue
        echo "gather: $dst already links to $(readlink "$dst"), not $target" >&2; exit 1
      fi
      [ -e "$dst" ] && { echo "gather: $dst exists and is not a link" >&2; exit 1; }
      ln -s "$target" "$dst"
      n=$((n + 1))
    done
  done
done
echo "gather: $n links made under outputs/{epgrpo,epsft,epscore}"
