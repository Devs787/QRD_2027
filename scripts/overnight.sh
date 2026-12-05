#!/usr/bin/env bash
# Overnight batch: cross-market replication + the RQ4 sensitivity grid.
#
# Launched detached, so it survives the session that started it. Everything writes to
# results/ and to logs/overnight/. Read it back in the morning with:
#     python scripts/overnight_summary.py
#
# Hold-out windows stay sealed in every config (holdout: true). Nothing here touches them.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=logs/overnight
mkdir -p "$LOG"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
echo "$(stamp) START" > "$LOG/_progress.txt"

run_market() {
  local m=$1
  echo "$(stamp) [$m] pairs start" >> "$LOG/_progress.txt"
  $PY scripts/pairs_report.py   --config "configs/$m.yaml" > "$LOG/pairs_$m.log"   2>&1
  echo "$(stamp) [$m] pairs done rc=$? ; walkforward start" >> "$LOG/_progress.txt"
  $PY scripts/run_walkforward.py --config "configs/$m.yaml" > "$LOG/wf_$m.log"     2>&1
  echo "$(stamp) [$m] walkforward done rc=$?" >> "$LOG/_progress.txt"
}

# --- Track 1: four new markets, in parallel (pair selection is single-threaded) -----
for m in ftse tsx dax asx; do run_market "$m" & done
wait
echo "$(stamp) TRACK1 (new markets) COMPLETE" >> "$LOG/_progress.txt"

# --- Track 2: RQ4 sensitivity on the two primary markets ----------------------------
for m in india us; do
  echo "$(stamp) [$m] sensitivity start" >> "$LOG/_progress.txt"
  $PY scripts/run_sensitivity.py --config "configs/$m.yaml" > "$LOG/sens_$m.log" 2>&1
  echo "$(stamp) [$m] sensitivity done rc=$?" >> "$LOG/_progress.txt"
done
echo "$(stamp) TRACK2 (sensitivity) COMPLETE" >> "$LOG/_progress.txt"

# --- Track 3: pooled selection gate across every market that finished ---------------
MKTS=""
for m in india us ftse tsx dax asx; do
  [ -f "results/$m/events.csv" ] && MKTS="$MKTS $m"
done
$PY scripts/selection_gate.py --markets $MKTS > "$LOG/gate_all.log" 2>&1
echo "$(stamp) TRACK3 (pooled gate) done rc=$?" >> "$LOG/_progress.txt"

$PY -m pytest -q > "$LOG/pytest.log" 2>&1
$PY scripts/check_foundation.py > "$LOG/foundation.log" 2>&1
echo "$(stamp) ALL DONE" >> "$LOG/_progress.txt"
