#!/usr/bin/env bash
# Overnight local GPU queue for the review experiments, sequential on the one RTX 4070 SUPER:
#   e1  quantizer robustness at 124M   (spec docs/superpowers/specs/2026-12-14-e1-quantizer-robustness-124m-design.md)
#   e2  weight analysis at 124M        (spec docs/superpowers/specs/2026-12-14-e2-weight-analysis-124m-design.md)
#   e4  L8-A2-s1337 at 4x peak LR      (spec docs/superpowers/specs/2026-12-14-e4-a2-lr4x-l8-design.md)
#   vit the fired ViT follow-up seeds  (spec docs/superpowers/specs/2026-12-14-vit-followup-seeds-design.md)
#   e7  L16-A0-s1337 with GPT-2 residual init (spec docs/superpowers/specs/2026-12-16-e7-residual-scaling-l16-design.md)
#
#   bash scripts/run_overnight.sh            # all steps, in order; finished steps are skipped
#   bash scripts/run_overnight.sh e4 vit     # only these steps (still in the fixed order)
#
# Each step skips if its outputs already exist (and the scripts underneath resume mid-step), logs to
# runs/overnight/<step>.log, and the queue stops at the first failure. Results go where the repo keeps them:
# results/quant124m-e1/, results/analysis/weight-analysis-124m.json, results/runs/<run>.json and
# results/manifests/<run>.json. Nothing is committed or pushed. Refuses to start on a dirty src/scripts/configs
# tree, because every manifest records the git commit it ran under.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOGDIR="$ROOT/runs/overnight"
mkdir -p "$LOGDIR"

DATA_ROOT="${HALLM_DATA_ROOT:-/home/hazarsozer/Dev/hallm/data}"   # the worktree's data/ holds only SOURCE.json
WIKITEXT="$DATA_ROOT"                                              # train/val/test.bin of WikiText-103
IN1K="$DATA_ROOT/in1k"                                              # 61 GB, read in place (never copied)
export HALLM_TEST_BIN="$DATA_ROOT/fineweb/test.bin"                 # Exp 14's FineWeb-Edu test split
export PYTHONUNBUFFERED=1
PY=(uv run --group eval python)

E4_RUN=L8-A2-s1337-lr4x
E7_RUN=L16-A0-s1337-rs
VIT_QUEUE=configs/runs/queue-vision-in1k-seeds.txt

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGDIR/overnight.log"; }

preflight() {
  if [ -n "${HALLM_ALLOW_DIRTY:-}" ]; then
    log "WARNING: HALLM_ALLOW_DIRTY set; manifests may not match the recorded commit"
  elif ! git diff --quiet HEAD -- src scripts configs || [ -n "$(git ls-files --others --exclude-standard -- src scripts configs)" ]; then
    log "refusing: uncommitted changes under src/ scripts/ configs/ (commit first; manifests record HEAD)"
    exit 2
  fi
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader \
    | tee -a "$LOGDIR/overnight.log"
}

# --- e1 -----------------------------------------------------------------------------------------
e1_done() { HF_HUB_OFFLINE=1 "${PY[@]}" scripts/run_quant_variants_124m.py --check; }
e1() {
  HF_HUB_OFFLINE=1 "${PY[@]}" scripts/run_quant_variants_124m.py              # GPU, resumes per condition
  HF_HUB_OFFLINE=1 "${PY[@]}" scripts/run_quant_variants_124m.py --stats      # CPU, seconds per checkpoint
  e1_done
  "${PY[@]}" scripts/run_quant_variants_124m.py --read
}

# --- e2 -----------------------------------------------------------------------------------------
e2_done() { HF_HUB_OFFLINE=1 "${PY[@]}" scripts/weight_analysis_124m.py --check; }
e2() {
  HF_HUB_OFFLINE=1 "${PY[@]}" scripts/weight_analysis_124m.py
  e2_done
}

# --- e4 -----------------------------------------------------------------------------------------
e4_done() { [ -f "results/runs/$E4_RUN.json" ] && [ -f "results/manifests/$E4_RUN.json" ]; }
e4() {
  "${PY[@]}" scripts/verify_data_sha.py --data "$WIKITEXT" \
    --manifest results/manifests/L8-A2-s1337-lr2x.json --test-from results/runs/L8-A2-s1337-lr2x.json
  "${PY[@]}" scripts/run_queue.py --queue configs/runs/queue-e4-lr4x.txt --data "$WIKITEXT" --results-dir results/runs
  [ -f "results/runs/$E4_RUN.json" ] || { echo "no result for $E4_RUN"; return 1; }
  cp "runs/ladder/$E4_RUN/manifest.json" "results/manifests/$E4_RUN.json"
}

# --- e7 -----------------------------------------------------------------------------------------
e7_done() { [ -f "results/runs/$E7_RUN.json" ] && [ -f "results/manifests/$E7_RUN.json" ]; }
e7() {
  # L16-A0-s1337 itself predates manifests; its seed-1338 twin's manifest holds the train/val hashes
  "${PY[@]}" scripts/verify_data_sha.py --data "$WIKITEXT" \
    --manifest results/manifests/L16-A0-s1338.json --test-from results/runs/L16-A0-s1337.json
  "${PY[@]}" scripts/run_queue.py --queue configs/runs/queue-e7-rs.txt --data "$WIKITEXT" --results-dir results/runs
  [ -f "results/runs/$E7_RUN.json" ] || { echo "no result for $E7_RUN"; return 1; }
  cp "runs/ladder/$E7_RUN/manifest.json" "results/manifests/$E7_RUN.json"
}

# --- vit ----------------------------------------------------------------------------------------
vit_runs() { sed -e 's|.*/||' -e 's|\.yaml$||' "$VIT_QUEUE"; }
vit_done() {
  local r
  for r in $(vit_runs); do
    [ -f "results/runs/$r.json" ] && [ -f "results/manifests/$r.json" ] || return 1
  done
}
vit() {
  "${PY[@]}" scripts/verify_data_sha.py --data "$IN1K" --manifest results/manifests/V8-A2-s1337-in1k.json
  local line r q
  while IFS= read -r line <&3; do
    [ -z "$line" ] && continue
    r="$(basename "$line" .yaml)"
    if [ ! -f "results/runs/$r.json" ]; then
      # one entry per drain: drain_vision isolates per-entry failures and carries on, so a run is
      # driven alone and its result checked, to stop the queue at the first failure
      q="$LOGDIR/queue-$r.txt"
      echo "$line" > "$q"
      "${PY[@]}" scripts/run_vision_queue.py --queue "$q" --data "$IN1K" --results-dir results/runs
      [ -f "results/runs/$r.json" ] || { echo "no result for $r"; return 1; }
    fi
    cp "runs/vision/$r/manifest.json" "results/manifests/$r.json"
  done 3< "$VIT_QUEUE"
  vit_done
}

# --- driver -------------------------------------------------------------------------------------
STEPS=(e1 e2 e4 vit e7)
if [ "$#" -gt 0 ]; then
  for s in "$@"; do [[ " ${STEPS[*]} " == *" $s "* ]] || { echo "unknown step $s (have: ${STEPS[*]})"; exit 2; }; done
  WANT=" $* "
else
  WANT=" ${STEPS[*]} "
fi

preflight
for step in "${STEPS[@]}"; do
  [[ "$WANT" == *" $step "* ]] || continue
  if "${step}_done" >/dev/null 2>&1; then
    log "$step: outputs exist, skipping"
    continue
  fi
  log "$step: start (log runs/overnight/$step.log)"
  start=$(date +%s)
  set +e
  ( set -e; "$step" ) >>"$LOGDIR/$step.log" 2>&1   # not inside `if`: errexit must stay live in the step
  rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    log "$step: FAILED after $(( ($(date +%s) - start) / 60 )) min; stopping (see runs/overnight/$step.log)"
    exit 1
  fi
  log "$step: done in $(( ($(date +%s) - start) / 60 )) min"
done
log "all requested steps done"
