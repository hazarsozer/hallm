#!/bin/bash
# 124M iso-storage baseline (spec docs/superpowers/specs/2026-12-14-124m-iso-storage-design.md): unshared A0 at 6
# layers, all 4 GPUs of one a100x4q node, same data stream/order and branch steps as the 124M pair.
#
#   cd ~/hallm124 && sbatch scripts/uhem_big_l6.sbatch                                              # the run
#   WALL_S=2400 EXTRA="--tpp-points 0.3 --out-dir runs/big/_smoke-L6" sbatch -t 1:00:00 scripts/uhem_big_l6.sbatch  # smoke (env, not --export: the site wrapper splits it on spaces)
#
# Resumes like uhem_big.sbatch (same command). Stops cleanly 20 min before the wall limit.
#SBATCH -A htdmta
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 0-12:00:00
#SBATCH --exclude=a105
#SBATCH --signal=B:TERM@600
#SBATCH -J hallm-124m-l6
#SBATCH -o runs/big-logs/job-%j.out

set -u
cd "$HOME/hallm124"
PY=$HOME/hallm124/venv/bin/python
WALL_S=${WALL_S:-$(( 12 * 3600 - 1200 ))}   # keep in step with -t above
EXTRA=${EXTRA:-}
OUT=runs/big/124M-L6-A0-s1337
STORE=$HOME/hallm124/store
SHARD_GROUPS=configs/big/groups-100bt.json
REF=configs/big/reference-sha256-100bt.json
export HF_TOKEN=$(cat "$HOME/.config/hallm/hf_token")
export OMP_NUM_THREADS=4

echo "== $(hostname) $(date)"; nvidia-smi -L; df -h "$HOME" | tail -1
mkdir -p "$STORE" runs/big-logs
rm -f "$STORE/STOP"

$PY -m hallm.big.prefetch --store "$STORE" --groups "$SHARD_GROUPS" --reference "$REF" --seed 1337 \
  --block-size 1024 --ahead 4 --threads 40 --stop-file "$STORE/STOP" \
  >> runs/big-logs/prefetch-l6.log 2>&1 &
PREFETCH=$!

# Head start (2026-12-15): this model consumes a shard in ~11 min, so let the prefetcher get 4 shards ready
# before training starts (up to 90 min; training also tolerates later waits: 3 h NCCL / loader timeouts).
for i in $(seq 540); do [ "$(ls "$STORE"/*.bin 2>/dev/null | wc -l)" -ge 4 ] && break; sleep 10; done
echo "== training starts $(date) with $(ls "$STORE"/*.bin | wc -l) shards ready"

$PY -m torch.distributed.run --nproc_per_node 4 --master_port 29510 scripts/train_big.py \
  --arm A0 --n-layer 6 --n-params-ref 124337664 --tpp-points 16,32,64,160,320 --out-dir $OUT \
  --groups-file $SHARD_GROUPS --stream-store $STORE --micro-batch 32 --grad-accum 4 --compile true \
  --hf-repo hallm-thesis/hallm-124m --max-wall-s $WALL_S --checkpoint-every 500 --val-every 250 \
  $EXTRA >> runs/big-logs/L6.log 2>&1 &
P=$!

trap 'echo "SIGTERM at $(date)"; kill -TERM $P 2>/dev/null' TERM
wait $P; wait $P 2>/dev/null
touch "$STORE/STOP"; wait $PREFETCH
echo "== end $(date)"; df -h "$HOME" | tail -1
grep -h -E "\[stop\]|Error|Traceback|done" runs/big-logs/L6.log | tail -10
cat $OUT/state.json 2>/dev/null || true
