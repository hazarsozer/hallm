#!/bin/bash
# The 124M pair (plan ~/Dev/docs/hallm/124M-PLAN-2026-11-19.md) on Hazar's UHeM project, one 4×A100 node:
# A0 on GPUs 0-1, A2 on GPUs 2-3, a prefetcher preparing FineWeb-Edu shards on the idle CPU cores.
#
#   cd ~/hallm124 && mkdir -p runs/big-logs && sbatch scripts/uhem_big.sbatch            # one job
#   for i in 1 2 3; do sbatch --dependency=singleton scripts/uhem_big.sbatch; done      # a chain
#
# Every job resumes where the last stopped (same command). Each run stops cleanly 20 min before the
# wall limit (saves + uploads); --signal gives a further SIGTERM safety net. Off-cluster copies go to
# hf.co/hallm-thesis/hallm-124m (token: ~/.config/hallm/hf_token, scoped to that repo).
#SBATCH -A htdmta
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 2-00:00:00
#SBATCH --exclude=a105
#SBATCH --signal=B:TERM@600
#SBATCH -J hallm-124m
#SBATCH -o runs/big-logs/job-%j.out

set -u
cd "$HOME/hallm124"
PY=$HOME/hallm124/venv/bin/python
WALL_S=${WALL_S:-$(( 48 * 3600 - 1200 ))}   # keep in step with -t above
EXTRA=${EXTRA:-}                              # smoke runs: e.g. "--tpp-points 0.5 --out-dir runs/big/_smoke-ARM"
STORE=$HOME/hallm124/store               # project disk: the size registry must outlive the job
SHARD_GROUPS=configs/big/groups-100bt.json
REF=configs/big/reference-sha256-100bt.json
export HF_TOKEN=$(cat "$HOME/.config/hallm/hf_token")
export OMP_NUM_THREADS=4

echo "== $(hostname) $(date)"; nvidia-smi -L; df -h "$HOME" | tail -1
mkdir -p "$STORE" runs/big-logs
rm -f "$STORE/STOP"

$PY -m hallm.big.prefetch --store "$STORE" --groups "$SHARD_GROUPS" --reference "$REF" --seed 1337 \
  --block-size 1024 --ahead 2 --threads 40 --stop-file "$STORE/STOP" \
  >> runs/big-logs/prefetch.log 2>&1 &
PREFETCH=$!

COMMON="--groups-file $SHARD_GROUPS --stream-store $STORE --micro-batch 32 --grad-accum 8 --compile true
  --hf-repo hallm-thesis/hallm-124m --max-wall-s $WALL_S --checkpoint-every 500 --val-every 250"
CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29500 \
  scripts/train_big.py --arm A0 $COMMON ${EXTRA//ARM/A0} >> runs/big-logs/A0.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=2,3 $PY -m torch.distributed.run --nproc_per_node 2 --master_port 29501 \
  scripts/train_big.py --arm A2 $COMMON ${EXTRA//ARM/A2} >> runs/big-logs/A2.log 2>&1 &
P2=$!

trap 'echo "SIGTERM at $(date)"; kill -TERM $P0 $P2 2>/dev/null' TERM
wait $P0 $P2; wait $P0 $P2 2>/dev/null   # a trapped signal ends the first wait early; let them save
touch "$STORE/STOP"; wait $PREFETCH
echo "== end $(date)"; df -h "$HOME" | tail -1
grep -h -E "\[stop\]|Error|Traceback|done" runs/big-logs/A0.log runs/big-logs/A2.log | tail -10
cat runs/big/124M-A0-s1337/state.json runs/big/124M-A2-s1337/state.json 2>/dev/null || true   # absent on smoke runs
