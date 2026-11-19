#!/bin/bash
# 124M speed + environment test on Hazar's project (plan 2026-11-19 step 4). ~15 min, one 4×A100 node.
#
#   cd ~/hallm124 && mkdir -p runs/big-logs && sbatch scripts/uhem_big_bench.sbatch
#
# Answers: (1) can a compute node reach Hugging Face (data streaming, uploads)? (2) torch/CUDA/compile
# work? (3) tokens/s for the 124M pair, A0 on GPUs 0-1 and A2 on GPUs 2-3 at the planned batch.
# Uses random tokens on node-local scratch, so it needs no dataset.
#SBATCH -A htdmta
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 00:40:00
#SBATCH --exclude=a105
#SBATCH -J big-bench
#SBATCH -o runs/big-logs/bench-%j.out

set -u
PY=${HALLM_PY:-$HOME/hallm124/venv/bin/python}
echo "== node"; hostname; date; nvidia-smi -L
echo "== internet from the compute node"
for u in https://huggingface.co/api/models/gpt2 https://cdn-lfs.hf.co https://pypi.org/simple/; do
  code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$u"); echo "$u -> ${code:-none}"
done
echo "== python"
$PY -c "import torch,sys;print(sys.version.split()[0],'torch',torch.__version__,'cuda',torch.version.cuda,'gpus',torch.cuda.device_count())"

echo "== scratch disks"; ls -ld /YEREL 2>&1; df -h /YEREL 2>&1 | tail -n +2
SCR=""
for base in /YEREL "$HOME/hallm124/scratch"; do  # UHeM forbids the system temp dir in job scripts
  mkdir -p "$HOME/hallm124/scratch"
  [ -n "$base" ] && [ -d "$base" ] && [ -w "$base" ] && { SCR=$base/$USER-$SLURM_JOB_ID; break; }
done
echo "scratch: ${SCR:-NONE}"; [ -n "$SCR" ] || exit 1
mkdir -p "$SCR/data" "$SCR/held"

echo "== data route: download + tokenize FineWeb-Edu 100BT shard 000 on this node"
t0=$(date +%s)
OMP_NUM_THREADS=60 $PY scripts/prepare_fineweb100bt.py --out "$SCR/fw" --threads 60 --rate-mb 1000 --limit-shards 1 --ipv4 \
  && $PY -c "import json;s=json.load(open('$SCR/fw/PROGRESS.json'))['shards']['sample/100BT/000_00000.parquet'];print('sha256',s['sha256'],'tokens',s['tokens']);print('MATCHES LOCAL' if s['sha256']=='8e4469196b49539ab9f0ea95c6aa705b0143228d760bbbc037a88e09d0e80fe8' else 'DIFFERS FROM LOCAL')"
echo "data route seconds: $(( $(date +%s) - t0 ))"
rm -rf "$SCR/fw"
$PY - "$SCR" <<'PYEOF'
import sys, numpy as np
d = sys.argv[1]; rng = np.random.default_rng(0)
for k in range(2):
    rng.integers(0, 50257, 300_000_000, dtype=np.uint16).tofile(f"{d}/data/train_{k:03d}.bin")
for n in ("val", "test"):
    rng.integers(0, 50257, 5_000_000, dtype=np.uint16).tofile(f"{d}/held/{n}.bin")
print("random shards written")
PYEOF

run_pair () {  # $1 = compile true|false, $2 = tag
  local compile=$1 tag=$2 arm gpus port
  for spec in "A0 0,1 29500" "A2 2,3 29501"; do
    read -r arm gpus port <<< "$spec"
    CUDA_VISIBLE_DEVICES=$gpus $PY -m torch.distributed.run --nproc_per_node 2 --master_port $port \
      scripts/train_big.py --arm $arm --micro-batch 32 --grad-accum 8 --compile $compile \
      --tpp-points 1.5 --warmup-steps 20 --log-every 5 --val-every 0 --checkpoint-every 100000 \
      --data-dir "$SCR/data" --heldout-dir "$SCR/held" --out-dir "$SCR/out-$tag-$arm" \
      > runs/big-logs/bench-$SLURM_JOB_ID-$tag-$arm.log 2>&1 &
  done
  wait
  for arm in A0 A2; do
    echo "== $tag $arm"; tail -n 3 "$SCR/out-$tag-$arm/metrics.jsonl"
    grep -iE "error|Traceback" runs/big-logs/bench-$SLURM_JOB_ID-$tag-$arm.log | head -3
  done
}
run_pair true compiled
nvidia-smi --query-gpu=memory.used --format=csv
rm -rf "$SCR"
date
