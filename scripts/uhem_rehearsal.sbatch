#!/bin/bash
# L4 rehearsal on UHeM: rebuild data/fineweb (2.6B train + held-out val/test, sha-checked against the
# local build), then cosine (hallm.train) vs WSD branch (hallm.big) for A0 and A2, one GPU each.
#SBATCH -A htdmta
#SBATCH -p a100x4q
#SBATCH -N 1
#SBATCH -n 64
#SBATCH --gres=gpu:4
#SBATCH -t 03:00:00
#SBATCH --exclude=a105
#SBATCH -J hallm-rehearsal
#SBATCH -o runs/big-logs/rehearsal-%j.out
set -u
cd "$HOME/hallm124"
PY=$HOME/hallm124/venv/bin/python
export HF_TOKEN=$(cat "$HOME/.config/hallm/hf_token") HF_HOME=$HOME/hallm124/hfcache
echo "== $(hostname) $(date)"
check_src () { $PY -c "
import json,sys
a=json.load(open('data/fineweb/SOURCE.json'))['sha256']; b=json.load(open('configs/big/fineweb-2p6b-SOURCE.json'))['sha256']
print('data/fineweb sha256', 'MATCHES LOCAL' if a==b else 'DIFFERS', a); sys.exit(0 if a==b else 1)"; }
if ! check_src 2>/dev/null; then
  echo "== building data/fineweb"; mkdir -p data/fineweb
  OMP_NUM_THREADS=60 $PY scripts/prepare_fineweb.py --out data/fineweb --train-tokens 2600000000 || exit 1
  rm -rf "$HF_HOME"
  check_src || exit 1
fi
echo "== data ready $(date)"
R=runs/rehearsal; mkdir -p $R/results $R/wsd-data
ln -sf "$HOME/hallm124/data/fineweb/train.bin" $R/wsd-data/train_000.bin
for a in A0 A2; do g=$([ $a = A0 ] && echo 0 || echo 1)
  CUDA_VISIBLE_DEVICES=$g $PY scripts/run_queue.py --queue configs/big/rehearsal/queue-$a.txt --data data/fineweb \
    --results-dir $R/results > runs/big-logs/rehearsal-cos-$a.log 2>&1 &
done
for a in A0 A2; do g=$([ $a = A0 ] && echo 2 || echo 3)
  CUDA_VISIBLE_DEVICES=$g $PY scripts/train_big.py --arm $a --n-layer 4 --n-embd 512 --n-head 8 --block-size 512 \
    --short-eval-block 512 --micro-batch 12 --grad-accum 2 --warmup-steps 200 --lr 0.0006 --min-lr 0.00006 \
    --tpp-points 16 --n-params-ref 38400000 --cooldown-frac 0.2 --compile true --log-every 50 \
    --val-every 1000 --checkpoint-every 5000 --data-dir $R/wsd-data --heldout-dir data/fineweb \
    --out-dir $R/wsd-$a > runs/big-logs/rehearsal-wsd-$a.log 2>&1 &
done
wait
echo "== runs done $(date)"
$PY scripts/rehearsal_verdict.py
