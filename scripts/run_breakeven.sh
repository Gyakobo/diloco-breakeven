#!/usr/bin/env bash
# Break-even study: DDP vs DiLoCo across compute per sync (gradient accumulation k),
# 4 simulated workers on one GPU. Every run sees the same token budget, so a run costs
# about the same GPU time whatever k is: steps = BASE_STEPS / k.
#
#   bash scripts/run_breakeven.sh pilot   # times one short run per k; prints GPU minutes per run
#   bash scripts/run_breakeven.sh lr      # DDP learning-rate check at k = 4 and 16 (k = 1 uses 4e-3 from ICAIBDAQS)
#   LR_K4=4e-3 LR_K16=8e-3 bash scripts/run_breakeven.sh main   # the grid, 3 seeds
#   DRY=1 bash scripts/run_breakeven.sh main                    # print the commands only
#   bash scripts/run_breakeven.sh outer   # DiLoCo outer-LR check at k = 1, H = 5 and 25 (0.7 is in main)
#
# Long runs: nohup bash scripts/run_breakeven.sh main > main.log 2>&1 &
# Finished runs (summary.json present) are skipped, so re-running resumes.
#
# Grid (H in optimizer steps; DiLoCo is evaluated only at sync points, so eval_interval = max(H, base)):
#   k = 1  : 6000 steps, warmup 100, eval every 125 ; ddp, diloco H = 5, 25, 125
#   k = 4  : 1500 steps, warmup 25,  eval every 25  ; ddp, diloco H = 5, 25, 125
#   k = 16 :  375 steps, warmup 6,   eval every 25  ; ddp, diloco H = 5, 25  (H = 125 would mean 3 syncs per run)
# 11 setups x 3 seeds = 33 runs. DiLoCo's inner learning rate is the DDP rate for that k.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE_STEPS=${BASE_STEPS:-6000}
MODEL=${MODEL:-s10}
DATA=${DATA:-data/tinystories}
OUT=${OUT:-runs/breakeven}
SEEDS=${SEEDS:-"0 1 2"}
LR_K1=${LR_K1:-4e-3}
LR_K4=${LR_K4:-4e-3}
LR_K16=${LR_K16:-4e-3}
OUTER_LR=${OUTER_LR:-0.7}
DRY=${DRY:-}

steps_for ()  { echo $(( BASE_STEPS / $1 )); }
warmup_for () { local w=$(( 100 / $1 )); echo $(( w > 0 ? w : 1 )); }
base_eval ()  { [ "$1" -eq 1 ] && echo 125 || echo 25; }
lr_for ()     { case $1 in 1) echo "$LR_K1";; 4) echo "$LR_K4";; 16) echo "$LR_K16";; esac; }
hs_for ()     { [ "$1" -eq 16 ] && echo "5 25" || echo "5 25 125"; }

run () {  # name, k, eval_interval, extra flags
  local name=$1 k=$2 ev=$3 extra=$4 d="$OUT/$1"
  if [ -f "$d/summary.json" ]; then echo "skip $name"; return; fi
  local cmd="python3 sim.py --model $MODEL --data $DATA --workers 4 --batch_size 16 --block_size 256
             --grad_accum $k --max_steps $(steps_for "$k") --warmup $(warmup_for "$k")
             --eval_interval $ev --eval_iters 50 $extra --out $d"
  echo "=== $name"
  if [ -n "$DRY" ]; then echo $cmd; else $cmd; fi
}

case "${1:-}" in
  pilot)
    for k in 1 4 16; do
      python3 sim.py --model "$MODEL" --data "$DATA" --workers 4 --batch_size 16 --block_size 256 \
        --grad_accum "$k" --method ddp --lr "$(lr_for "$k")" --max_steps 20 --warmup 2 \
        --eval_interval 20 --eval_iters 5 --out "$OUT/_pilot_k$k" > /dev/null
    done
    python3 - "$OUT" "$BASE_STEPS" <<'PY'
import json, sys
out, base = sys.argv[1], int(sys.argv[2])
for k in (1, 4, 16):
    s = json.load(open(f"{out}/_pilot_k{k}/summary.json"))
    per = (s["compute_time"] + s["reduce_time"]) * 4 / s["steps"]   # all 4 virtual workers share this GPU
    print(f"k={k:2d}: {per:.3f} s/step on this GPU -> {per * base / k / 60:.0f} min per run (plus eval)")
PY
    rm -rf "$OUT"/_pilot_* ;;
  lr)
    for k in 4 16; do
      for lr in 2e-3 4e-3 8e-3; do
        run "lr_ddp_k${k}_$lr" "$k" "$(base_eval "$k")" "--method ddp --lr $lr --seed 0"
      done
    done ;;
  main)
    for seed in $SEEDS; do
      for k in 1 4 16; do
        be=$(base_eval "$k"); lr=$(lr_for "$k")
        run "ddp_k${k}_s$seed" "$k" "$be" "--method ddp --lr $lr --seed $seed"
        for H in $(hs_for "$k"); do
          ev=$(( H > be ? H : be ))
          run "diloco_k${k}_H${H}_s$seed" "$k" "$ev" \
              "--method diloco --H $H --outer_lr $OUTER_LR --lr $lr --seed $seed"
        done
      done
    done ;;
  outer)
    # Outer Nesterov LR 0.7 / momentum 0.9 comes from DiLoCo setups with H in the hundreds; with H = 5
    # (1200 outer steps) it may overshoot. Seed 0, k = 1; the 0.7 runs are diloco_k1_H*_s0 from main.
    be=$(base_eval 1)
    for H in 5 25; do
      for olr in ${OUTER_LRS:-0.3 0.5 1.0}; do
        ev=$(( H > be ? H : be ))
        run "diloco_k1_H${H}_olr${olr}_s0" 1 "$ev" \
            "--method diloco --H $H --outer_lr $olr --lr $LR_K1 --seed 0"
      done
    done ;;
  *) echo "usage: $0 pilot|lr|main|outer"; exit 1 ;;
esac
