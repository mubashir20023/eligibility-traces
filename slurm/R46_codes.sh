#!/bin/bash
#SBATCH --job-name=R46_codes
#SBATCH --array=0-335
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --mem=8G
#SBATCH --output=logs/R46_%A_%a.out
#SBATCH --error=logs/R46_%A_%a.err
# R46: the R40 feature-sharing test again, done properly (R40 chose and reported settings on the same 10 seeds, used one
# random code per size, and only QRC):
#   codes  : 3 NEW random codes (code seeds 1-3) for each size D = 64, 32, 16 (k=3) and D = 10 (k=5); rewards p = 0.2, 0.9
#   base   : QRC (default) or TD(lambda) (sbatch --export=ALL,BASE=q ...): does ET help TD(lambda) under sharing, and
#            does QRC already get that benefit (as on the paper's feature task, R42q)?
#   agents : base lambda {0, 0.2, 0.4, 0.6, 0.8, 0.9};  +ET constant theta step and +ET 1/visits, lambda {0.4, 0.6, 0.8, 0.9}
#   lr     : 8 values, factor 2, 2^-12 ... 2^-5 (R40's best rates were 0.0003 - 0.03)
#   seeds  : 101-110 choose lambda and learning rate, 111-120 are reported
# One array task = one task x one agent/lambda = 8 learning rates x 20 seeds = 160 short runs. 336 array tasks per base.
#   sbatch R46_codes.sh                        QRC        (prefix R46)
#   sbatch --export=ALL,BASE=q R46_codes.sh    TD(lambda) (prefix R46q)
# Finished runs are skipped, so the job can simply be submitted again.      Summary:  python summarize_r46.py
module -q load mamba
conda activate streamrl
cd /fred/oz511/muahmed/code/stream-rep-rl
mkdir -p logs
export JAX_PLATFORMS=cpu

BASE=${BASE:-qrc}
if [ "$BASE" = "q" ]; then PREFIX=R46q; QL="--q_lambda"; else PREFIX=R46; QL=""; fi
TASKS=()
for CSEED in 1 2 3; do for P in 0.2 0.9; do for DK in "64 3" "32 3" "16 3" "10 5"; do
  read D K <<< "$DK"; TASKS+=("MultiChainCodeS${CSEED}-m32-n4-p${P}-D${D}-k${K}")
done; done; done                                                          # 24 tasks
ARMS=("qrc 0 0" "qrc 0.2 0" "qrc 0.4 0" "qrc 0.6 0" "qrc 0.8 0" "qrc 0.9 0"
      "et 0.4 0.1" "et 0.6 0.1" "et 0.8 0.1" "et 0.9 0.1"
      "etcnt 0.4 0.1" "etcnt 0.6 0.1" "etcnt 0.8 0.1" "etcnt 0.9 0.1")      # agent, lambda, theta step per visit
T=$SLURM_ARRAY_TASK_ID
read AGENT LAM BETA <<< "${ARMS[$((T % 14))]}"
TASK=${TASKS[$((T / 14))]}

# constant theta step per visit = BETA:  et_lr = BETA * F / (2 * K), F = input size of the linear layer, K = active features
# per state.  For etcnt the step is 1/visits instead and et_lr is not used.
D=$(echo $TASK | sed -E 's/.*-D([0-9]+)-k([0-9]+).*/\1/')
K=$(echo $TASK | sed -E 's/.*-D([0-9]+)-k([0-9]+).*/\2/')
LRS=(0.000244140625 0.00048828125 0.0009765625 0.001953125 0.00390625 0.0078125 0.015625 0.03125)
F=$(( (D + 99) / 100 * 100 ))
ETLR=$(python -c "print($BETA * $F / (2 * $K))")
CNT=""; if [ "$AGENT" = "etcnt" ]; then CNT="--et_count_step 1.0"; fi
echo "R46 task $T: $TASK $AGENT lambda $LAM (base $BASE, F $F, theta lr $ETLR $CNT)"

one() {   # one run: $1 = learning rate, $2 = seed
  local NAME=${PREFIX}_${AGENT}_lam${LAM}_lr$1
  local DIR="logs/multichain_env:${TASK}-v0__${NAME}__$2"
  [ -f "$DIR/DONE" ] && return 0
  local C="--env_type minatar --env_id multichain_env:${TASK}-v0 --seed $2 --total_timesteps 120000 --net_arch linear --no-obs_norm --q_lr $1 --lamda $LAM --eval_values --resume --exp_name $NAME $QL"
  local OUT=$(mktemp) RC=0
  if [ "$AGENT" = "qrc" ]; then
    python algorithms/qrc.py $C > "$OUT" 2>&1 || RC=$?
  else
    python algorithms/qrc-et-algo3.py $C --et_head_name Dense_0 --et_algo3 --et_paired_rng --et_eta 0.0 \
      --et_algo3_target raw --no-et_algo3_lag --et_split --et_lr $ETLR $CNT > "$OUT" 2>&1 || RC=$?
  fi
  if [ $RC -eq 0 ]; then
    touch "$DIR/DONE"; rm -f "$DIR/checkpoint.pkl" "$DIR"/*.cleanrl_model      # keep only the log and the config
  else
    echo "FAILED: $TASK $NAME seed $2"; tail -n 3 "$OUT"
  fi
  rm -f "$OUT"
}

COUNT=0
for LR in "${LRS[@]}"; do
  for SEED in $(seq 101 120); do
    one $LR $SEED &
    COUNT=$((COUNT + 1))
    if [ $((COUNT % 4)) -eq 0 ]; then wait; fi
  done
done
wait
echo "R46 task $T finished"
