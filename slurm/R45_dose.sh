#!/bin/bash
#SBATCH --job-name=R45_dose
#SBATCH --array=0-227
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --mem=8G
#SBATCH --output=logs/R45_%A_%a.out
#SBATCH --error=logs/R45_%A_%a.err
# R45 "dose" experiment: does the expected-trace gain shrink as QRC's gradient correction gets stronger?
# --corr_scale c scales only the gradient-correction terms (apply_corr_scale_patch.py):
#   c = 0 is TD(lambda) (already run: R42q),  c = 1 is QRC (already run: R42).  Here: c = 0.1, 0.3, 0.5.
# Same protocol as R42 (same grids, lambda and learning rate chosen on seeds 101-110, reported on 111-120):
#   4 tasks: the paper's shared-feature multi-chain with 8, 32, 128 chains, and the paper's one-hot task with 32 chains
#            (control: there TD(lambda) and QRC already behave the same)
#   agents : base (lambda 0 ... 0.95), +ET constant theta step, +ET theta step 1/visits (lambda 0.2 ... 0.95)
# One array task = one task x one c x one agent/lambda = 9 learning rates x 20 seeds. 228 array tasks, 41,040 runs.
# Finished runs are skipped, so the job can simply be submitted again.     Summary:  python summarize_r45.py
module -q load mamba
conda activate streamrl
cd /fred/oz511/muahmed/code/stream-rep-rl
mkdir -p logs
export JAX_PLATFORMS=cpu

TASKS=(MultiChainPaperFeat-m8-n16 MultiChainPaperFeat-m32-n16 MultiChainPaperFeat-m128-n16 MultiChainPaper-m32-n4)
CS=("0.1 R45c010" "0.3 R45c030" "0.5 R45c050")
ARMS=("qrc 0 0" "qrc 0.2 0" "qrc 0.4 0" "qrc 0.6 0" "qrc 0.8 0" "qrc 0.9 0" "qrc 0.95 0"
      "et 0.2 0.1" "et 0.4 0.1" "et 0.6 0.1" "et 0.8 0.1" "et 0.9 0.1" "et 0.95 0.1"
      "etcnt 0.2 0.1" "etcnt 0.4 0.1" "etcnt 0.6 0.1" "etcnt 0.8 0.1" "etcnt 0.9 0.1" "etcnt 0.95 0.1")
T=$SLURM_ARRAY_TASK_ID
read AGENT LAM BETA <<< "${ARMS[$((T % 19))]}"; T=$((T / 19))
read CSCALE PREFIX <<< "${CS[$((T % 3))]}";      T=$((T / 3))
TASK=${TASKS[$T]}
QL="--corr_scale $CSCALE"

# constant theta step per visit = BETA:  et_lr = BETA * F / (2 * K), F = input size of the linear layer, K = active features
# per state.  For etcnt the step is 1/visits instead and et_lr is not used.
M=$(echo $TASK | sed -E 's/.*-m([0-9]+)-n([0-9]+).*/\1/')
N=$(echo $TASK | sed -E 's/.*-m([0-9]+)-n([0-9]+).*/\2/')
case $TASK in
  MultiChainPaperFeat*) D=$((M + N + 3)); K=3; LRS=(0.001953125 0.00390625 0.0078125 0.015625 0.03125 0.0625 0.125 0.25 0.5) ;;
  *)                    D=$((M * N + 2)); K=1; LRS=(0.00390625 0.0078125 0.015625 0.03125 0.0625 0.125 0.25 0.5 1.0) ;;
esac
F=$(( (D + 99) / 100 * 100 ))
ETLR=$(python -c "print($BETA * $F / (2 * $K))")
CNT=""; if [ "$AGENT" = "etcnt" ]; then CNT="--et_count_step 1.0"; fi
echo "R45 task $SLURM_ARRAY_TASK_ID: $TASK $AGENT lambda $LAM, correction scale $CSCALE (F $F, theta lr $ETLR $CNT)"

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
echo "R45 task $SLURM_ARRAY_TASK_ID finished"
