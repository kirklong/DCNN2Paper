#!/bin/bash
#SBATCH --job-name=dcnn2_blr50k_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --array=1-2%2
#SBATCH --output=%x_%A_%a.log
#SBATCH --error=%x_%A_%a.err
# Site-specific options (account, partition, QoS, GPU type) are not set here; add
# them at submission, e.g. `sbatch -A <account> -p <partition> --qos=<qos> ...`.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash training/blr/run_train_blr_50k.sh --submit [grouping options]
  sbatch training/blr/run_train_blr_50k.sh                 # default 1:3 / 4:5 mapping only
  bash training/blr/run_train_blr_50k.sh --dry-run [grouping options] [--task-id N]

Output option:
  --model-dir PATH       Member directories and checkpoints          (default below)

Grouping options:
  --n-members N          Total ensemble members to train             (default: 6)
  --members-per-task N   Sequential members trained after one load   (default: 3)
  --first-member N       First global member number                  (default: 1)
  --max-concurrent N     Simultaneous array tasks for --submit       (default: 2)

`--submit` calculates ceil(n-members / members-per-task) array tasks and overrides the
static default array directive. Use `--submit` whenever changing grouping options. For
example:

  bash training/blr/run_train_blr_50k.sh --submit --n-members 12 --members-per-task 3 --max-concurrent 4

maps task 1 -> members 1:3, task 2 -> 4:6, task 3 -> 7:9, and task 4 -> 10:12.
Every task owns disjoint member directories and loads train/validation tensors only once.

Compatibility/debug options:
  --member N             Train only member N (equivalent to a one-member group)
  --task-id N            Override SLURM_ARRAY_TASK_ID for --dry-run
  --dependency SPEC      Pass a Slurm dependency such as afterok:123 to --submit

Environment overrides change paths only:
  BLR_50K_WORKDIR   ${DCNN2_SCRATCH:-<repo>/scratch}/blr_50k_cloudfix_diskwind256_v1
  BLR_50K_CACHE     $BLR_50K_WORKDIR/tensor_cache_50000.h5
  BLR_50K_MODELS    $BLR_50K_WORKDIR/models_nested1d_image_nmse_v1 (fallback for --model-dir)

The architecture and loss settings select the nested one-/two-dimensional experiment:
an explicit lag-mass branch, a conditional-velocity head whose velocity collapse exactly
preserves that lag branch, 15 lag-pretraining epochs, five protected velocity-warm-up
epochs, and joint image-NMSE/detail fine-tuning behind a 0.1% validation lag guard.
Production batch size is 32. Each array task holds the training and validation tensors in
CPU memory, then trains its assigned members sequentially. The legacy 50k cache needs about
95 GiB; versioned wrappers report their own estimate when it differs.
EOF
}

DRY_RUN=false
SUBMIT=false
MEMBER_OVERRIDE=""
TASK_OVERRIDE=""
MODEL_DIR_OVERRIDE=""
N_MEMBERS=6
MEMBERS_PER_TASK=3
FIRST_MEMBER=1
MAX_CONCURRENT=2
DEPENDENCY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=true; shift ;;
        --submit) SUBMIT=true; shift ;;
        --member)
            [[ $# -ge 2 ]] || { echo "--member requires a value" >&2; exit 2; }
            MEMBER_OVERRIDE="$2"; shift 2 ;;
        --task-id)
            [[ $# -ge 2 ]] || { echo "--task-id requires a value" >&2; exit 2; }
            TASK_OVERRIDE="$2"; shift 2 ;;
        --model-dir)
            [[ $# -ge 2 ]] || { echo "--model-dir requires a value" >&2; exit 2; }
            MODEL_DIR_OVERRIDE="$2"; shift 2 ;;
        --n-members)
            [[ $# -ge 2 ]] || { echo "--n-members requires a value" >&2; exit 2; }
            N_MEMBERS="$2"; shift 2 ;;
        --members-per-task)
            [[ $# -ge 2 ]] || { echo "--members-per-task requires a value" >&2; exit 2; }
            MEMBERS_PER_TASK="$2"; shift 2 ;;
        --first-member)
            [[ $# -ge 2 ]] || { echo "--first-member requires a value" >&2; exit 2; }
            FIRST_MEMBER="$2"; shift 2 ;;
        --max-concurrent)
            [[ $# -ge 2 ]] || { echo "--max-concurrent requires a value" >&2; exit 2; }
            MAX_CONCURRENT="$2"; shift 2 ;;
        --dependency)
            [[ $# -ge 2 ]] || { echo "--dependency requires a value" >&2; exit 2; }
            DEPENDENCY="$2"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

is_positive_integer() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
for value_name in N_MEMBERS MEMBERS_PER_TASK FIRST_MEMBER MAX_CONCURRENT; do
    value="${!value_name}"
    is_positive_integer "$value" || { echo "$value_name must be a positive integer" >&2; exit 2; }
done

if [[ -n "$MEMBER_OVERRIDE" ]]; then
    is_positive_integer "$MEMBER_OVERRIDE" || { echo "--member must be positive" >&2; exit 2; }
    FIRST_MEMBER="$MEMBER_OVERRIDE"
    N_MEMBERS=1
    MEMBERS_PER_TASK=1
    TASK_OVERRIDE=1
fi
if [[ -n "$TASK_OVERRIDE" ]]; then
    is_positive_integer "$TASK_OVERRIDE" || { echo "--task-id must be positive" >&2; exit 2; }
fi

SCRIPT_DIR="${BLR_50K_SCRIPT_DIR:-${DCNN2_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}}"
WORKDIR="${BLR_50K_WORKDIR:-${DCNN2_SCRATCH:-$SCRIPT_DIR/scratch}/blr_50k_cloudfix_diskwind256_v1}"
CACHE="${BLR_50K_CACHE:-$WORKDIR/tensor_cache_50000.h5}"
MANIFEST="$WORKDIR/split_manifest.jld2"
MODEL_DIR="${MODEL_DIR_OVERRIDE:-${BLR_50K_MODELS:-$WORKDIR/models_nested1d_image_nmse_v1}}"
DATASET_LABEL="${BLR_DATASET_LABEL:-BLR 50k}"
RESIDENT_ESTIMATE="${BLR_RESIDENT_ESTIMATE:-about 95 GiB}"
WORKER_SCRIPT="${BLR_WORKER_SCRIPT:-$SCRIPT_DIR/mock_data_generation/blr/blr_50k_worker.jl}"
N_TASKS=$(( (N_MEMBERS + MEMBERS_PER_TASK - 1) / MEMBERS_PER_TASK ))

print_task_map() {
    local task start stop
    for ((task=1; task<=N_TASKS; task++)); do
        start=$(( FIRST_MEMBER + (task - 1) * MEMBERS_PER_TASK ))
        stop=$(( start + MEMBERS_PER_TASK - 1 ))
        (( stop > FIRST_MEMBER + N_MEMBERS - 1 )) && stop=$(( FIRST_MEMBER + N_MEMBERS - 1 ))
        echo "  task $task -> members $start:$stop"
    done
}

if $SUBMIT; then
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "--submit must run outside a Slurm job" >&2; exit 2; }
    SBATCH_CMD=(sbatch --parsable --array="1-${N_TASKS}%${MAX_CONCURRENT}")
    [[ -z "${BLR_SBATCH_JOB_NAME:-}" ]] ||
        SBATCH_CMD+=(--job-name="$BLR_SBATCH_JOB_NAME")
    [[ -z "${BLR_SBATCH_OUTPUT:-}" ]] ||
        SBATCH_CMD+=(--output="$BLR_SBATCH_OUTPUT")
    [[ -z "${BLR_SBATCH_ERROR:-}" ]] ||
        SBATCH_CMD+=(--error="$BLR_SBATCH_ERROR")
    [[ -z "${BLR_SBATCH_MEM:-}" ]] ||
        SBATCH_CMD+=(--mem="$BLR_SBATCH_MEM")
    [[ -z "$DEPENDENCY" ]] || SBATCH_CMD+=(--dependency="$DEPENDENCY")
    SBATCH_CMD+=(--export="ALL,BLR_50K_SCRIPT_DIR=$SCRIPT_DIR"
        "$SCRIPT_DIR/training/blr/run_train_blr_50k.sh"
        --n-members "$N_MEMBERS"
        --members-per-task "$MEMBERS_PER_TASK"
        --first-member "$FIRST_MEMBER"
        --max-concurrent "$MAX_CONCURRENT"
        --model-dir "$MODEL_DIR")
    echo "$DATASET_LABEL grouped training array:"
    print_task_map
    if $DRY_RUN; then
        printf 'Submission command:\n  '
        printf '%q ' "${SBATCH_CMD[@]}"
        printf '\n'
        exit 0
    fi
    command -v sbatch >/dev/null || { echo "sbatch is not available; run this on a SLURM cluster" >&2; exit 1; }
    SUBMISSION="$("${SBATCH_CMD[@]}")"
    echo "Submitted grouped BLR training array: $SUBMISSION"
    exit 0
fi

TASK_ID="${TASK_OVERRIDE:-${SLURM_ARRAY_TASK_ID:-1}}"
is_positive_integer "$TASK_ID" || { echo "Array task ID must be positive" >&2; exit 2; }
(( TASK_ID <= N_TASKS )) || { echo "Array task $TASK_ID exceeds calculated task count $N_TASKS" >&2; exit 2; }
MEMBER_START=$(( FIRST_MEMBER + (TASK_ID - 1) * MEMBERS_PER_TASK ))
MEMBER_STOP=$(( MEMBER_START + MEMBERS_PER_TASK - 1 ))
(( MEMBER_STOP > FIRST_MEMBER + N_MEMBERS - 1 )) && MEMBER_STOP=$(( FIRST_MEMBER + N_MEMBERS - 1 ))
MEMBER_COUNT=$(( MEMBER_STOP - MEMBER_START + 1 ))

TRAIN_CMD=(
    julia --project="$SCRIPT_DIR" "$SCRIPT_DIR/training/blr/train_blr.jl"
    --data "$CACHE"
    --save_dir "$MODEL_DIR"
    --n_ensemble "$MEMBER_COUNT"
    --member_start "$MEMBER_START"
    --max_epochs 80
    --batch_size 32
    --max_channels 32
    --velocity_rank 12
    --head_type conditional2d
    --head_features 16
    --head_blocks 4
    --dropout_rate 0.1
    --lr 3e-4
    --weight_decay 0
    --seed 42
    --gpu
    --nT_neg 8
    --w1_weight 0.1
    --logtail_weight 0.1
    --neg_penalty_weight 1
    --lambda_tv_t 0
    --lambda_curv_t 0
    --lambda_tv_v 0
    --lambda_curv_v 0
    --moment_scale 0.005
    --contrast_weight 1
    --variance_floor_weight 5
    --variance_floor_ratio 0.3
    --covariance_floor_weight 2
    --covariance_floor_ratio 0.5
    --image_l1_weight 1
    --image_nmse_weight 0.5
    --lag_marginal_nmse_weight 1
    --lag_marginal_w1_weight 0.1
    --gradient_match_weight 0.5
    --curvature_match_weight 0.2
    --lag_pretrain_epochs 15
    --velocity_warmup_epochs 5
    --lag_guard_tolerance 0.001
    --alpha_drv_init 1
    --alpha_drv_min 0.1
    --alpha_drv_decay 0.95
    --aug_noise_frac 0
    --aug_epoch_dropout 0
    --aug_vel_dropout 0
    --autostop_min_delta 0.001
    --autostop_patience 20
)

if $DRY_RUN; then
    echo "Task $TASK_ID trains members $MEMBER_START:$MEMBER_STOP after one resident-data load"
    printf 'Validation command:\n  '
    printf '%q ' julia --project="$SCRIPT_DIR" "$WORKER_SCRIPT" \
        validate-cache "$CACHE" "$MANIFEST" --deep
    printf '\nTraining command:\n  '
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Submit this production job with sbatch" >&2; exit 2; }
[[ -f "$CACHE" ]] || { echo "Missing production cache: $CACHE" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "Missing split manifest: $MANIFEST" >&2; exit 1; }

# Site setup: load modules or activate your environment here if your cluster needs
# them (e.g. `module load cuda`, `conda activate DCNN2`, then export
# DCNN2_USE_SYSTEM_PYTHON=1). See scripts/hpc/cluster_env.sh.
source "$SCRIPT_DIR/scripts/hpc/cluster_env.sh"
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

cd "$SCRIPT_DIR"
julia --project=. "$WORKER_SCRIPT" validate-cache "$CACHE" "$MANIFEST" --deep

ALL_COMPLETE=true
for ((member=MEMBER_START; member<=MEMBER_STOP; member++)); do
    FINAL_MODEL="$MODEL_DIR/member_$(printf '%03d' "$member")/model_final.jld2"
    [[ -f "$FINAL_MODEL" ]] || ALL_COMPLETE=false
done
if $ALL_COMPLETE; then
    echo "Members $MEMBER_START:$MEMBER_STOP are already complete"
    exit 0
fi

echo "Training $DATASET_LABEL ensemble members $MEMBER_START:$MEMBER_STOP sequentially on ${CUDA_VISIBLE_DEVICES:-assigned GPU}"
echo "Resident load is shared by all $MEMBER_COUNT member(s) in this array task"
echo "Expected resident train/validation tensors: $RESIDENT_ESTIMATE"
echo "Cache:  $CACHE"
echo "Models: $MODEL_DIR"
"${TRAIN_CMD[@]}"
