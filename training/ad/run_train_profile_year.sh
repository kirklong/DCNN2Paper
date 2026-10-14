#!/bin/bash
#SBATCH --job-name=dcnn2_train_profile_year
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=23:30:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
# Site-specific options (account, partition, QoS, GPU type) are not set here; add
# them at submission, e.g. `sbatch -A <account> -p <partition> --qos=<qos> ...`.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  sbatch training/ad/run_train_profile_year.sh <WFD|DDF> <10|3|1|cont> [wrapper flags] [train_rubin flags...]

`cont` selects the continuously-sampled variable-length dataset built by
mock_data_generation/ad/run_resample_continuous_datasets.sh (spans drawn from U(1,10) yr per sample).
It lives in <PROFILE>/cont/ rather than <PROFILE>/<N>yr/, and its nT stays 3653
because the grid is the full 10 years even where a sample's observations stop
early — the mask carries the length.

Wrapper flags consumed by this script:
  --total_samples N       Dataset sample count used in path reconstruction
  --data_version NAME     Dataset version suffix, e.g. va  (REQUIRED)
  --model_version NAME    Model output version suffix, e.g. v2

All other flags are forwarded to training/ad/train_rubin.jl before defaults, so they
override defaults there. Example:
  sbatch training/ad/run_train_profile_year.sh DDF 1 --model_version v2 --epochs 100 --batch_size 64 --n_ensemble 2
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

[[ $# -ge 2 ]] || { usage; exit 1; }

MODE_RAW="$1"
YEARS="$2"
shift 2

TOTAL_SAMPLES_OVERRIDE=""
DATA_VERSION_OVERRIDE=""
MODEL_VERSION_OVERRIDE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --total_samples|--total-samples)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; usage; exit 1; }
            TOTAL_SAMPLES_OVERRIDE="$2"
            shift 2
            ;;
        --total_samples=*|--total-samples=*)
            TOTAL_SAMPLES_OVERRIDE="${1#*=}"
            shift
            ;;
        --data_version|--data-version)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; usage; exit 1; }
            DATA_VERSION_OVERRIDE="$2"
            shift 2
            ;;
        --data_version=*|--data-version=*)
            DATA_VERSION_OVERRIDE="${1#*=}"
            shift
            ;;
        --model_version|--model-version)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; usage; exit 1; }
            MODEL_VERSION_OVERRIDE="$2"
            shift 2
            ;;
        --model_version=*|--model-version=*)
            MODEL_VERSION_OVERRIDE="${1#*=}"
            shift
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

case "${MODE_RAW,,}" in
    wfd)
        PROFILE_LC="wfd"
        PROFILE_UC="WFD"
        ;;
    ddf)
        PROFILE_LC="ddf"
        PROFILE_UC="DDF"
        ;;
    *)
        echo "Unsupported observing mode: $MODE_RAW" >&2
        usage
        exit 1
        ;;
esac

case "$YEARS" in
    1|3|10) SPAN_TAG="${YEARS}yr" ;;
    cont|CONT) YEARS="cont"; SPAN_TAG="cont" ;;
    *)
        echo "Unsupported year span: $YEARS (expected 1, 3, 10, or cont)" >&2
        usage
        exit 1
        ;;
esac

SCRIPT_DIR="${DCNN2_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
echo "SCRIPT_DIR: $SCRIPT_DIR"

SCRATCH_ROOT="${SCRATCH_ROOT:-${DCNN2_SCRATCH:-$SCRIPT_DIR/scratch}}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-50000}"
if [[ -n "$TOTAL_SAMPLES_OVERRIDE" ]]; then
    TOTAL_SAMPLES="$TOTAL_SAMPLES_OVERRIDE"
fi
SEED="${SEED:-42}"
TRAIN_THREADS="${TRAIN_THREADS:-${SLURM_CPUS_PER_TASK:-16}}"
TRAIN_ARCH="${TRAIN_ARCH:-unet_attn_prog_tuned_ms}"
MAX_CHANNELS="${MAX_CHANNELS:-16}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
N_ENSEMBLE="${N_ENSEMBLE:-1}"
EPOCHS="${EPOCHS:-50}"
N_AUGMENT="${N_AUGMENT:-1}"
Y_SCALE="${Y_SCALE:-50}"
N_T_OUT="${N_T_OUT:-460}"
DT_OUT="${DT_OUT:-0.5}"
N_T_NEG="${N_T_NEG:-60}"
MOMENT_MEAN="${MOMENT_MEAN:-0.35}"
if [[ -n "$DATA_VERSION_OVERRIDE" ]]; then
    DATA_VERSION="$DATA_VERSION_OVERRIDE"
fi
# No default. This used to fall back to v1, whose gaussian/exponential TF targets
# carry the lambda^(4/3) delay stretch on their band amplitudes (the legacy bug
# described at mock_data_generation/ad/generate_toy_data.jl:902). That failure is invisible: the sample IDs,
# the split, and every TF shape are correct, and W1 normalizes each band to unit
# mass so it does not move at all -- only per-band MAE and amplitude diagnostics are
# wrong, on half the samples. Make the caller name the dataset instead.
if [[ -z "${DATA_VERSION:-}" && -z "${JLD2_PATH:-}" ]]; then
    echo "--data_version is required (e.g. --data_version va)." >&2
    echo "Pass JLD2_PATH instead if you want to name the dataset file directly." >&2
    exit 2
fi
MODEL_VERSION="${MODEL_VERSION:-v1}"
if [[ -n "$MODEL_VERSION_OVERRIDE" ]]; then
    MODEL_VERSION="$MODEL_VERSION_OVERRIDE"
fi

YEAR_DIR="${SCRATCH_ROOT}/${PROFILE_UC}/${SPAN_TAG}"
DATA_STEM="${DATA_STEM:-toy_data_mixed_ad50_gauss25_exp25_rubinparquet_${TOTAL_SAMPLES}_${PROFILE_LC}_trueadredshift_mixeddriving_blr}"
JLD2_PATH="${JLD2_PATH:-${YEAR_DIR}/${DATA_STEM}_${SPAN_TAG}_${DATA_VERSION}.jld2}"
MODEL_STEM="${MODEL_STEM:-toy_models_mixed_ad50_gauss25_exp25_rubinparquet_${TOTAL_SAMPLES}_${PROFILE_LC}_${SPAN_TAG}_trueadredshift_mixeddriving_blr_unet_prog_tuned_ms_dual_${MODEL_VERSION}_fullrange}"
SAVE_DIR="${SAVE_DIR:-${YEAR_DIR}/${MODEL_STEM}/}"

[[ -f "$JLD2_PATH" ]] || { echo "Dataset not found: $JLD2_PATH" >&2; exit 1; }
mkdir -p "$SAVE_DIR"

# Site setup: load modules or activate your environment here if your cluster needs
# them (e.g. `module load cuda`, `conda activate DCNN2`, then export
# DCNN2_USE_SYSTEM_PYTHON=1). See scripts/hpc/cluster_env.sh.
source "$SCRIPT_DIR/scripts/hpc/cluster_env.sh"


export JULIA_NUM_THREADS="$TRAIN_THREADS"

mapfile -t DATA_META < <(
    julia --project=. -e 'using JLD2; f = jldopen(ARGS[1], "r"); try
        println(length(f["times"]))
        println(Float64(f["metadata/total_days"]))
    finally
        close(f)
    end' "$JLD2_PATH"
)

[[ ${#DATA_META[@]} -ge 2 ]] || { echo "Failed to read nT/t_max_days from $JLD2_PATH" >&2; exit 1; }
N_T="${DATA_META[0]}"
T_MAX_DAYS="${DATA_META[1]}"

DEFAULT_ARGS=(
    --no_drw
    --no_color
    --arch "$TRAIN_ARCH"
    --epochs "$EPOCHS"
    --max_channels "$MAX_CHANNELS"
    --batch_size "$TRAIN_BATCH_SIZE"
    --n_augment "$N_AUGMENT"
    --n_ensemble "$N_ENSEMBLE"
    --nT "$N_T"
    --t_max_days "$T_MAX_DAYS"
    --nT_out "$N_T_OUT"
    --dt_out "$DT_OUT"
    --nT_neg "$N_T_NEG"
    --moment_mean "$MOMENT_MEAN"
    --y_scale "$Y_SCALE"
    --seed "$SEED"
    --local false
)

echo "========================================"
echo "DCNN2 Training — SLURM job ${SLURM_JOB_ID:-local}"
echo "========================================"
echo "  Mode:        $PROFILE_UC"
echo "  Span:        $SPAN_TAG"
echo "  Dataset:     $JLD2_PATH"
echo "  Save dir:    $SAVE_DIR"
echo "  Total samples: $TOTAL_SAMPLES"
echo "  Data version:  $DATA_VERSION"
echo "  Model version: $MODEL_VERSION"
echo "  Input nT:    $N_T"
echo "  t_max_days:  $T_MAX_DAYS"
echo "  Extra args:  ${EXTRA_ARGS[*]}"
echo "  Default args:${DEFAULT_ARGS[*]}"
echo "========================================"

cd "$SCRIPT_DIR"
julia --project=. training/ad/train_rubin.jl \
    "$JLD2_PATH" \
    "$SAVE_DIR" \
    "${EXTRA_ARGS[@]}" \
    "${DEFAULT_ARGS[@]}"

echo "Training complete."
