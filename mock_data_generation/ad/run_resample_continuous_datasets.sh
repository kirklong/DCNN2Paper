#!/bin/bash
#
# Build the continuously-sampled variable-length datasets.
#
# Reuses the 10-year parents that mock_data_generation/ad/run_generate_profile_datasets.sh already produced —
# nothing is regenerated. Each sample keeps its own observation span, drawn uniformly from
# [MIN_YEARS, MAX_YEARS] and rounded to whole days, so the resulting file trains one model
# across a continuum of baselines instead of three specialists.
#
# Because the spans come from trimming the SAME parent objects the existing 1/3/10yr
# specialists were built from, the objects and transfer functions are identical and the
# per-baseline comparison against those specialists is controlled.
#
#   bash mock_data_generation/ad/run_resample_continuous_datasets.sh WFD  --data_version aug
#   bash mock_data_generation/ad/run_resample_continuous_datasets.sh DDF  --data_version aug
#   bash mock_data_generation/ad/run_resample_continuous_datasets.sh both --data_version aug
#
# Flags (preferred — they survive sbatch, unlike environment variables):
#   --data_version NAME   Dataset version suffix on the parent, e.g. aug   [ampfix_v1]
#   --min_years F         Shortest span, years                             [1.0]
#   --max_years F         Longest span, years                              [10.0]
#   --seed N              RNG seed for the span draws                      [42]
#   --total_samples N     Sample count used in path reconstruction         [50000]
#   --scratch_root DIR    Scratch root                                     [$DCNN2_SCRATCH, else <repo>/scratch]
#   --force               Rebuild even if the output already exists
#
# The same names work as environment variables (DATA_VERSION, MIN_YEARS, ...), but a flag
# always wins. Prefer flags under sbatch: a bare `DATA_VERSION=aug` on its own line is a
# shell variable, not an exported one, so the batch job never sees it.
#
# N_SIBLINGS > 1 emits several length draws per parent object. Do NOT use it until
# loadRubinData splits on `parent_sample_id`: the split is positional today, so siblings
# would land on both sides of train/test and leak the target.

set -euo pipefail

SCRIPT_DIR="${DCNN2_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "$SCRIPT_DIR"

# Optional PythonCall binding and a one-time Julia instantiate (scripts/hpc/cluster_env.sh).
source "$SCRIPT_DIR/scripts/hpc/cluster_env.sh"

JULIA_BIN="${JULIA_BIN:-julia}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-50000}"
SCRATCH_ROOT="${SCRATCH_ROOT:-${DCNN2_SCRATCH:-$SCRIPT_DIR/scratch}}"
DATA_VERSION="${DATA_VERSION:-ampfix_v1}"
MIN_YEARS="${MIN_YEARS:-1.0}"
MAX_YEARS="${MAX_YEARS:-10.0}"
RESAMPLE_SEED="${RESAMPLE_SEED:-42}"
N_SIBLINGS="${N_SIBLINGS:-1}"
FORCE_REGENERATE="${FORCE_REGENERATE:-0}"

# ── Flag parsing ──────────────────────────────────────────────────────────────
# Flags override the environment defaults resolved above.
POSITIONAL=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --data_version|--data-version)   DATA_VERSION="$2"; shift 2 ;;
        --data_version=*|--data-version=*) DATA_VERSION="${1#*=}"; shift ;;
        --min_years|--min-years)         MIN_YEARS="$2"; shift 2 ;;
        --min_years=*|--min-years=*)     MIN_YEARS="${1#*=}"; shift ;;
        --max_years|--max-years)         MAX_YEARS="$2"; shift 2 ;;
        --max_years=*|--max-years=*)     MAX_YEARS="${1#*=}"; shift ;;
        --seed)                          RESAMPLE_SEED="$2"; shift 2 ;;
        --seed=*)                        RESAMPLE_SEED="${1#*=}"; shift ;;
        --total_samples|--total-samples) TOTAL_SAMPLES="$2"; shift 2 ;;
        --total_samples=*|--total-samples=*) TOTAL_SAMPLES="${1#*=}"; shift ;;
        --scratch_root|--scratch-root)   SCRATCH_ROOT="$2"; shift 2 ;;
        --scratch_root=*|--scratch-root=*) SCRATCH_ROOT="${1#*=}"; shift ;;
        --n_siblings|--n-siblings)       N_SIBLINGS="$2"; shift 2 ;;
        --n_siblings=*|--n-siblings=*)   N_SIBLINGS="${1#*=}"; shift ;;
        --force)                         FORCE_REGENERATE=1; shift ;;
        -h|--help)                       sed -n '2,32p' "$0"; exit 0 ;;
        -*)  echo "Unknown flag: $1" >&2; exit 1 ;;
        *)   POSITIONAL+=("$1"); shift ;;
    esac
done
set -- "${POSITIONAL[@]+"${POSITIONAL[@]}"}"

if (( N_SIBLINGS > 1 )); then
    echo "N_SIBLINGS=$N_SIBLINGS requires group-aware train/test splitting in loadRubinData." >&2
    echo "The split is positional today, so siblings of one object would leak across it." >&2
    echo "Split on parent_sample_id first, then remove this guard." >&2
    exit 1
fi

normalize_profile() {
    case "${1,,}" in
        wfd) echo "wfd" ;;
        ddf) echo "ddf" ;;
        *) echo "Unsupported profile: $1 (expected WFD, DDF, or both)" >&2; return 1 ;;
    esac
}

resample_profile() {
    local profile_lc="$1"
    local profile_uc="${profile_lc^^}"

    local data_stem="${DATA_STEM:-toy_data_mixed_ad50_gauss25_exp25_rubinparquet_${TOTAL_SAMPLES}_${profile_lc}_trueadredshift_mixeddriving_blr}"
    local profile_root="${SCRATCH_ROOT}/${profile_uc}"
    local parent="${profile_root}/10yr/${data_stem}_10yr_${DATA_VERSION}.jld2"
    local out_dir="${profile_root}/cont"
    local out="${out_dir}/${data_stem}_cont_${DATA_VERSION}.jld2"
    local log="${out_dir}/${data_stem}_cont_${DATA_VERSION}.resample.log"

    if [[ ! -f "$parent" ]]; then
        echo "Missing 10-year parent for ${profile_uc}: $parent" >&2
        echo "Run: bash mock_data_generation/ad/run_generate_profile_datasets.sh ${profile_uc}" >&2
        return 1
    fi

    mkdir -p "$out_dir"

    if [[ "$FORCE_REGENERATE" != "1" && -f "$out" ]]; then
        echo
        echo "Reusing existing continuous ${profile_uc} dataset: $out"
        return 0
    fi

    echo
    echo "Resampling ${profile_uc} to continuous spans..."
    echo "  Parent: $parent"
    echo "  Output: $out"
    "$JULIA_BIN" --project=. mock_data_generation/ad/resample_rubin_dataset_lengths.jl \
        "$parent" "$out" \
        --min_years "$MIN_YEARS" \
        --max_years "$MAX_YEARS" \
        --seed "$RESAMPLE_SEED" \
        --n_siblings "$N_SIBLINGS" \
        2>&1 | tee "$log"
}

PROFILE_INPUT="${1:-${PROFILE:-}}"
if [[ -z "$PROFILE_INPUT" ]]; then
    echo "Usage: bash mock_data_generation/ad/run_resample_continuous_datasets.sh <WFD|DDF|both>" >&2
    exit 1
fi

echo "============================================================"
echo "Continuous variable-length dataset build"
echo "============================================================"
echo "  Scratch root:     $SCRATCH_ROOT"
echo "  Data version:     $DATA_VERSION"
echo "  Span draw:        uniform [$MIN_YEARS, $MAX_YEARS] yr, rounded to whole days"
echo "  Seed:             $RESAMPLE_SEED"
echo "  Siblings/object:  $N_SIBLINGS"
echo "  Force regenerate: $FORCE_REGENERATE"
echo "============================================================"

if [[ "${PROFILE_INPUT,,}" == "both" ]]; then
    resample_profile "wfd"
    resample_profile "ddf"
else
    resample_profile "$(normalize_profile "$PROFILE_INPUT")"
fi

echo
echo "Done. Train with --data pointing at the *_cont_*.jld2 file."
echo "Note: any DRW cache must be rebuilt from the resampled file — the loader now rejects"
echo "a cache whose input_path does not match, because a parent-built cache would leak"
echo "post-cutoff information while passing every shape check."
