#!/bin/bash

set -euo pipefail

SCRIPT_DIR="${DCNN2_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "$SCRIPT_DIR"

# Optional PythonCall binding and a one-time Julia instantiate (scripts/hpc/cluster_env.sh).
# Needed here because this script can be invoked directly, not only via the
# SLURM wrappers, and it forks Julia processes.
source "$SCRIPT_DIR/scripts/hpc/cluster_env.sh"


normalize_profile() {
    local raw="$1"
    case "${raw,,}" in
        wfd) echo "wfd" ;;
        ddf) echo "ddf" ;;
        *)
            echo "Unsupported profile: $raw (expected WFD or DDF)" >&2
            return 1
            ;;
    esac
}

PROFILE_INPUT="${1:-${PROFILE:-}}"
if [[ -z "$PROFILE_INPUT" ]]; then
    echo "Usage: bash mock_data_generation/ad/run_generate_profile_datasets.sh <WFD|DDF>" >&2
    exit 1
fi

PROFILE_LC="$(normalize_profile "$PROFILE_INPUT")"
PROFILE_UC="${PROFILE_LC^^}"

JULIA_BIN="${JULIA_BIN:-julia}"
SEED="${SEED:-42}"
TOTAL_SAMPLES="${TOTAL_SAMPLES:-50000}"
N_SHARDS="${N_SHARDS:-64}"
GEN_THREADS="${GEN_THREADS:-1}"
LATENT_STEPS_PER_DAY="${LATENT_STEPS_PER_DAY:-24}"
BLR_FRACTION="${BLR_FRACTION:-0.3333333333333333}"
SIMPLE_NEG_LAG_FRACTION="${SIMPLE_NEG_LAG_FRACTION:-0.05}"
SIMPLE_CHROMATIC_JITTER_SIGMA="${SIMPLE_CHROMATIC_JITTER_SIGMA:-0.05}"
# Empty means "defer to mock_data_generation/ad/generate_toy_data.jl's per-profile calibrated default"
# (PROFILE_AMPLITUDE_FIX_DEFAULT_SCALES: ddf 0.53, wfd 0.51 as of 2026-07-24).
# Set an explicit numeric value only to override that calibration.
VARIABILITY_SCALE="${VARIABILITY_SCALE:-}"
OBSERVER_BALANCE="${OBSERVER_BALANCE:-1}"
MEAN_MAG_PROFILE="${MEAN_MAG_PROFILE:-$PROFILE_LC}"
FORCE_REGENERATE="${FORCE_REGENERATE:-0}"
KEEP_SHARDS="${KEEP_SHARDS:-0}"
# RESUME=1: keep the shard temp dir from a failed run, validate each existing
# part file (complete = its last sample group is present), regenerate only the
# missing/partial shards, then merge. Shard seeds are deterministic, so the
# resumed merge is identical to an uninterrupted run.
RESUME="${RESUME:-0}"
SCRATCH_ROOT="${SCRATCH_ROOT:-${DCNN2_SCRATCH:-$SCRIPT_DIR/scratch}}"

DATA_VERSION="${DATA_VERSION:-ampfix_v1}"
DATA_STEM="${DATA_STEM:-toy_data_mixed_ad50_gauss25_exp25_rubinparquet_${TOTAL_SAMPLES}_${PROFILE_LC}_trueadredshift_mixeddriving_blr}"
PROFILE_ROOT="${SCRATCH_ROOT}/${PROFILE_UC}"
YEAR10_DIR="${PROFILE_ROOT}/10yr"
YEAR3_DIR="${PROFILE_ROOT}/3yr"
YEAR1_DIR="${PROFILE_ROOT}/1yr"
FULL_DATASET="${YEAR10_DIR}/${DATA_STEM}_10yr_${DATA_VERSION}.jld2"
TRIM_3YR_DATASET="${YEAR3_DIR}/${DATA_STEM}_3yr_${DATA_VERSION}.jld2"
TRIM_1YR_DATASET="${YEAR1_DIR}/${DATA_STEM}_1yr_${DATA_VERSION}.jld2"
TMP_DIR="${TMP_DIR:-${YEAR10_DIR}/${DATA_STEM}_${DATA_VERSION}_parts}"
MERGE_LOG="${MERGE_LOG:-${YEAR10_DIR}/${DATA_STEM}_${DATA_VERSION}.merge.log}"
TRIM_3YR_LOG="${TRIM_3YR_LOG:-${YEAR3_DIR}/${DATA_STEM}_3yr_${DATA_VERSION}.trim.log}"
TRIM_1YR_LOG="${TRIM_1YR_LOG:-${YEAR1_DIR}/${DATA_STEM}_1yr_${DATA_VERSION}.trim.log}"

if [[ "$VARIABILITY_SCALE" == "auto" || "$VARIABILITY_SCALE" == "pilot" ]]; then
    echo "VARIABILITY_SCALE=$VARIABILITY_SCALE is no longer accepted." >&2
    echo "Leave it unset to use the per-profile calibrated default, or pass a number." >&2
    exit 1
fi

mkdir -p "$YEAR10_DIR" "$YEAR3_DIR" "$YEAR1_DIR"

if (( N_SHARDS < 1 )); then
    echo "N_SHARDS must be >= 1" >&2
    exit 1
fi

run_generation() {
    echo
    echo "Generating full 10-year ${PROFILE_UC} dataset..."
    echo "  Output:           $FULL_DATASET"
    echo "  Temp shard dir:   $TMP_DIR"
    echo "  Merge log:        $MERGE_LOG"
    echo "  Samples:          $TOTAL_SAMPLES"
    echo "  Generation shards:$N_SHARDS"
    echo "  Latent cadence:   ${LATENT_STEPS_PER_DAY}x/day"
    echo "  Mean-mag profile: $MEAN_MAG_PROFILE"
    echo "  Var scale:        ${VARIABILITY_SCALE:-<per-profile calibrated default>}"

    rm -f "$FULL_DATASET"
    declare -A valid_shards=()
    if [[ "$RESUME" == "1" ]]; then
        mkdir -p "$TMP_DIR"
        echo "  RESUME=1: validating existing shard files in $TMP_DIR ..."
        while read -r shard_id status; do
            [[ "$status" == "ok" ]] && valid_shards[$shard_id]=1
        done < <("$JULIA_BIN" --project=. -e '
            using JLD2
            tmp_dir = ARGS[1]
            total = parse(Int, ARGS[2]); n_shards = parse(Int, ARGS[3])
            base = div(total, n_shards); rem = total % n_shards
            for shard in 0:(n_shards - 1)
                count = base + (shard < rem ? 1 : 0)
                count > 0 || continue
                path = joinpath(tmp_dir, "part_$(shard).jld2")
                ok = false
                if isfile(path)
                    try
                        jldopen(path, "r") do f
                            # metadata is written before the sample loop, so a
                            # partial shard still has n_samples — completeness
                            # means the LAST sample group exists.
                            ok = haskey(f, "times") &&
                                 haskey(f, "metadata/n_samples") &&
                                 haskey(f, "metadata/forward_response_model") &&
                                 String(f["metadata/forward_response_model"]) == "additive_fractional_flux_v1" &&
                                 haskey(f, "metadata/default_target_tf") &&
                                 String(f["metadata/default_target_tf"]) == "pure" &&
                                 Int(f["metadata/n_samples"]) == count &&
                                 haskey(f, "samples/$(count)")
                        end
                    catch
                        ok = false
                    end
                end
                println(shard, " ", ok ? "ok" : "bad")
            end' "$TMP_DIR" "$TOTAL_SAMPLES" "$N_SHARDS")
        echo "  RESUME=1: ${#valid_shards[@]} / $N_SHARDS shards already complete; regenerating the rest"
    else
        rm -rf "$TMP_DIR"
        mkdir -p "$TMP_DIR"
    fi

    local base_count=$(( TOTAL_SAMPLES / N_SHARDS ))
    local remainder=$(( TOTAL_SAMPLES % N_SHARDS ))
    local pids=()
    local pid_shards=()
    local part_paths=()

    for (( shard=0; shard<N_SHARDS; shard++ )); do
        local shard_count=$base_count
        if (( shard < remainder )); then
            shard_count=$(( shard_count + 1 ))
        fi
        (( shard_count > 0 )) || continue

        local part_path="${TMP_DIR}/part_${shard}.jld2"
        local part_log="${TMP_DIR}/part_${shard}.log"
        local shard_seed=$(( SEED + shard * 1000 ))
        part_paths+=("$part_path")

        if [[ -n "${valid_shards[$shard]:-}" ]]; then
            echo "  Shard $shard: existing complete part file, skipping ($part_path)"
            continue
        fi
        rm -f "$part_path"

        echo "  Launching shard $shard: n_samples=$shard_count seed=$shard_seed log=$part_log"
        (
            observer_balance_args=()
            variability_scale_args=()
            if [[ -n "$VARIABILITY_SCALE" ]]; then
                variability_scale_args=(--variability_scale "$VARIABILITY_SCALE")
            fi

            if [[ "$OBSERVER_BALANCE" == "1" ]]; then
                observer_balance_args+=(--observer_balance)
            fi
            env JULIA_NUM_THREADS="$GEN_THREADS" \
                "$JULIA_BIN" --project=. mock_data_generation/ad/generate_toy_data.jl "$part_path" \
                --continuous --n_samples "$shard_count" --tau_min 0.5 --tau_max 10.0 \
                --ad_frac 0.5 --exp_frac 0.25 --seed "$shard_seed" \
                --rubin_pipeline --cadence_profile "$PROFILE_LC" --mean_mag_profile "$MEAN_MAG_PROFILE" \
                --redshifted --true_ad_redshift --mixed_driving \
                --blr_fraction "$BLR_FRACTION" \
                --latent_steps_per_day "$LATENT_STEPS_PER_DAY" \
                --simple_neg_lag_fraction "$SIMPLE_NEG_LAG_FRACTION" \
                --simple_chromatic_jitter_sigma "$SIMPLE_CHROMATIC_JITTER_SIGMA" \
                "${observer_balance_args[@]}" \
                "${variability_scale_args[@]}"
        ) >"$part_log" 2>&1 &
        pids+=("$!")
        pid_shards+=("$shard")
    done

    for idx in "${!pids[@]}"; do
        if ! wait "${pids[$idx]}"; then
            echo "Generation shard ${pid_shards[$idx]} failed. See ${TMP_DIR}/part_${pid_shards[$idx]}.log" >&2
            exit 1
        fi
    done

    echo
    echo "Merging shard files into $FULL_DATASET ..."
    "$JULIA_BIN" --project=. mock_data_generation/ad/merge_rubin_jld2.jl \
        "$FULL_DATASET" \
        "${part_paths[@]}" \
        2>&1 | tee "$MERGE_LOG"

    if [[ "$KEEP_SHARDS" != "1" ]]; then
        rm -rf "$TMP_DIR"
    fi
}

trim_dataset() {
    local years="$1"
    local output_path="$2"
    local trim_log="$3"

    echo
    echo "Trimming ${PROFILE_UC} dataset to ${years} year(s)..."
    echo "  Input:  $FULL_DATASET"
    echo "  Output: $output_path"
    "$JULIA_BIN" --project=. mock_data_generation/ad/trim_rubin_dataset_length.jl \
        "$FULL_DATASET" \
        "$output_path" \
        "$years" \
        2>&1 | tee "$trim_log"
}

echo "============================================================"
echo "Rubin realistic ${PROFILE_UC} dataset build"
echo "============================================================"
echo "  Scratch root:      $SCRATCH_ROOT"
echo "  Data version:      $DATA_VERSION"
echo "  10yr dataset:      $FULL_DATASET"
echo "  3yr dataset:       $TRIM_3YR_DATASET"
echo "  1yr dataset:       $TRIM_1YR_DATASET"
echo "  Force regenerate:  $FORCE_REGENERATE"
echo "============================================================"

if [[ "$FORCE_REGENERATE" == "1" || ! -f "$FULL_DATASET" ]]; then
    run_generation
else
    echo
    echo "Reusing existing full 10-year dataset: $FULL_DATASET"
fi

if [[ "$FORCE_REGENERATE" == "1" || ! -f "$TRIM_3YR_DATASET" ]]; then
    trim_dataset "3" "$TRIM_3YR_DATASET" "$TRIM_3YR_LOG"
else
    echo
    echo "Reusing existing 3-year dataset: $TRIM_3YR_DATASET"
fi

if [[ "$FORCE_REGENERATE" == "1" || ! -f "$TRIM_1YR_DATASET" ]]; then
    trim_dataset "1" "$TRIM_1YR_DATASET" "$TRIM_1YR_LOG"
else
    echo
    echo "Reusing existing 1-year dataset: $TRIM_1YR_DATASET"
fi

echo
echo "All ${PROFILE_UC} datasets are ready."
