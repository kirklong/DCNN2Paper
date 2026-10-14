#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash mock_data_generation/blr/launch_blr_100k_generation.sh [WORKDIR] [N_WORKERS] [--dry-run]

Defaults:
  WORKDIR    ${DCNN2_SCRATCH:-<repo>/scratch}/blr_100k_signed_hybrid25_v1
  N_WORKERS  64

Generates 14,062 base maps, adds 4,688 split-safe hybrids (25% of the final pool), and
crosses the final 18,750-map pool into 100,000 observations. Validated global-ID parts
are resumable.
EOF
}

DRY_RUN=false
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=true ;;
        --help|-h) usage; exit 0 ;;
        *) POSITIONAL+=("$arg") ;;
    esac
done

[[ ${#POSITIONAL[@]} -le 2 ]] || { usage >&2; exit 2; }

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKDIR="${POSITIONAL[0]:-${DCNN2_SCRATCH:-$REPO_DIR/scratch}/blr_100k_signed_hybrid25_v1}"
N_WORKERS="${POSITIONAL[1]:-${SLURM_CPUS_PER_TASK:-64}}"
[[ "$N_WORKERS" =~ ^[1-9][0-9]*$ ]] || {
    echo "N_WORKERS must be a positive integer" >&2; exit 2;
}
(( N_WORKERS <= 14062 )) || { echo "N_WORKERS cannot exceed 14,062 base maps" >&2; exit 2; }

BASE_POOL="$WORKDIR/tf_pool_base_14062.jld2"
POOL="$WORKDIR/tf_pool_18750.jld2"
MANIFEST="$WORKDIR/split_manifest.jld2"
CROSSED="$WORKDIR/crossed_100000.jld2"
CACHE="$WORKDIR/tensor_cache_100000.h5"
REPORT="$WORKDIR/DATASET_MANIFEST.md"
WORKER="$REPO_DIR/mock_data_generation/blr/blr_100k_worker.jl"
LOG_DIR="$WORKDIR/logs"
JULIA=(julia --project="$REPO_DIR" "$WORKER")

print_command() {
    printf '  '
    printf '%q ' "$@"
    printf '\n'
}

run_command() {
    print_command "$@"
    "$@"
}

run_or_print() {
    if $DRY_RUN; then
        print_command "$@"
    else
        run_command "$@"
    fi
}

run_ranges() {
    local label="$1" mode="$2" total="$3"
    local chunk=$(( (total + N_WORKERS - 1) / N_WORKERS ))
    local -a pids=() ranges=()
    local worker_id lo hi log_path
    echo "$label: $N_WORKERS workers, global TF-ID chunk size $chunk"
    for ((worker_id=1; worker_id<=N_WORKERS; worker_id++)); do
        lo=$(( (worker_id - 1) * chunk + 1 ))
        (( lo <= total )) || break
        hi=$(( lo + chunk - 1 ))
        (( hi > total )) && hi=$total
        if [[ "$mode" == "tf-range" ]]; then
            cmd=("${JULIA[@]}" "$mode" "$BASE_POOL" "$lo" "$hi")
        else
            cmd=("${JULIA[@]}" "$mode" "$POOL" "$CROSSED" "$MANIFEST" "$lo" "$hi")
        fi
        log_path="$LOG_DIR/${mode}_${lo}_${hi}.log"
        if $DRY_RUN; then
            print_command "${cmd[@]}"
        else
            "${cmd[@]}" >"$log_path" 2>&1 &
            pids+=("$!")
            ranges+=("$lo:$hi:$log_path")
        fi
    done
    $DRY_RUN && return 0

    local failed=0 status range
    for worker_id in "${!pids[@]}"; do
        if wait "${pids[$worker_id]}"; then
            :
        else
            status=$?
            range="${ranges[$worker_id]}"
            echo "FAILED $mode shard ${range%%:*} (exit $status); log ${range##*:}" >&2
            tail -40 "${range##*:}" >&2 || true
            failed=1
        fi
    done
    (( failed == 0 )) || return 1
}

echo "DCNN2 BLR 100k signed-hybrid25 production generation"
echo "  repository: $REPO_DIR"
echo "  workdir:    $WORKDIR"
echo "  workers:    $N_WORKERS"
echo "  seed:       271828 (hybrids 314159)"
echo "  design:     14,062 base + 4,688 hybrid maps -> 100,000 observations"
echo "  negative:   10% of base parametric maps"
echo "  shapes:     ridge, Gaussian/exponential ellipses, separable exponential, blobs"
echo "  clouds:     100,000 short / 250,000 long"
echo "  disk wind:  256 x 512 (131,072 points)"

if $DRY_RUN; then
    echo "DRY RUN: no directories or artifacts will be written"
else
    mkdir -p "$WORKDIR" "$LOG_DIR"
    if [[ -f "$CACHE" && -f "$MANIFEST" ]]; then
        run_command "${JULIA[@]}" validate-cache "$CACHE" "$MANIFEST"
        echo "Existing production cache is ready: $CACHE"
        exit 0
    fi
fi

run_ranges "STAGE 1/6 base transfer-function parts" tf-range 14062
run_or_print "${JULIA[@]}" tf-merge "$BASE_POOL"
echo "STAGE 2/6 verified base merge"
run_or_print "${JULIA[@]}" hybridize "$BASE_POOL" "$POOL"
run_or_print "${JULIA[@]}" manifest "$POOL" "$MANIFEST"
echo "STAGE 3/6 split-safe hybrid pool and manifest"
run_ranges "STAGE 4/6 crossed-observation parts" obs-range 18750
run_or_print "${JULIA[@]}" obs-merge "$POOL" "$CROSSED" "$MANIFEST"
echo "STAGE 5/6 verified observation merge"
run_or_print "${JULIA[@]}" finalize "$POOL" "$CROSSED" "$MANIFEST" "$CACHE" "$REPORT"
$DRY_RUN && exit 0
echo "Generation complete: $CACHE"
