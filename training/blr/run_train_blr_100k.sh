#!/bin/bash

set -euo pipefail

SCRIPT_DIR="${DCNN2_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
WORKDIR="${BLR_100K_WORKDIR:-${DCNN2_SCRATCH:-$SCRIPT_DIR/scratch}/blr_100k_signed_hybrid25_v1}"

export BLR_50K_SCRIPT_DIR="$SCRIPT_DIR"
export BLR_50K_WORKDIR="$WORKDIR"
export BLR_50K_CACHE="${BLR_100K_CACHE:-$WORKDIR/tensor_cache_100000.h5}"
export BLR_50K_MODELS="${BLR_100K_MODELS:-$WORKDIR/models_nested1d_signed_hybrid25_v1}"
export BLR_DATASET_LABEL="BLR 100k signed-hybrid25"
export BLR_RESIDENT_ESTIMATE="about 189 GiB (256 GiB Slurm request)"
export BLR_SBATCH_MEM="${BLR_100K_MEMORY:-256G}"
export BLR_WORKER_SCRIPT="$SCRIPT_DIR/mock_data_generation/blr/blr_100k_worker.jl"
export BLR_SBATCH_JOB_NAME="dcnn2_blr100k_train"
export BLR_SBATCH_OUTPUT="${BLR_100K_SBATCH_OUTPUT:-}"
export BLR_SBATCH_ERROR="${BLR_100K_SBATCH_ERROR:-}"

# The shared grouped-member launcher retains the staged training recipe. The 100k wrapper
# selects fresh versioned paths and adds host-memory margin above the 189 GiB tensor payload.
exec bash "$SCRIPT_DIR/training/blr/run_train_blr_50k.sh" "$@"
