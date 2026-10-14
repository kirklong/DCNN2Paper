#!/bin/bash
#SBATCH --job-name=dcnn2_blr_100k
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
# Site-specific options (account, partition, QoS, GPU type) are not set here; add
# them at submission, e.g. `sbatch -A <account> -p <partition> --qos=<qos> ...`.

set -euo pipefail

SCRIPT_DIR="${DCNN2_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
WORKDIR="${BLR_100K_WORKDIR:-${DCNN2_SCRATCH:-$SCRIPT_DIR/scratch}/blr_100k_signed_hybrid25_v1}"
N_WORKERS="${BLR_100K_WORKERS:-${SLURM_CPUS_PER_TASK:-64}}"

export JULIA_NUM_THREADS=1
# Site setup: load modules or activate your environment here if your cluster needs
# them (e.g. `module load cuda`, `conda activate DCNN2`, then export
# DCNN2_USE_SYSTEM_PYTHON=1). See scripts/hpc/cluster_env.sh.
source "$SCRIPT_DIR/scripts/hpc/cluster_env.sh"

echo "SLURM job:  ${SLURM_JOB_ID:-manual}"
echo "Repository: $SCRIPT_DIR"
echo "Workdir:    $WORKDIR"
echo "Workers:    $N_WORKERS"

cd "$SCRIPT_DIR"
bash mock_data_generation/blr/launch_blr_100k_generation.sh "$WORKDIR" "$N_WORKERS"
