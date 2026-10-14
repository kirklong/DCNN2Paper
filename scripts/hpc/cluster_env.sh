#!/bin/bash
# Optional environment setup, sourced by every launcher. Safe to source repeatedly.
#
# By default it only instantiates the Julia environment once per shell tree, and
# PythonCall builds the Python environment declared in CondaPkg.toml automatically.
#
# Optional variables (all unset by default):
#   DCNN2_USE_SYSTEM_PYTHON=1  Bind PythonCall to the `python` on PATH instead of a
#                              CondaPkg-built environment. Use this on a cluster where you
#                              maintain your own environment (e.g. one whose jax matches the
#                              site CUDA): activate it, then submit.
#   DCNN2_JULIA_DEPOT=DIR      Prepend DIR to JULIA_DEPOT_PATH, e.g. when $HOME has a small
#                              quota. Julia installs into the first depot on the path.
#   DCNN2_PKG_READY=1          Skip the instantiate step (exported automatically after it
#                              succeeds, so forked shard processes do not repeat it).
#
# Check which interpreter PythonCall will use before submitting a batch job:
#   source scripts/hpc/cluster_env.sh
#   julia --project=. -e 'using PythonCall; println(pyconvert(String, pyimport("sys").executable))'

# ── PythonCall binding (opt-in) ──────────────────────────────────────────────────
if [[ "${DCNN2_USE_SYSTEM_PYTHON:-0}" == "1" ]]; then
    _dcnn2_py="$(command -v python)"
    if [[ -z "$_dcnn2_py" ]]; then
        echo "scripts/hpc/cluster_env.sh: DCNN2_USE_SYSTEM_PYTHON=1 but no python on PATH; activate your environment first" >&2
        return 1 2>/dev/null || exit 1
    fi
    export JULIA_CONDAPKG_BACKEND=Null
    export JULIA_PYTHONCALL_EXE="$_dcnn2_py"
fi

# ── Julia depot (opt-in) ─────────────────────────────────────────────────────────
if [[ -n "${DCNN2_JULIA_DEPOT:-}" ]]; then
    case ":${JULIA_DEPOT_PATH:-}:" in
        *":$DCNN2_JULIA_DEPOT:"*) ;;
        *) export JULIA_DEPOT_PATH="$DCNN2_JULIA_DEPOT${JULIA_DEPOT_PATH:+:$JULIA_DEPOT_PATH}" ;;
    esac
fi

# ── Instantiate once per shell tree ──────────────────────────────────────────────
# Generation forks many Julia processes at once; installing and precompiling once,
# serially, up front avoids them all contending for the same depot.
if [[ "${DCNN2_PKG_READY:-0}" != "1" ]]; then
    _dcnn2_repo="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
    echo "  instantiating Julia environment (once per session) ..."
    if julia --project="$_dcnn2_repo" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'; then
        export DCNN2_PKG_READY=1
    else
        echo "scripts/hpc/cluster_env.sh: Pkg.instantiate/precompile FAILED; fix before submitting jobs" >&2
        return 1 2>/dev/null || exit 1
    fi
fi

echo "  PythonCall    -> ${JULIA_PYTHONCALL_EXE:-CondaPkg environment}"
echo "  Julia depot   -> ${JULIA_DEPOT_PATH:-default}"
