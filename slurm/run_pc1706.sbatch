#!/bin/bash
#SBATCH -J pc1706-verify
#SBATCH -A m5446
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -t 00:08:00
#SBATCH -c 4
#SBATCH --mem=8G

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PC1706_REPO_IN="${PC1706_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
_PC1706_TRACES_IN="${PC1706_TRACES:-${_PC1706_REPO_IN}/../traces}"

if [ -n "${PC1706_ENV_SH:-}" ] && [ -f "$PC1706_ENV_SH" ]; then
  # shellcheck disable=SC1090
  source "$PC1706_ENV_SH"
elif [ -f "${_PC1706_REPO_IN}/../../../repairs/round8/env.sh" ]; then
  # shellcheck disable=SC1091
  source "${_PC1706_REPO_IN}/../../../repairs/round8/env.sh"
fi

# Re-assign after env.sh in case site env exports TRACES
REPO="$_PC1706_REPO_IN"
TRACES="$_PC1706_TRACES_IN"
mkdir -p "$TRACES"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1
export PC1706_CPP_BIN="${TRACES}/pc1706_cross_check"

echo "=== ENV ==="
echo "REPO=$REPO"
which python3 g++

echo "=== COMPILE C++17 STRICT ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$PC1706_CPP_BIN" "$REPO/src/cross_check.cpp" -lm

echo "=== RUN 1 (with convergence + manifest) ==="
python3 -B "$REPO/src/verify_all.py" --convergence --write-manifest
cp "$REPO/results/summary.json" "$TRACES/summary_run1.json"
cp "$REPO/results/convergence.json" "$TRACES/convergence_run1.json"
cp "$REPO/results/manifest.json" "$TRACES/manifest_run1.json"

echo "=== RUN 2 (double-run byte identity check) ==="
python3 -B "$REPO/src/verify_all.py" --convergence --write-manifest
cmp "$TRACES/summary_run1.json" "$REPO/results/summary.json"
cmp "$TRACES/convergence_run1.json" "$REPO/results/convergence.json"
cmp "$TRACES/manifest_run1.json" "$REPO/results/manifest.json"
echo "DOUBLE_RUN_BYTE_IDENTICAL=OK"

echo "=== TAMPER TESTS (41) ==="
python3 -B "$REPO/src/run_tamper_tests.py" > "$TRACES/tamper_report.json"
python3 -B -c 'import json, sys; d=json.load(open(sys.argv[1])); print("TAMPER:", d["passed"], "/", d["total"], "ALL_PASSED:", d["all_passed"]); assert d["all_passed"]' "$TRACES/tamper_report.json"

echo "=== DYNAMIC AUDIT ==="
python3 -B "$REPO/src/audit_submission.py" > "$TRACES/audit_report.json"
python3 -B -c 'import json, sys; d=json.load(open(sys.argv[1])); print("AUDIT:", d["checked_by_calculation"], d["passed_count"], "/", d["total_checks"], "PYC:", d["PYC_COUNT"], "LEAK:", d["LEAK_HITS"]); assert d["checked_by_calculation"]' "$TRACES/audit_report.json"

echo "=== JOB COMPLETE ==="
