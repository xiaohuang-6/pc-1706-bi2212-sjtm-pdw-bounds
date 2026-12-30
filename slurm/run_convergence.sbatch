#!/bin/bash
#SBATCH -J pc1706-conv
#SBATCH -A m5446
#SBATCH -C cpu
#SBATCH -q shared
#SBATCH -t 00:08:00
#SBATCH -c 4
#SBATCH --mem=8G

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${PC1706_REPO:-$(cd "$SCRIPT_DIR/.." && pwd)}"
if [ -n "${PC1706_ENV_SH:-}" ] && [ -f "$PC1706_ENV_SH" ]; then
  # shellcheck disable=SC1090
  source "$PC1706_ENV_SH"
elif [ -f "${REPO}/../../../repairs/round8/env.sh" ]; then
  # shellcheck disable=SC1091
  source "${REPO}/../../../repairs/round8/env.sh"
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1

python3 -B -c '
import json, pathlib, sys
repo = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
import bdg_and_gl
lit = json.loads((repo / "data" / "literature_inputs.json").read_text())
conv = bdg_and_gl.run_convergence_sweep(lit)
print(json.dumps(conv, indent=2, sort_keys=True))
' "$REPO"
