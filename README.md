# OpenRSI Physics Commons `PC-1706` — Partial Result

**Problem:** Origin of zero-field eight-cell gap modulations in Bi-2212 ([`PC-1706`](https://openrsi.foundation/openrsi-physics/commons/p/PC-001706/)).

**Scope (honest partial result):** The microscopic origin of the zero-field $8a_0$ superconducting gap modulation in near-optimally doped Bi-2212 ($p \approx 0.17$) remains **open / inconclusive** without new phase-sensitive experiments. This repository provides a reproducible, falsifiable quantitative analysis combining:

1. **Exact coherent-junction SJTM harmonic-ratio bounds & audit of independent pair-tunneling derivations** (`src/sjtm_theory.py`):
   - Symbolic audit (SymPy) of the `8a_0 -> 4a_0` mappings in Du et al. (2020, `arXiv:2109.14033v1`, Methods C.2) and Chen et al. (2022, `arXiv:2206.03910v1`, SI Sec. 2 Eqns. 8–11), showing the single-momentum Fulde-Ferrell ansatz yields zero spatial modulation, the phase derivative of a standing-wave free energy varies as $\cos(Q\delta)$ rather than $\sin(Q\delta)$, and dropping the coherent cross-term $2 I_0 I_Q \cos\alpha \cos(Q\delta)$ violates single-junction Josephson CPR maximization and Ivanchenko–Zil'berman thermal phase averaging.
   - Certified 80-digit (`python-flint` Arb) harmonic-ratio bounds separating locked $8a_0$ PDW ($\alpha = 0, \pi$), phase-unlocked/quadrature $8a_0$ PDW ($\cos\alpha = 0$), the cusp model $|I_0| + |I_Q||\cos(Q\delta)|$ ($|a_{4Q}|/|a_{2Q}| = 1/5$), and direct $4a_0$ modulations, across finite Gaussian tip apertures $\sigma_t / a_0 \in [0, \infty)$.
   - Exact Ising-domain PSD linewidth check ($\xi = 15\,\text{nm}$), phase-diffusion locking bound via modified Bessel functions $I_1(\beta)/I_0(\beta)$, and twisted-bilayer Bi-2212 moiré momentum-filter angle $\theta = 2\arcsin(1/16)$.
2. **Self-consistent 2D $d$-wave tight-binding BdG, GL defect theorem, and $4a_0$ plaquette packing bounds** (`src/bdg_and_gl.py`):
   - Exact $M=8$ Bloch supercell ($16\times 16$ Hermitian BdG) calibrated to $p = 0.17$, $t' = -0.3t$ (Choubey et al. 2020, `arXiv:2002.11654v2`), and $\Delta_d(Q)/\Delta_0 = 6/37$ (Du et al. 2020), contrasting pairing-driven Model A against potential/CDW-driven Model B via the dimensionless pairing-to-charge ratio $\mathcal{R}_{P/C}$ and $d$-form-factor LDOS harmonic ratio.
   - Exact Ginzburg–Landau cubic-coupling proof that $\Delta\phi_Q = \pm\pi$ around $2\pi$ dislocations of $\rho_{2Q}$ occurs even for a purely real density wave with zero Cooper-pair gauge-phase winding.
   - Exact packing bound for hard-core non-overlapping two-hole $4a_0\times 4a_0$ molecular-orbital plaquettes (Yao et al. 2026, `arXiv:2609.09615v1`, PRL 137, 156001): jamming at $p_{\max} = 2/16 = 0.125 < 0.17$.
3. **Independent zero-warning ISO C++17 cross-check** (`src/cross_check.cpp`):
   - Standalone `-std=c++17 -O2 -Wall -Wextra -Werror` verification of CPR maximization, thermal averages, harmonic inversions, cusp ratios, finite-tip quadrature, moiré angle, and a 16×16 complex Hermitian Jacobi eigensolver for the BdG benchmark.
4. **Tamper testing & dynamic audit** (`src/run_tamper_tests.py`, `src/audit_submission.py`):
   - 37 mutation/tamper tests, strict refusal of `-O` / `-OO` / `PYTHONOPTIMIZE` with exit code `2`, `PYC_COUNT=0`, `LEAK_HITS=0`, and SHA-256 `results/manifest.json`.

## Reproducing

```bash
export PYTHONDONTWRITEBYTECODE=1
export PC1706_CPP_BIN=/tmp/pc1706_cross_check
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$PC1706_CPP_BIN" src/cross_check.cpp -lm
python3 -B src/verify_all.py --convergence --write-manifest
python3 -B src/run_tamper_tests.py
python3 -B src/audit_submission.py
```

Or on Slurm:

```bash
PC1706_REPO="$(pwd)" PC1706_TRACES="$(pwd)/../traces" PC1706_ENV_SH=/path/to/env.sh \
  sbatch -o /path/to/traces/slurm_%j.out -e /path/to/traces/slurm_%j.err slurm/run_pc1706.sbatch
```

## License

Code is licensed under Apache-2.0 (`LICENSE`). No third-party PDFs or TeX sources are redistributed; `data/literature_inputs.json` records only pinned public URLs and cited parameters.
