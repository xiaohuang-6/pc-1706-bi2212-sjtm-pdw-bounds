"""Main deterministic verification driver for OpenRSI PC-1706.

Refuses Python optimization flags (-O, -OO, PYTHONOPTIMIZE) with exit code 2.
Runs SymPy symbolic proofs, 80-dps python-flint Arb interval bounds,
calibrated 2D d-wave BdG + GL defect + plaquette packing calculations,
and independent zero-warning ISO C++17 cross-checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys

# Strictly refuse -O / -OO / PYTHONOPTIMIZE with literal exit 2
if not __debug__ or sys.flags.optimize > 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is strictly refused.\n")
    sys.exit(2)

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bdg_and_gl  # noqa: E402
import sjtm_theory  # noqa: E402


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def run_cpp_crosscheck(bdg_bench: dict, bin_path: pathlib.Path) -> dict:
    if not bin_path.exists():
        cmd_compile = [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(bin_path),
            str(ROOT / "src" / "cross_check.cpp"),
            "-lm",
        ]
        subprocess.check_call(cmd_compile)
    cmd_run = [
        str(bin_path),
        f"{bdg_bench['Kx']:.17g}",
        f"{bdg_bench['ky']:.17g}",
        f"{bdg_bench['mu']:.17g}",
        f"{bdg_bench['t_prime']:.17g}",
        f"{bdg_bench['cdw_amp']:.17g}",
        f"{bdg_bench['pdw_amp']:.17g}",
        f"{bdg_bench['Delta0']:.17g}",
    ]
    out = subprocess.check_output(cmd_run, text=True)
    return json.loads(out)


def main() -> int:
    lit_path = ROOT / "data" / "literature_inputs.json"
    lit = json.loads(lit_path.read_text(encoding="utf-8"))

    sym_res = sjtm_theory.symbolic_proofs()
    arb_res = sjtm_theory.arb_precision_bounds(lit)
    bdg_res = bdg_and_gl.run_bdg_suite(lit, nKx=16, nky=64)
    # Attach Fermi-surface extended s-wave average to SJTM summary
    arb_res["s_ext_avg_fermi"] = bdg_res["bare_lindhard_d_ff"]["s_ext_fermi_surface_avg"]

    # Build C++ binary outside repo/ if PC1706_CPP_BIN is provided, else /tmp/pc1706_cross_check
    cpp_bin = pathlib.Path(os.environ.get("PC1706_CPP_BIN", "/tmp/pc1706_cross_check"))
    cpp_res = run_cpp_crosscheck(bdg_res["cpp_bdg_benchmark"], cpp_bin)

    # Compare C++ vs Python/Arb quantitatively
    py_evals = bdg_res["cpp_bdg_benchmark"]["evals"]
    cpp_evals = cpp_res["bdg_evals"]
    bdg_eig_max_diff = max(abs(a - b) for a, b in zip(py_evals, cpp_evals))

    chen_inv = arb_res["inversions"]["chen_2022_nematic_full"]
    diffs = {
        "eta_chen": abs(float(chen_inv["eta_IQ_over_I0"]) - cpp_res["eta_chen_0p0389"]),
        "RQ_chen": abs(float(chen_inv["RQ_locked_alpha_0_or_pi"]) - cpp_res["RQ_chen_dft"]),
        "R2Q_chen": abs(float(chen_inv["R2Q"]) - cpp_res["R2Q_chen_dft"]),
        "ratio_RQ_over_R2Q_chen": abs(float(chen_inv["ratio_RQ_over_R2Q_locked"]) - cpp_res["ratio_RQ_over_R2Q_chen"]),
        "deg_lim_1": abs(float(chen_inv["max_dev_from_pi_over_2_deg_for_RQ_le_R2Q"]) - cpp_res["deg_lim_RQ_le_R2Q"]),
        "deg_lim_02": abs(float(chen_inv["max_dev_from_pi_over_2_deg_for_RQ_le_0p2_R2Q"]) - cpp_res["deg_lim_RQ_le_0p2_R2Q"]),
        "cusp_4Q_over_2Q": abs(0.2 - cpp_res["cusp_ratio_4Q_over_2Q"]),
        "cusp_6Q_over_2Q": abs((3.0 / 35.0) - cpp_res["cusp_ratio_6Q_over_2Q"]),
        "rect_eta": abs(float(arb_res["rectified_linear_Ic_check"]["eta_for_a2_over_a0_0p0389"]) - cpp_res["rect_eta"]),
        "rect_a1_over_a0": abs(float(arb_res["rectified_linear_Ic_check"]["a1_over_a0_at_that_eta"]) - cpp_res["rect_a1_over_a0"]),
        "rect_a4_over_a2": abs(float(arb_res["rectified_linear_Ic_check"]["a4_over_a2_at_that_eta"]) - cpp_res["rect_a4_over_a2"]),
        "theta_moire_deg": abs(float(arb_res["twisted_bilayer_moire_filter"]["theta_deg_exact_1_8"]) - cpp_res["theta_moire_deg"]),
        "bdg_eig_max_diff": bdg_eig_max_diff,
    }

    summary = {
        "problem": "PC-1706",
        "scope_status": "partial_result_origin_open",
        "literature_sha256": _sha256(lit_path),
        "symbolic_proofs": sym_res,
        "sjtm_arb_80dps": arb_res,
        "bdg_gl_packing": bdg_res,
        "cpp17_crosscheck": {
            "raw": cpp_res,
            "abs_diffs_vs_python_arb": diffs,
            "max_analytic_diff": max(
                diffs["eta_chen"],
                diffs["RQ_chen"],
                diffs["R2Q_chen"],
                diffs["ratio_RQ_over_R2Q_chen"],
                diffs["deg_lim_1"],
                diffs["deg_lim_02"],
                diffs["rect_eta"],
                diffs["rect_a1_over_a0"],
                diffs["rect_a4_over_a2"],
                diffs["theta_moire_deg"],
                diffs["bdg_eig_max_diff"],
            ),
            "cusp_4Q_over_2Q_err": diffs["cusp_4Q_over_2Q"],
            "cusp_6Q_over_2Q_err": diffs["cusp_6Q_over_2Q"],
        },
    }

    if "--convergence" in sys.argv:
        conv = bdg_and_gl.run_convergence_sweep(lit)
        _write_json(ROOT / "results" / "convergence.json", conv)

    _write_json(ROOT / "results" / "summary.json", summary)

    if "--write-manifest" in sys.argv:
        tracked_rel = [
            "LICENSE",
            "README.md",
            "data/literature_inputs.json",
            "src/sjtm_theory.py",
            "src/bdg_and_gl.py",
            "src/cross_check.cpp",
            "src/verify_all.py",
            "src/audit_submission.py",
            "src/run_tamper_tests.py",
            "slurm/run_pc1706.sbatch",
            "slurm/run_convergence.sbatch",
            "results/summary.json",
        ]
        conv_p = ROOT / "results" / "convergence.json"
        if conv_p.exists():
            tracked_rel.append("results/convergence.json")
        files_map = {}
        for rel in sorted(tracked_rel):
            p = ROOT / rel
            if p.exists():
                files_map[rel] = {"sha256": _sha256(p), "bytes": p.stat().st_size}
        _write_json(
            ROOT / "results" / "manifest.json",
            {"schema": "pc1706-manifest-v1", "files": files_map},
        )

    # Dynamic assertions (never run under -O because refused above)
    assert sym_res["max_exact_residual_nonzero_count"] == 0, sym_res
    assert summary["cpp17_crosscheck"]["max_analytic_diff"] < 1e-11, diffs
    assert diffs["cusp_4Q_over_2Q"] < 1e-8, diffs
    assert diffs["cusp_6Q_over_2Q"] < 1e-8, diffs
    assert cpp_res["max_cpr_err"] < 1e-12, cpp_res["max_cpr_err"]
    assert cpp_res["max_thermal_avg_err"] < 1e-12, cpp_res["max_thermal_avg_err"]
    assert cpp_res["tip_quadrature_err"] < 1e-6, cpp_res["tip_quadrature_err"]
    assert bdg_res["uniform_bcs_supercell_check"]["n_err"] < 1e-12
    assert bdg_res["uniform_bcs_supercell_check"]["pair_x_err"] < 1e-12
    assert bdg_res["model_A_pdw_driven"]["convergence_diff"] < 1e-9
    assert bdg_res["model_B_weak_nQ_0p02"]["convergence_diff"] < 1e-9
    assert bdg_res["model_C_Vd_modulation"]["convergence_diff"] < 1e-9
    assert min(bdg_res["model_B_weak_nQ_0p02"]["n_sites"]) > 0.75
    assert max(bdg_res["model_B_weak_nQ_0p02"]["n_sites"]) < 0.90
    assert bdg_res["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["converged"]
    assert bdg_res["gl_cubic_defect_proof"]["control_gamma3_0p0"]["converged"]
    assert bdg_res["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["energy_drop"] > 0.0
    assert not bdg_res["gl_cubic_defect_proof"]["bdg_supercell_contains_dislocations"]

    print("verify_all.py: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
