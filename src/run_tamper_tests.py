"""Comprehensive mutation / tamper test suite (41 tests) for OpenRSI PC-1706.

Every test copies only the needed files into a temporary directory (or runs a
real subprocess with altered flags/data), mutates one concrete claim, hash,
parameter, or invariant, and asserts the audit/verifier detects and rejects it.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

if not __debug__ or sys.flags.optimize > 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is strictly refused.\n")
    sys.exit(2)

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import audit_submission  # noqa: E402
import bdg_and_gl  # noqa: E402
import sjtm_theory  # noqa: E402


def _clone_repo(tmp: pathlib.Path) -> pathlib.Path:
    dst = tmp / "repo"
    shutil.copytree(
        ROOT,
        dst,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "*.pyo"),
    )
    return dst


def _mutate_json(path: pathlib.Path, fn) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    fn(d)
    path.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    results = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        results.append({"name": name, "passed": bool(passed), "detail": detail})

    # T01: Baseline audit passes
    base = audit_submission.run_audit(ROOT)
    check("T01_baseline_audit_passes", base["checked_by_calculation"], f"{base['passed_count']}/{base['total_checks']}")

    # T02-T05: Refusal of -O, -OO, PYTHONOPTIMIZE=1 on verify_all.py and audit_submission.py
    for idx, (script, args, env_extra) in enumerate(
        [
            ("src/verify_all.py", ["-O"], {}),
            ("src/verify_all.py", ["-OO"], {}),
            ("src/verify_all.py", [], {"PYTHONOPTIMIZE": "1"}),
            ("src/audit_submission.py", ["-O"], {}),
            ("src/audit_submission.py", [], {"PYTHONOPTIMIZE": "1"}),
        ],
        start=2,
    ):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("PYTHONOPTIMIZE", None)
        env.update(env_extra)
        proc = subprocess.run([sys.executable, "-B", *args, str(ROOT / script)], env=env, capture_output=True, text=True)
        check(f"T{idx:02d}_refuse_opt_{script}_{args}_{env_extra}", proc.returncode == 2, f"rc={proc.returncode}")

    with tempfile.TemporaryDirectory() as td:
        tp = pathlib.Path(td)

        mutations = [
            ("T07_sympy_residual_nonzero", "results/summary.json", lambda d: d["symbolic_proofs"].__setitem__("max_exact_residual_nonzero_count", 1)),
            ("T08_cusp_ratio_tampered", "results/summary.json", lambda d: d["symbolic_proofs"].__setitem__("cusp_ratio_4Q_over_2Q", "1/4")),
            ("T09_literature_sha_tampered", "results/summary.json", lambda d: d.__setitem__("literature_sha256", "0" * 64)),
            ("T10_chen_eta_tampered", "results/summary.json", lambda d: d["sjtm_arb_80dps"]["inversions"]["chen_2022_nematic_full"].__setitem__("eta_IQ_over_I0", "0.10000000000000000000")),
            ("T11_chen_RQ_tampered", "results/summary.json", lambda d: d["sjtm_arb_80dps"]["inversions"]["chen_2022_nematic_full"].__setitem__("RQ_locked_alpha_0_or_pi", "0.01000000000000000000")),
            ("T12_chen_ratio_tampered", "results/summary.json", lambda d: d["sjtm_arb_80dps"]["inversions"]["chen_2022_nematic_full"].__setitem__("ratio_RQ_over_R2Q_locked", "0.5")),
            ("T13_du_planar_R2Q_tampered", "results/summary.json", lambda d: d["sjtm_arb_80dps"]["forward_predictions"]["du_2020_6_over_37"].__setitem__("planar_R2Q", "0.0389")),
            ("T14_du_suppression_tampered", "results/summary.json", lambda d: d["sjtm_arb_80dps"]["forward_predictions"]["du_2020_6_over_37"].__setitem__("planar_suppression_vs_chen_0p0389", "2.0")),
            ("T15_cpp_analytic_diff_tampered", "results/summary.json", lambda d: d["cpp17_crosscheck"].__setitem__("max_analytic_diff", 1e-3)),
            ("T16_cpp_cusp_err_tampered", "results/summary.json", lambda d: d["cpp17_crosscheck"].__setitem__("cusp_4Q_over_2Q_err", 1e-2)),
            ("T17_cpp_cpr_err_tampered", "results/summary.json", lambda d: d["cpp17_crosscheck"]["raw"].__setitem__("max_cpr_err", 1e-3)),
            ("T18_cpp_thermal_err_tampered", "results/summary.json", lambda d: d["cpp17_crosscheck"]["raw"].__setitem__("max_thermal_avg_err", 1e-3)),
            ("T19_cpp_tip_quad_err_tampered", "results/summary.json", lambda d: d["cpp17_crosscheck"]["raw"].__setitem__("tip_quadrature_err", 1e-2)),
            ("T20_bdg_unif_n_err_tampered", "results/summary.json", lambda d: d["bdg_gl_packing"]["uniform_bcs_supercell_check"].__setitem__("n_err", 1e-4)),
            ("T21_bdg_unif_px_err_tampered", "results/summary.json", lambda d: d["bdg_gl_packing"]["uniform_bcs_supercell_check"].__setitem__("pair_x_err", 1e-4)),
            ("T22_bdg_A_not_converged", "results/summary.json", lambda d: d["bdg_gl_packing"]["model_A_pdw_driven"].__setitem__("convergence_diff", 1e-3)),
            ("T23_bdg_B_weak_not_converged", "results/summary.json", lambda d: d["bdg_gl_packing"]["model_B_weak_nQ_0p02"].__setitem__("convergence_diff", 1e-3)),
            ("T24_bdg_B_weak_unphysical_density", "results/summary.json", lambda d: d["bdg_gl_packing"]["model_B_weak_nQ_0p02"].__setitem__("n_sites", [0.45, 0.57, 0.85, 1.09, 1.18, 1.09, 0.85, 0.57])),
            ("T25_bdg_B_weak_large_V1", "results/summary.json", lambda d: d["bdg_gl_packing"]["model_B_weak_nQ_0p02"].__setitem__("amp_param", 0.769)),
            ("T26_gl_sympy_residual_false", "results/summary.json", lambda d: d["bdg_gl_packing"]["gl_cubic_defect_proof"].__setitem__("gl_cubic_sympy_residual_is_zero", False)),
            ("T27_gl_winding_tampered", "results/summary.json", lambda d: d["bdg_gl_packing"]["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"].__setitem__("dphi_2Q_winding_over_pi", 1.0)),
            ("T28_plaquette_min_holes_tampered", "results/summary.json", lambda d: d["bdg_gl_packing"]["plaquette_packing_bound"].__setitem__("min_integer_holes_per_plaquette_at_p_opt", 2)),
            ("T29_iz_regime_violation", "results/summary.json", lambda d: d["sjtm_arb_80dps"]["iz_regime_check"][0].__setitem__("EJ_over_kB_T_star", "0.5")),
            ("T30_scope_overclaim_tampered", "results/summary.json", lambda d: d.__setitem__("scope_status", "fully_solved")),
            ("T31_manifest_hash_tampered", "results/manifest.json", lambda d: d["files"]["README.md"].__setitem__("sha256", "a" * 64)),
            ("T32_literature_input_tampered", "data/literature_inputs.json", lambda d: d["parameters"]["chen_2022_slope_AxAy_over_A0"].__setitem__("value", 0.99)),
            ("T33_convergence_unstable", "results/convergence.json", lambda d: d["mesh_convergence"][-1].__setitem__("A_over_B_site", 999.0)),
        ]

        for name, rel, mut in mutations:
            clone = _clone_repo(tp / name)
            _mutate_json(clone / rel, mut)
            rep = audit_submission.run_audit(clone)
            check(name, not rep["checked_by_calculation"], f"caught={not rep['checked_by_calculation']}")

        # T34: Missing manifest file detected
        c34 = _clone_repo(tp / "T34")
        _mutate_json(c34 / "results" / "manifest.json", lambda d: d["files"].__setitem__("nonexistent.txt", {"sha256": "0" * 64, "bytes": 1}))
        r34 = audit_submission.run_audit(c34)
        check("T34_manifest_missing_file", not r34["checked_by_calculation"] and len(r34["manifest_missing"]) == 1)

        # T35: Stray .pyc detected
        c35 = _clone_repo(tp / "T35")
        (c35 / "src" / "fake.pyc").write_bytes(b"pyc")
        r35 = audit_submission.run_audit(c35)
        check("T35_pyc_detected", not r35["checked_by_calculation"] and r35["PYC_COUNT"] == 1)

        # T36: Forbidden PDF file detected
        c36 = _clone_repo(tp / "T36")
        (c36 / "data" / "leaked.pdf").write_bytes(b"%PDF-1.4")
        r36 = audit_submission.run_audit(c36)
        check("T36_pdf_leak_detected", not r36["checked_by_calculation"] and len(r36["binary_doc_hits"]) == 1)

        # T37: Clipped LDOS coherence peak detected
        c37 = _clone_repo(tp / "T37")
        _mutate_json(c37 / "results" / "summary.json", lambda d: d["bdg_gl_packing"]["model_A_pdw_driven"].__setitem__("Delta_p_mean", 0.79))
        r37 = audit_submission.run_audit(c37)
        check("T37_bdg_ldos_clipped_detected", not r37["checked_by_calculation"])

        # T38: Claiming M=8 BdG supercell contains dislocations detected
        c38 = _clone_repo(tp / "T38")
        _mutate_json(c38 / "results" / "summary.json", lambda d: d["bdg_gl_packing"]["calibration"].__setitem__("bdg_supercell_contains_dislocations", True))
        r38 = audit_submission.run_audit(c38)
        check("T38_bdg_dislocation_claim_detected", not r38["checked_by_calculation"])

        # T39: GL control gamma3=0 non-uniform tampered
        c39 = _clone_repo(tp / "T39")
        _mutate_json(c39 / "results" / "summary.json", lambda d: d["bdg_gl_packing"]["gl_cubic_defect_proof"]["control_gamma3_0p0"].__setitem__("min_over_median_amp_on_loop", 0.5))
        r39 = audit_submission.run_audit(c39)
        check("T39_gl_control_tampered", not r39["checked_by_calculation"])

        # T40: GL relaxed string vanished tampered
        c40 = _clone_repo(tp / "T40")
        _mutate_json(c40 / "results" / "summary.json", lambda d: d["bdg_gl_packing"]["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"].__setitem__("min_over_median_amp_on_loop", 0.99))
        r40 = audit_submission.run_audit(c40)
        check("T40_gl_string_missing_detected", not r40["checked_by_calculation"])

        # T41: Model C Vd modulation not converged detected
        c41 = _clone_repo(tp / "T41")
        _mutate_json(c41 / "results" / "summary.json", lambda d: d["bdg_gl_packing"]["model_C_Vd_modulation"].__setitem__("convergence_diff", 1e-3))
        r41 = audit_submission.run_audit(c41)
        check("T41_model_C_not_converged_detected", not r41["checked_by_calculation"])

    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    print(json.dumps({"passed": passed, "total": total, "all_passed": passed == total, "tests": results}, indent=2))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
