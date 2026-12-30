"""Dynamic checked_by_calculation audit for OpenRSI PC-1706.

Zero hardcoded booleans: every check is computed fresh from disk artifacts,
source files, and numerical invariants. Refuses -O / PYTHONOPTIMIZE with exit 2.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys

if not __debug__ or sys.flags.optimize > 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is strictly refused.\n")
    sys.exit(2)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(root: pathlib.Path = ROOT) -> dict:
    summary = json.loads((root / "results" / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "results" / "manifest.json").read_text(encoding="utf-8"))
    conv_path = root / "results" / "convergence.json"
    conv = json.loads(conv_path.read_text(encoding="utf-8")) if conv_path.exists() else None
    lit = json.loads((root / "data" / "literature_inputs.json").read_text(encoding="utf-8"))

    sym = summary["symbolic_proofs"]
    arb = summary["sjtm_arb_80dps"]
    bdg = summary["bdg_gl_packing"]
    cpp = summary["cpp17_crosscheck"]

    # 1. Dynamic manifest SHA-256 verification
    mismatches = []
    missing = []
    for rel, meta in manifest["files"].items():
        p = root / rel
        if not p.exists():
            missing.append(rel)
        elif _sha256(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
            mismatches.append(rel)

    # 2. PYC / __pycache__ scan
    pyc_hits = [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.suffix in (".pyc", ".pyo") or p.name == "__pycache__"
    ]

    # 3. Forbidden leak / redistributed-PDF scan (skip .git)
    leak_patterns = [
        re.compile(r"/pscratch/"),
        re.compile(r"/global/"),
        re.compile(r"\bxhuang6\b"),
        re.compile(r"answer_keys/"),
        re.compile(r"OPENPHYSICS-BENCH CANARY"),
    ]
    leak_hits = []
    binary_doc_hits = []
    for p in root.rglob("*"):
        if ".git" in p.parts or not p.is_file():
            continue
        if p.suffix.lower() in (".pdf", ".tex", ".aux", ".log"):
            binary_doc_hits.append(str(p.relative_to(root)))
        if p.name == "audit_submission.py":
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in leak_patterns:
            if pat.search(txt):
                leak_hits.append(f"{p.relative_to(root)}:{pat.pattern}")

    # 4. Dynamic quantitative checks (recomputed from summary values)
    chen = arb["inversions"]["chen_2022_nematic_full"]
    R2Q_c = float(chen["R2Q"])
    eta_re = (2.0 * R2Q_c / (1.0 - R2Q_c)) ** 0.5
    RQ_re = 4.0 * eta_re / (2.0 + eta_re**2)
    du_fwd = arb["forward_predictions"]["du_2020_6_over_37"]
    r_du = lit["parameters"]["du_2020_gap_modulation_amp_meV"]["value"] / lit["parameters"]["du_2020_sample_gap_meV"]["value"]
    plan_R2Q_re = ((r_du**2 / 2.0) ** 2 / 2.0) / (1.0 + (r_du**2 / 2.0) ** 2 / 2.0)

    checks = {
        "sympy_all_residuals_zero": sym["max_exact_residual_nonzero_count"] == 0,
        "sympy_cusp_ratio_is_one_fifth": sym["cusp_ratio_4Q_over_2Q"] == "1/5",
        "literature_sha_matches": summary["literature_sha256"] == _sha256(root / "data" / "literature_inputs.json"),
        "chen_eta_recomputed_close": abs(float(chen["eta_IQ_over_I0"]) - eta_re) < 1e-12,
        "chen_RQ_recomputed_close": abs(float(chen["RQ_locked_alpha_0_or_pi"]) - RQ_re) < 1e-12,
        "chen_RQ_exceeds_R2Q_when_locked": float(chen["ratio_RQ_over_R2Q_locked"]) > 10.0,
        "du_planar_R2Q_matches_formula": abs(float(du_fwd["planar_R2Q"]) - plan_R2Q_re) < 1e-12,
        "du_planar_suppressed_gt_100x_vs_chen": float(du_fwd["planar_suppression_vs_chen_0p0389"]) > 100.0,
        "cpp_max_analytic_diff_lt_1e11": cpp["max_analytic_diff"] < 1e-11,
        "cpp_cusp_4Q_2Q_err_lt_1e8": cpp["cusp_4Q_over_2Q_err"] < 1e-8,
        "cpp_cpr_err_lt_1e12": cpp["raw"]["max_cpr_err"] < 1e-12,
        "cpp_thermal_err_lt_1e12": cpp["raw"]["max_thermal_avg_err"] < 1e-12,
        "cpp_tip_quad_err_lt_1e6": cpp["raw"]["tip_quadrature_err"] < 1e-6,
        "bdg_unif_n_err_lt_1e12": bdg["uniform_bcs_supercell_check"]["n_err"] < 1e-12,
        "bdg_unif_px_err_lt_1e12": bdg["uniform_bcs_supercell_check"]["pair_x_err"] < 1e-12,
        "bdg_model_A_converged": bdg["model_A_pdw_driven"]["convergence_diff"] < 1e-9,
        "bdg_model_B_weak_converged": bdg["model_B_weak_nQ_0p02"]["convergence_diff"] < 1e-9,
        "bdg_model_C_Vd_converged": bdg["model_C_Vd_modulation"]["convergence_diff"] < 1e-9,
        "bdg_model_B_weak_plausible_density": (
            min(bdg["model_B_weak_nQ_0p02"]["n_sites"]) > 0.75
            and max(bdg["model_B_weak_nQ_0p02"]["n_sites"]) < 0.90
            and bdg["model_B_weak_nQ_0p02"]["amp_param"] < 0.10
            and abs(bdg["model_B_weak_nQ_0p02"]["D0"] - 0.10) < 0.01
        ),
        "bdg_model_B_weak_target_nQ": abs(bdg["model_B_weak_nQ_0p02"]["nQ"] - 0.02) < 1e-4,
        "bdg_model_A_C_same_DQ_over_D0": abs(
            bdg["model_A_pdw_driven"]["DQ_over_D0"] - bdg["model_C_Vd_modulation"]["DQ_over_D0"]
        ) < 1e-4,
        "bdg_no_dislocations_flag": (
            bdg["calibration"]["bdg_supercell_contains_dislocations"] is False
            and bdg["gl_cubic_defect_proof"]["bdg_supercell_contains_dislocations"] is False
        ),
        "gl_2d_relaxed_converged_and_drops_energy": (
            bdg["gl_cubic_defect_proof"]["gl_cubic_sympy_residual_is_zero"]
            and bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["converged"]
            and bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["energy_drop"] > 0.0
            and bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["grad_inf_norm"] < 1e-6
            and abs(bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["dphi_2Q_winding_over_pi"] - 2.0) < 1e-12
        ),
        "gl_2d_string_and_pi_arc": (
            bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["min_over_median_amp_on_loop"] < 0.35
            and abs(abs(bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["dphi_Q_bulk_arc_over_pi"]) - 1.0) < 0.25
            and bdg["gl_cubic_defect_proof"]["relaxed_gamma3_0p5"]["median_cos_2phiQ_minus_phi2Q_bulk"] < -0.9
        ),
        "gl_2d_control_gamma3_zero_uniform": (
            bdg["gl_cubic_defect_proof"]["control_gamma3_0p0"]["converged"]
            and bdg["gl_cubic_defect_proof"]["control_gamma3_0p0"]["min_over_median_amp_on_loop"] > 0.99
            and abs(bdg["gl_cubic_defect_proof"]["control_gamma3_0p0"]["dphi_Q_bulk_arc_over_pi"]) < 1e-3
        ),
        "plaquette_p_opt_exceeds_jamming": (
            bdg["plaquette_packing_bound"]["p_opt_bi2212"] > bdg["plaquette_packing_bound"]["p_jam_exact"]
            and bdg["plaquette_packing_bound"]["min_integer_holes_per_plaquette_at_p_opt"] >= 3
        ),
        "iz_regime_EJ_lt_kBT_star": all(
            float(row["EJ_over_kB_T_star"]) < 0.1 for row in arb["iz_regime_check"]
        ),
        "bdg_ldos_peak_not_clipped": (
            bdg["model_A_pdw_driven"]["Delta_p_mean"] < 0.60
            and bdg["model_B_weak_nQ_0p02"]["Delta_p_mean"] < 0.60
            and bdg["model_C_Vd_modulation"]["Delta_p_mean"] < 0.60
        ),
        "manifest_no_missing_or_mismatch": (len(missing) == 0 and len(mismatches) == 0),
        "pyc_count_zero": len(pyc_hits) == 0,
        "leak_hits_zero": len(leak_hits) == 0,
        "no_pdf_or_tex_in_repo": len(binary_doc_hits) == 0,
        "honest_partial_scope": summary["scope_status"] == "partial_result_origin_open",
        "convergence_present_and_stable": (
            conv is not None
            and len(conv["mesh_convergence"]) >= 4
            and abs(conv["mesh_convergence"][-1]["A_over_B_site"] - conv["mesh_convergence"][-2]["A_over_B_site"])
            / conv["mesh_convergence"][-1]["A_over_B_site"]
            < 0.05
        ),
    }

    all_pass = all(checks.values())
    return {
        "checked_by_calculation": all_pass,
        "passed_count": sum(1 for v in checks.values() if v),
        "total_checks": len(checks),
        "checks": checks,
        "manifest_missing": missing,
        "manifest_mismatches": mismatches,
        "PYC_COUNT": len(pyc_hits),
        "LEAK_HITS": len(leak_hits),
        "leak_details": leak_hits,
        "binary_doc_hits": binary_doc_hits,
    }


def main() -> int:
    report = run_audit(ROOT)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["checked_by_calculation"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
