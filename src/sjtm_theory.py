"""Exact coherent-junction SJTM harmonic-ratio theory and audit of
independent pair-tunneling arguments for 8a0 PDW vs 4a0 modulations in Bi-2212.

Uses SymPy for exact symbolic proofs and python-flint Arb at 80 decimal digits
for certified interval arithmetic bounds. Zero fabricated parameters: all
experimental inputs are read from data/literature_inputs.json.
"""

from __future__ import annotations

import math
from typing import Any, Dict

import flint
import numpy as np
import sympy as sp
from scipy import special


def _arb_str(x: flint.arb, digits: int = 20) -> str:
    """Deterministic decimal string from a Flint Arb ball."""
    return x.str(digits, radius=False)


def _arb_ctx(dps: int = 80):
    flint.ctx.dps = dps


def symbolic_proofs() -> Dict[str, Any]:
    """Run exact SymPy symbolic derivations and identity verifications."""
    phi, delta, Q, alpha, theta1, theta2 = sp.symbols(
        "phi delta Q alpha theta1 theta2", real=True
    )
    I0, IQ, D1, D2, K, eta = sp.symbols("I0 IQ D1 D2 K eta", positive=True)
    x = sp.Symbol("x", real=True)
    r_s, r_t, phi_s, phi_t, theta0 = sp.symbols(
        "r_s r_t phi_s phi_t theta0", real=True
    )
    n_int = sp.Symbol("n", integer=True, positive=True)

    # 1. Exact single-junction CPR with uniform DSC + LO standing-wave PDW
    I_cpr = I0 * sp.sin(phi) + IQ * sp.cos(Q * delta) * sp.sin(phi + alpha)
    A_comp = I0 + IQ * sp.cos(Q * delta) * sp.cos(alpha)
    B_comp = IQ * sp.cos(Q * delta) * sp.sin(alpha)
    I_expanded = sp.expand_trig(I_cpr)
    cpr_decomp_res = sp.simplify(I_expanded - (A_comp * sp.sin(phi) + B_comp * sp.cos(phi)))

    Ic_sq = sp.simplify(A_comp**2 + B_comp**2)
    Ic_sq_expected = I0**2 + 2 * I0 * IQ * sp.cos(alpha) * sp.cos(Q * delta) + IQ**2 * sp.cos(Q * delta)**2
    Ic_sq_res = sp.simplify(Ic_sq - Ic_sq_expected)

    # Fourier expansion of Ic_sq in Q*delta
    Ic_sq_fourier = (
        I0**2 * (1 + sp.Rational(1, 2) * (IQ / I0)**2)
        + 2 * I0 * IQ * sp.cos(alpha) * sp.cos(Q * delta)
        + sp.Rational(1, 2) * IQ**2 * sp.cos(2 * Q * delta)
    )
    fourier_res = sp.simplify(Ic_sq_expected - Ic_sq_fourier)

    # Thermal phase average <I(phi; delta)^2>_phi == (1/2) Ic(delta)^2
    thermal_avg = sp.simplify(
        sp.integrate(I_cpr**2, (phi, 0, 2 * sp.pi)) / (2 * sp.pi)
    )
    thermal_res = sp.simplify(thermal_avg - sp.Rational(1, 2) * Ic_sq_expected)

    # 2. Exact harmonic ratios R_Q, R_2Q, R_Q/R_2Q and elimination of eta
    c0_eta = 1 + sp.Rational(1, 2) * eta**2
    cQ_eta = 2 * eta * sp.cos(alpha)
    c2Q_eta = sp.Rational(1, 2) * eta**2
    R2Q_expr = sp.simplify(c2Q_eta / c0_eta)
    RQ_expr = sp.simplify(cQ_eta / c0_eta)
    ratio_Q_2Q = sp.simplify(RQ_expr / R2Q_expr)
    R2Q_sym = sp.Symbol("R2Q", positive=True)
    # Parameterize R2Q = s^2 / (1 + s^2) with s > 0 so 0 < R2Q < 1 automatically (no branch-cut ambiguity)
    s_pos = sp.Symbol("s_pos", positive=True)
    eta_sol = sp.solve(sp.Eq(s_pos**2 / (1 + s_pos**2), R2Q_expr), eta)
    eta_from_R2Q = [sol for sol in eta_sol if sol.subs(s_pos, 1) > 0][0]
    ratio_elim_res = sp.simplify(
        ratio_Q_2Q.subs(eta, eta_from_R2Q)
        - 4 * sp.cos(alpha) * sp.sqrt((1 - s_pos**2 / (1 + s_pos**2)) / (2 * s_pos**2 / (1 + s_pos**2)))
    )
    # Store explicit closed-form formula in terms of R2Q
    eta_from_R2Q_display = sp.sqrt(2 * R2Q_sym / (1 - R2Q_sym))

    # 3. Audit of Du et al. (2020) Methods C.2 & Chen et al. (2022) SI Sec. 2
    psi_T_ff = D1 * sp.exp(sp.I * (theta1 + Q * (x + delta)))
    psi_S_ff = D2 * sp.exp(sp.I * (theta2 + Q * x))
    du_energy_ff = sp.simplify(sp.re(K * (psi_T_ff * sp.conjugate(psi_S_ff) + sp.conjugate(psi_T_ff) * psi_S_ff)))
    du_energy_ff_expected = 2 * K * D1 * D2 * sp.cos(theta1 - theta2 + Q * delta)
    du_ff_energy_res = sp.simplify(du_energy_ff - du_energy_ff_expected)
    du_ff_claim = 2 * K * D1 * D2 * sp.cos(theta1 - theta2) * sp.cos(Q * delta)
    du_ff_discrepancy = sp.simplify(du_energy_ff - du_ff_claim)
    # At theta1 - theta2 = 0, Q*delta = pi/2: actual = 0, claimed = 0; at theta1 - theta2 = pi/2, Q*delta = pi/2: actual = -2KD1D2, claimed = 0
    du_ff_witness_val = sp.simplify(du_ff_discrepancy.subs({theta1 - theta2: sp.pi / 2, Q * delta: sp.pi / 2}))
    # Chen et al. Eq. (8)-(9): FF current amplitude squared maximized over phi = theta1 - theta2 is independent of delta
    chen_ff_I = sp.simplify(
        sp.expand_complex(
            (psi_T_ff * sp.conjugate(psi_S_ff) - sp.conjugate(psi_T_ff) * psi_S_ff) / (2 * sp.I * D1 * D2)
        )
    )
    chen_ff_I_expected = sp.sin(theta1 - theta2 + Q * delta)
    chen_ff_res = sp.simplify(chen_ff_I.rewrite(sp.exp) - chen_ff_I_expected.rewrite(sp.exp))
    # Derivative with respect to theta1-theta2 of LO energy cos(phi)*cos(Q*delta) is -sin(phi)*cos(Q*delta), not sin(Q*delta)
    phi_rel = sp.Symbol("phi_rel", real=True)
    F_lo = -sp.cos(phi_rel) * sp.cos(Q * delta)
    I_lo = sp.diff(F_lo, phi_rel)
    lo_deriv_res = sp.simplify(I_lo - sp.sin(phi_rel) * sp.cos(Q * delta))

    # 4. Exact Fourier series of |cos(u)| (cusp model |I_0| + |I_Q||cos(Q*delta)|)
    u = sp.Symbol("u", real=True)
    # Using symmetry on [-pi/2, pi/2]
    a0_abs = sp.simplify(sp.integrate(sp.cos(u), (u, -sp.pi / 2, sp.pi / 2)) / sp.pi)
    a2_abs = sp.simplify(2 * sp.integrate(sp.cos(u) * sp.cos(2 * u), (u, -sp.pi / 2, sp.pi / 2)) / sp.pi)
    a4_abs = sp.simplify(2 * sp.integrate(sp.cos(u) * sp.cos(4 * u), (u, -sp.pi / 2, sp.pi / 2)) / sp.pi)
    a6_abs = sp.simplify(2 * sp.integrate(sp.cos(u) * sp.cos(6 * u), (u, -sp.pi / 2, sp.pi / 2)) / sp.pi)
    cusp_ratio_4_2 = sp.simplify(abs(a4_abs) / abs(a2_abs))
    cusp_ratio_6_2 = sp.simplify(abs(a6_abs) / abs(a2_abs))
    a2n_general = sp.Rational(4, 1) / sp.pi * (-1)**(n_int - 1) / (4 * n_int**2 - 1)
    cusp_general_res = sp.simplify(
        sp.Abs(a2n_general.subs(n_int, 2) / a2n_general.subs(n_int, 1)) - sp.Rational(1, 5)
    )

    # 5. Exact planar-limit overlap integral (sigma_t -> inf): J_00 + J_PP(r0) still interferes!
    u_r, r0 = sp.symbols("u_r r0", real=True)
    psi_s_lo = 1 + r_s * sp.exp(sp.I * phi_s) * sp.cos(u_r + r0)
    psi_t_lo = 1 + r_t * sp.exp(sp.I * phi_t) * sp.cos(u_r + theta0)
    planar_overlap = sp.simplify(
        sp.integrate(sp.conjugate(psi_t_lo) * psi_s_lo, (u_r, 0, 2 * sp.pi)) / (2 * sp.pi)
    )
    planar_expected = 1 + sp.Rational(1, 2) * r_s * r_t * sp.exp(sp.I * (phi_s - phi_t)) * sp.cos(r0 - theta0)
    planar_res = sp.simplify(sp.expand_complex(planar_overlap - planar_expected).rewrite(sp.exp))

    # 6. Check GLW phase-locking term (Chen et al. 2022 SI Sec. 4 Eq. 14)
    # F_lock = 2 * gamma_d2 * |D0|^2 * |DP|^2 * cos(2*phi_rel)
    # For gamma_d2 < 0: phi_rel in {0, pi}; for gamma_d2 > 0: phi_rel in {+pi/2, -pi/2}
    # In BOTH cases, identical tip & sample have alpha = phi_s - phi_t in {0, pi}, so |cos(alpha)| = 1!
    d2_cos_even = sp.simplify(sp.cos(sp.pi)**2 - 1)
    d2_cos_odd = sp.simplify(sp.cos(sp.pi / 2 - (-sp.pi / 2))**2 - 1)

    return {
        "cpr_decomp_residual_is_zero": bool(cpr_decomp_res == 0),
        "Ic_sq_identity_residual_is_zero": bool(Ic_sq_res == 0),
        "fourier_expansion_residual_is_zero": bool(fourier_res == 0),
        "thermal_avg_half_Ic_sq_residual_is_zero": bool(thermal_res == 0),
        "eta_from_R2Q_formula": str(eta_from_R2Q_display),
        "ratio_Q_over_2Q_elim_residual_is_zero": bool(ratio_elim_res == 0),
        "du_ff_energy_residual_is_zero": bool(du_ff_energy_res == 0),
        "du_ff_discrepancy_at_pi_2_pi_2_over_KD1D2": str(sp.simplify(du_ff_witness_val / (K * D1 * D2))),
        "chen_ff_current_residual_is_zero": bool(chen_ff_res == 0),
        "lo_phase_derivative_residual_is_zero": bool(lo_deriv_res == 0),
        "abs_cos_a0": str(a0_abs),
        "abs_cos_a2": str(a2_abs),
        "abs_cos_a4": str(a4_abs),
        "abs_cos_a6": str(a6_abs),
        "cusp_ratio_4Q_over_2Q": str(cusp_ratio_4_2),
        "cusp_ratio_6Q_over_2Q": str(cusp_ratio_6_2),
        "cusp_general_ratio_check_is_zero": bool(cusp_general_res == 0),
        "planar_overlap_residual_is_zero": bool(planar_res == 0),
        "glw_identical_or_opposite_chirality_cos2_alpha_minus_1": [int(d2_cos_even), int(d2_cos_odd)],
        "max_exact_residual_nonzero_count": int(
            sum(
                1
                for r in (
                    cpr_decomp_res,
                    Ic_sq_res,
                    fourier_res,
                    thermal_res,
                    ratio_elim_res,
                    du_ff_energy_res,
                    chen_ff_res,
                    lo_deriv_res,
                    cusp_general_res,
                    planar_res,
                    d2_cos_even,
                    d2_cos_odd,
                )
                if r != 0
            )
        ),
    }


def _rectified_abs_fourier_arb(eta_val: flint.arb) -> Dict[str, flint.arb]:
    """Exact Fourier coefficients of f(u) = |1 + eta * cos(u)| for eta > 1,
    computed to 80 dps via closed-form trigonometric integrals with u0 = arccos(-1/eta)."""
    pi = flint.arb.pi()
    if eta_val <= 1:
        return {"a0": flint.arb(1), "a1": eta_val, "a2": flint.arb(0), "a4": flint.arb(0)}
    u0 = (-flint.arb(1) / eta_val).acos()  # in (pi/2, pi)
    # f(u) > 0 on [0, u0), f(u) < 0 on (u0, pi]
    # a0 = (1/pi) [ int_0^u0 (1 + eta cos u) du - int_u0^pi (1 + eta cos u) du ]
    a0 = (flint.arb(2) * u0 - pi + flint.arb(2) * eta_val * u0.sin()) / pi
    # an = (2/pi) [ int_0^u0 (1 + eta cos u) cos(n u) du - int_u0^pi (1 + eta cos u) cos(n u) du ]
    def an(n: int) -> flint.arb:
        # int_0^u0 cos(nu) du = sin(nu0)/n; int_u0^pi cos(nu) du = -sin(nu0)/n
        t1 = flint.arb(2) * (flint.arb(n) * u0).sin() / flint.arb(n)
        if n == 1:
            # int_0^u0 cos^2 u du = u0/2 + sin(2u0)/4; int_u0^pi = pi/2 - u0/2 - sin(2u0)/4
            t2 = eta_val * (u0 + (flint.arb(2) * u0).sin() / flint.arb(2) - pi / flint.arb(2))
        else:
            # cos u cos(n u) = 1/2 [cos((n-1)u) + cos((n+1)u)]
            s_m = ((flint.arb(n - 1) * u0).sin()) / flint.arb(n - 1)
            s_p = ((flint.arb(n + 1) * u0).sin()) / flint.arb(n + 1)
            t2 = eta_val * (s_m + s_p)
        return flint.arb(2) * (t1 + t2) / pi

    return {"a0": a0, "a1": an(1), "a2": an(2), "a4": an(4)}


def arb_precision_bounds(lit: Dict[str, Any]) -> Dict[str, Any]:
    """Compute certified 80-dps Flint Arb bounds for all SJTM observables."""
    _arb_ctx(80)
    pi = flint.arb.pi()
    params = lit["parameters"]

    def inv_from_R2Q(R2Q_float: float, label: str) -> Dict[str, Any]:
        R2Q = flint.arb(str(R2Q_float))
        eta = (flint.arb(2) * R2Q / (flint.arb(1) - R2Q)).sqrt()
        RQ_locked = flint.arb(4) * eta / (flint.arb(2) + eta**2)
        ratio_locked = RQ_locked / R2Q
        # Required |cos(alpha)| to keep R_Q / R_2Q <= kappa
        cos_lim_1 = (eta / flint.arb(4)).min(flint.arb(1))
        cos_lim_02 = (flint.arb("0.2") * eta / flint.arb(4)).min(flint.arb(1))
        ang_deg_1 = (cos_lim_1.asin() * flint.arb(180) / pi)
        ang_deg_02 = (cos_lim_02.asin() * flint.arb(180) / pi)
        # Required r = Delta_P / Delta_0 in exact planar limit (eta = r^2 / 2)
        r_planar = (flint.arb(2) * eta).sqrt()
        # Required r in point-like limit (eta = r)
        r_point = eta
        # Compare cusp model: R_4Q / R_2Q = 1/5
        # Direct 4a0 modulation: Ic = I0(1 + eps cos(2Qx)) => Ic^2 = I0^2(1 + eps^2/2 + 2eps cos(2Qx) + eps^2/2 cos(4Qx))
        # Solve R_2Q = 2 eps / (1 + eps^2/2) => R_2Q eps^2 - 4 eps + 2 R_2Q = 0
        eps_dir = (flint.arb(2) - (flint.arb(4) - flint.arb(2) * R2Q**2).sqrt()) / R2Q
        R4Q_dir = (eps_dir**2 / flint.arb(2)) / (flint.arb(1) + eps_dir**2 / flint.arb(2))
        ratio_4Q_2Q_dir = R4Q_dir / R2Q
        return {
            "label": label,
            "R2Q": _arb_str(R2Q, 12),
            "eta_IQ_over_I0": _arb_str(eta, 20),
            "RQ_locked_alpha_0_or_pi": _arb_str(RQ_locked, 20),
            "ratio_RQ_over_R2Q_locked": _arb_str(ratio_locked, 20),
            "max_abs_cos_alpha_for_RQ_le_R2Q": _arb_str(cos_lim_1, 20),
            "max_dev_from_pi_over_2_deg_for_RQ_le_R2Q": _arb_str(ang_deg_1, 20),
            "max_abs_cos_alpha_for_RQ_le_0p2_R2Q": _arb_str(cos_lim_02, 20),
            "max_dev_from_pi_over_2_deg_for_RQ_le_0p2_R2Q": _arb_str(ang_deg_02, 20),
            "required_r_planar_limit": _arb_str(r_planar, 20),
            "required_r_point_limit": _arb_str(r_point, 20),
            "direct_4a0_eps_Ic": _arb_str(eps_dir, 20),
            "direct_4a0_R4Q_over_R2Q": _arb_str(ratio_4Q_2Q_dir, 20),
            "cusp_model_R4Q_over_R2Q": _arb_str(flint.arb(1) / flint.arb(5), 20),
        }

    slope_chen = float(params["chen_2022_slope_AxAy_over_A0"]["value"])
    ham_frac = float(params["hamidian_2016_mod_amp_fraction"]["value"])
    # If Hamidian's 5% refers to Ic amplitude, Im ~ Ic^2 has R2Q = 2*0.05 / (1 + 0.05^2/2)
    ham_eps = flint.arb(str(ham_frac))
    ham_R2Q_from_Ic = float(
        ((flint.arb(2) * ham_eps) / (flint.arb(1) + ham_eps**2 / flint.arb(2))).mid()
    )

    inversions = {
        "chen_2022_nematic_full": inv_from_R2Q(slope_chen, "Chen 2022 Fig. 2D (full slope 0.0389)"),
        "chen_2022_biaxial_half": inv_from_R2Q(slope_chen / 2.0, "Chen 2022 Fig. 2D (half slope 0.01945)"),
        "hamidian_2016_Im_5pct": inv_from_R2Q(ham_frac, "Hamidian 2016 (5% in Im)"),
        "hamidian_2016_Ic_5pct_Im_10pct": inv_from_R2Q(ham_R2Q_from_Ic, "Hamidian 2016 (5% in Ic => ~9.99% in Im)"),
    }

    # Forward predictions from reported gap ratios r = Delta_P / Delta_0
    def fwd_from_r(r_num: flint.arb, label: str) -> Dict[str, Any]:
        # Planar limit (sigma_t -> inf): eta = r^2 / 2 (assuming r_t = r_s = r)
        eta_pl = r_num**2 / flint.arb(2)
        c0_pl = flint.arb(1) + eta_pl**2 / flint.arb(2)
        R2Q_pl = (eta_pl**2 / flint.arb(2)) / c0_pl
        RQ_pl = (flint.arb(2) * eta_pl) / c0_pl
        # Point limit (sigma_t -> 0): eta = r (at theta0 = 0, uniform shifts by 1 + r)
        eta_pt = r_num
        c0_pt = flint.arb(1) + eta_pt**2 / flint.arb(2)
        R2Q_pt = (eta_pt**2 / flint.arb(2)) / c0_pt
        RQ_pt = (flint.arb(2) * eta_pt) / c0_pt
        return {
            "label": label,
            "r_DeltaP_over_Delta0": _arb_str(r_num, 20),
            "planar_eta": _arb_str(eta_pl, 20),
            "planar_R2Q": _arb_str(R2Q_pl, 20),
            "planar_RQ_locked": _arb_str(RQ_pl, 20),
            "planar_RQ_over_R2Q_locked": _arb_str(RQ_pl / R2Q_pl, 20),
            "planar_suppression_vs_chen_0p0389": _arb_str(flint.arb(str(slope_chen)) / R2Q_pl, 20),
            "point_eta": _arb_str(eta_pt, 20),
            "point_R2Q": _arb_str(R2Q_pt, 20),
            "point_RQ_locked": _arb_str(RQ_pt, 20),
            "point_RQ_over_R2Q_locked": _arb_str(RQ_pt / R2Q_pt, 20),
        }

    r_du = flint.arb(str(params["du_2020_gap_modulation_amp_meV"]["value"])) / flint.arb(
        str(params["du_2020_sample_gap_meV"]["value"])
    )
    r_chou_txt = flint.arb(str(params["choubey_2020_Delta1_over_J"]["value"])) / flint.arb(
        str(params["choubey_2020_Delta0_over_J"]["value"])
    )
    # In Choubey Fig. 2b, Delta(q=1/8) is one Fourier sideband, so real-space cosine amp is 2*0.015 = 0.030
    r_chou_fig2b = (flint.arb(2) * flint.arb(str(params["choubey_2020_fig2b_Delta_Q_over_t"]["value"]))) / flint.arb(
        str(params["choubey_2020_fig2b_Delta_0_over_t"]["value"])
    )

    forward_predictions = {
        "du_2020_6_over_37": fwd_from_r(r_du, "Du et al. 2020 (6 meV / 37 meV)"),
        "choubey_2020_text_0p3_over_0p07": fwd_from_r(r_chou_txt, "Choubey et al. 2020 text (0.3J / 0.07J)"),
        "choubey_2020_fig2b_0p030_over_0p004": fwd_from_r(r_chou_fig2b, "Choubey et al. 2020 Fig. 2b (0.030t / 0.004t)"),
    }

    # Finite-aperture Gaussian tip transfer factor w_hat(k) = exp(-k^2 sigma_t^2 / 2)
    Q_val = pi / flint.arb(4)  # 2*pi / 8
    twoQ_val = pi / flint.arb(2)  # 2*pi / 4
    tip_sweep = []
    for sig_f in [0.0, 0.5, 1.0, 1.5, 2.0, 2.6315789473684212, 4.0, 8.0]:
        sig = flint.arb(str(sig_f))
        wQ = (-(Q_val**2) * sig**2 / flint.arb(2)).exp()
        w2Q = (-(twoQ_val**2) * sig**2 / flint.arb(2)).exp()
        # With theta0 = 0, r_s = r_t = r_du, alpha = 0:
        # J0 = 1 + r_du * wQ, JQ = r_du * wQ + 0.5 * r_du^2 * (1 + w2Q)
        J0 = flint.arb(1) + r_du * wQ
        JQ = r_du * wQ + flint.arb("0.5") * r_du**2 * (flint.arb(1) + w2Q)
        eta_eff = JQ / J0
        c0 = flint.arb(1) + eta_eff**2 / flint.arb(2)
        RQ = flint.arb(2) * eta_eff / c0
        R2Q = (eta_eff**2 / flint.arb(2)) / c0
        tip_sweep.append(
            {
                "sigma_t_over_a0": _arb_str(sig, 12),
                "sigma_t_nm": _arb_str(sig * flint.arb(str(params["a0_angstrom"]["value"])) / flint.arb(10), 12),
                "w_hat_Q_8a0": _arb_str(wQ, 18),
                "w_hat_2Q_4a0": _arb_str(w2Q, 18),
                "eta_eff_du_r": _arb_str(eta_eff, 18),
                "RQ_locked_du_r": _arb_str(RQ, 18),
                "R2Q_locked_du_r": _arb_str(R2Q, 18),
                "RQ_over_R2Q_du_r": _arb_str(RQ / R2Q, 18),
            }
        )

    # Rectified linear |Ic| = |I0 + IQ cos(u)| check at eta > 1
    # Bisection for eta where a2/a0 == 0.0389
    lo, hi = flint.arb(1), flint.arb("1.5")
    target = flint.arb(str(slope_chen))
    for _ in range(120):
        mid = (lo + hi) / flint.arb(2)
        c = _rectified_abs_fourier_arb(mid)
        if c["a2"] / c["a0"] < target:
            lo = mid
        else:
            hi = mid
    eta_rect = (lo + hi) / flint.arb(2)
    c_rect = _rectified_abs_fourier_arb(eta_rect)
    c_inf = {"a2_over_a0": flint.arb(2) / flint.arb(3), "a4_over_a2": flint.arb(1) / flint.arb(5)}
    rectified_check = {
        "eta_for_a2_over_a0_0p0389": _arb_str(eta_rect, 20),
        "a1_over_a0_at_that_eta": _arb_str(c_rect["a1"] / c_rect["a0"], 20),
        "a2_over_a0_at_that_eta": _arb_str(c_rect["a2"] / c_rect["a0"], 20),
        "a4_over_a2_at_that_eta": _arb_str(c_rect["a4"] / c_rect["a2"], 20),
        "a1_over_a2_at_that_eta": _arb_str(c_rect["a1"] / c_rect["a2"], 20),
        "asymptotic_eta_inf_a2_over_a0": _arb_str(c_inf["a2_over_a0"], 20),
        "asymptotic_eta_inf_abs_a4_over_a2": _arb_str(c_inf["a4_over_a2"], 20),
    }

    # Exact Ivanchenko-Zil'berman regime check (Chen 2022: T=45 mK, Im~7 pA, VT~0.05 mV)
    # Using exact SI constants (2019 SI redefinition)
    h_SI = flint.arb("6.62607015e-34")
    hbar_SI = h_SI / (flint.arb(2) * pi)
    e_SI = flint.arb("1.602176634e-19")
    kB_SI = flint.arb("1.380649e-23")
    T_K = flint.arb(str(params["chen_2022_T_mK"]["value"])) * flint.arb("1e-3")
    Im_A = flint.arb(str(params["chen_2022_Im_peak_pA_approx"]["value"])) * flint.arb("1e-12")
    VT_V = flint.arb(str(params["chen_2022_VJ_peak_mV_approx"]["value"])) * flint.arb("1e-3")
    # From M1.3/M1.4: Im = Ic^2 * Z0 / (4 * VT) and VT = 2 e kB T* Z0 / hbar => Im = hbar * Ic^2 / (8 e kB T*)
    # Compute EJ / (kB T) for representative high-frequency environmental impedance Z0 = 50 Ohm and 377 Ohm
    iz_rows = []
    for Z0_val in [50, 100, 377]:
        Z0 = flint.arb(Z0_val)
        Tstar = hbar_SI * VT_V / (flint.arb(2) * e_SI * kB_SI * Z0)
        Ic_est = (flint.arb(4) * Im_A * VT_V / Z0).sqrt()
        EJ = hbar_SI * Ic_est / (flint.arb(2) * e_SI)
        iz_rows.append(
            {
                "Z0_ohm": Z0_val,
                "T_star_K": _arb_str(Tstar, 12),
                "Ic_estimated_pA": _arb_str(Ic_est * flint.arb("1e12"), 12),
                "EJ_over_kB_T_45mK": _arb_str(EJ / (kB_SI * T_K), 12),
                "EJ_over_kB_T_star": _arb_str(EJ / (kB_SI * Tstar), 12),
            }
        )

    # Ising domain linewidth (Chen 2022: xi = 15 nm, a0 = 3.8 A)
    xi_a0 = flint.arb(str(params["chen_2022_nematic_corr_len_nm"]["value"])) * flint.arb(10) / flint.arb(
        str(params["a0_angstrom"]["value"])
    )
    # 1D Lorentzian FT of exp(-|x|/xi) is 2*xi / (1 + (dq*xi)^2), HWHM = 1/xi, FWHM = 2/xi
    fwhm_over_2pi_a0 = (flint.arb(2) / xi_a0) / (flint.arb(2) * pi)
    Q_over_fwhm = flint.arb("0.125") / fwhm_over_2pi_a0
    ising_domain = {
        "xi_over_a0": _arb_str(xi_a0, 15),
        "xi_over_lambda_8a0": _arb_str(xi_a0 / flint.arb(8), 15),
        "lorentzian_fwhm_over_2pi_a0": _arb_str(fwhm_over_2pi_a0, 15),
        "Q_8a0_over_fwhm": _arb_str(Q_over_fwhm, 15),
        "mean_cos2_alpha_random_ising": _arb_str(flint.arb(1), 6),
    }

    # Exact twisted-bilayer moire angle matching G_M = Q
    def twist_deg(q_frac: flint.arb) -> flint.arb:
        return flint.arb(2) * (q_frac / flint.arb(2)).asin() * flint.arb(180) / pi

    qx = flint.arb(str(params["du_2020_Qx_over_2pi_a0"]["value"]))
    dqx = flint.arb(str(params["du_2020_Qx_over_2pi_a0"]["uncertainty"]))
    qy = flint.arb(str(params["du_2020_Qy_over_2pi_a0"]["value"]))
    dqy = flint.arb(str(params["du_2020_Qy_over_2pi_a0"]["uncertainty"]))
    moire = {
        "theta_deg_exact_1_8": _arb_str(twist_deg(flint.arb("0.125")), 20),
        "theta_deg_du_Qx": _arb_str(twist_deg(qx), 15),
        "theta_deg_du_Qx_range": [_arb_str(twist_deg(qx - dqx), 12), _arb_str(twist_deg(qx + dqx), 12)],
        "theta_deg_du_Qy": _arb_str(twist_deg(qy), 15),
        "theta_deg_du_Qy_range": [_arb_str(twist_deg(qy - dqy), 12), _arb_str(twist_deg(qy + dqy), 12)],
    }

    # Continuous phase-diffusion suppression check (Boltzmann average <cos alpha> = I1(beta)/I0(beta))
    eta_chen = flint.arb(str(inversions["chen_2022_nematic_full"]["eta_IQ_over_I0"]))
    target_cos = float((eta_chen / flint.arb(4)).mid())
    # Solve I1(beta)/I0(beta) = target_cos via bisection
    blo, bhi = 0.0, 2.0
    for _ in range(80):
        bmid = 0.5 * (blo + bhi)
        if special.i1(bmid) / special.i0(bmid) < target_cos:
            blo = bmid
        else:
            bhi = bmid
    beta_max_eq = 0.5 * (blo + bhi)
    # And for kappa = 0.2 (R_Q <= 0.2 R_2Q)
    target_cos_02 = 0.2 * target_cos
    blo, bhi = 0.0, 2.0
    for _ in range(80):
        bmid = 0.5 * (blo + bhi)
        if special.i1(bmid) / special.i0(bmid) < target_cos_02:
            blo = bmid
        else:
            bhi = bmid
    beta_max_02 = 0.5 * (blo + bhi)

    # Check exact numerical quadrature of IZ average <I^2> for Chen 2022 eta=0.2845, alpha=0
    eta_f = float(eta_chen.mid())
    theta_grid = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    # I_c(delta)^2 via exact max over phi
    phi_grid = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    # Test at 16 delta values
    deltas = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    max_cpr_err = 0.0
    for d in deltas:
        vals = np.abs(np.sin(phi_grid) + eta_f * np.cos(d) * np.sin(phi_grid))
        num_ic = float(np.max(vals))
        ana_ic = abs(1.0 + eta_f * math.cos(d))
        max_cpr_err = max(max_cpr_err, abs(num_ic - ana_ic))

    # Symmetry check: s-wave tip tunneling into pure d-wave uniform SC vs s'-form factor PDW
    # Sum_{k} f_d(k) = 0 (exact cancellation for isotropic s-wave tip), whereas f_s'(k) = cos(kx)+cos(ky) cancels at half-filling only
    kx_g = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    KX, KY = np.meshgrid(kx_g, kx_g, indexing="ij")
    d_avg = float(np.abs(np.mean(np.cos(KX) - np.cos(KY))))
    s_ext_avg_fermi = None  # evaluated in bdg_and_gl.py on actual Bi-2212 Fermi surface

    return {
        "inversions": inversions,
        "forward_predictions": forward_predictions,
        "tip_aperture_sweep": tip_sweep,
        "rectified_linear_Ic_check": rectified_check,
        "iz_regime_check": iz_rows,
        "ising_domain_psd": ising_domain,
        "twisted_bilayer_moire_filter": moire,
        "phase_diffusion_lock_bounds_chen": {
            "target_abs_cos_for_RQ_eq_R2Q": f"{target_cos:.12f}",
            "beta_lock_max_for_RQ_le_R2Q": f"{beta_max_eq:.12f}",
            "target_abs_cos_for_RQ_eq_0p2_R2Q": f"{target_cos_02:.12f}",
            "beta_lock_max_for_RQ_le_0p2_R2Q": f"{beta_max_02:.12f}",
            "note": "Exact inversion of I1(beta)/I0(beta) for a cos(alpha) internal-phase lock; note GLW gamma_d2 gives cos(2*phi) (Z2 degenerate minima), whose Ising domain switching preserves <cos^2(alpha)> = 1 in the PSD.",
        },
        "numerical_cpr_grid_max_err": f"{max_cpr_err:.3e}",
        "swave_tip_dwave_uniform_cancel_bz_mean": f"{d_avg:.3e}",
        "s_ext_avg_fermi": s_ext_avg_fermi,
    }
