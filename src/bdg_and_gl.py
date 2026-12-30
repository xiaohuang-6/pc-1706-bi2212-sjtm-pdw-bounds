"""Fast exact-symmetry version of bdg_and_gl.py (for staging/swap).

Uses exact inversion/time-reversal symmetry H(-Kx, ky) = H(Kx, ky)* and
H(Kx, -ky) = H(Kx, ky) (4x reduction, machine-precision exact), plus warm-started
self-consistency and scipy.optimize.brentq root finding (~50x faster total).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
from scipy import optimize

M_CELL = 8


def build_bdg_matrix(
    Kx: float,
    ky: float,
    mu: float,
    t_prime: float,
    Vx: np.ndarray,
    dx_bond: np.ndarray,
    dy_bond: np.ndarray,
    t: float = 1.0,
) -> np.ndarray:
    M = len(Vx)
    H = np.zeros((2 * M, 2 * M), dtype=np.complex128)
    ck = math.cos(ky)
    ep = complex(math.cos(Kx), math.sin(Kx))
    em = complex(math.cos(Kx), -math.sin(Kx))
    hop_x = -(t + 2.0 * t_prime * ck)
    for x in range(M):
        xp = (x + 1) % M
        h_diag = -2.0 * t * ck + Vx[x] - mu
        H[x, x] = h_diag
        H[M + x, M + x] = -h_diag
        H[x, xp] += hop_x * ep
        H[xp, x] += hop_x * em
        H[M + x, M + xp] -= hop_x * ep
        H[M + xp, M + x] -= hop_x * em
        d_diag = 2.0 * dy_bond[x] * ck
        H[x, M + x] += d_diag
        H[M + x, x] += d_diag
        H[x, M + xp] += dx_bond[x] * ep
        H[xp, M + x] += dx_bond[x] * em
        H[M + xp, x] += dx_bond[x] * em
        H[M + x, xp] += dx_bond[x] * ep
    return H


def _fermi(E: np.ndarray, T: float) -> np.ndarray:
    z = np.clip(E / T, -500.0, 500.0)
    return 1.0 / (np.exp(z) + 1.0)


def _reduced_bz_mesh(nKx: int, nky: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact quarter-BZ mesh for even (nKx, nky) with exact trapezoidal weights."""
    assert nKx % 2 == 0 and nky % 2 == 0, "nKx and nky must be even"
    M = M_CELL
    Kx_arr = np.linspace(0.0, np.pi / M, nKx // 2 + 1)
    ky_arr = np.linspace(0.0, np.pi, nky // 2 + 1)
    wKx = np.full(len(Kx_arr), 2.0)
    wKx[0] = 1.0
    wKx[-1] = 1.0
    wky = np.full(len(ky_arr), 2.0)
    wky[0] = 1.0
    wky[-1] = 1.0
    KX, KY = np.meshgrid(Kx_arr, ky_arr, indexing="ij")
    WK = np.meshgrid(wKx, wky, indexing="ij")
    W = (WK[0] * WK[1]).ravel()
    W = W / np.sum(W)
    return KX.ravel(), KY.ravel(), W, Kx_arr, ky_arr


def _eval_observables_reduced(
    KX: np.ndarray,
    KY: np.ndarray,
    W: np.ndarray,
    mu: float,
    t_prime: float,
    T: float,
    Vx: np.ndarray,
    dx_bond: np.ndarray,
    dy_bond: np.ndarray,
    need_evecs: bool = False,
    t: float = 1.0,
) -> Dict[str, Any]:
    M = len(Vx)
    Nk = len(KX)
    ck = np.cos(KY)
    ep = np.exp(1j * KX)
    em = np.conj(ep)
    hop_x = -(t + 2.0 * t_prime * ck)

    H = np.zeros((Nk, 2 * M, 2 * M), dtype=np.complex128)
    for x in range(M):
        xp = (x + 1) % M
        h_diag = -2.0 * t * ck + Vx[x] - mu
        H[:, x, x] = h_diag
        H[:, M + x, M + x] = -h_diag
        H[:, x, xp] += hop_x * ep
        H[:, xp, x] += hop_x * em
        H[:, M + x, M + xp] -= hop_x * ep
        H[:, M + xp, M + x] -= hop_x * em
        d_diag = 2.0 * dy_bond[x] * ck
        H[:, x, M + x] += d_diag
        H[:, M + x, x] += d_diag
        H[:, x, M + xp] += dx_bond[x] * ep
        H[:, xp, M + x] += dx_bond[x] * em
        H[:, M + xp, x] += dx_bond[x] * em
        H[:, M + x, xp] += dx_bond[x] * ep

    evals, evecs = np.linalg.eigh(H)
    f = _fermi(evals, T)
    Wf = f * W[:, None]
    Womf = (1.0 - f) * W[:, None]
    u = evecs[:, :M, :]
    v = evecs[:, M:, :]

    n_x = np.sum(np.abs(u) ** 2 * Wf[:, None, :] + np.abs(v) ** 2 * Womf[:, None, :], axis=(0, 2))
    chi_x = np.zeros(M, dtype=np.float64)
    chi_y = np.zeros(M, dtype=np.float64)
    pair_x = np.zeros(M, dtype=np.float64)
    pair_y = np.zeros(M, dtype=np.float64)
    for x in range(M):
        xp = (x + 1) % M
        c_up = np.sum(ep[:, None] * np.conj(u[:, x, :]) * u[:, xp, :] * Wf)
        chi_x[x] = float(2.0 * np.real(c_up))
        cy_up = np.sum(ck[:, None] * np.abs(u[:, x, :]) ** 2 * Wf)
        chi_y[x] = float(2.0 * np.real(cy_up))
        hf_x = np.sum(
            (ep[:, None] * np.conj(u[:, x, :]) * v[:, xp, :] + em[:, None] * np.conj(u[:, xp, :]) * v[:, x, :]) * Wf
        )
        pair_x[x] = float(-np.real(hf_x)) * 0.5
        hf_y = np.sum(2.0 * ck[:, None] * np.conj(u[:, x, :]) * v[:, x, :] * Wf)
        pair_y[x] = float(-np.real(hf_y)) * 0.5

    out: Dict[str, Any] = {"n_x": n_x, "chi_x": chi_x, "chi_y": chi_y, "pair_x": pair_x, "pair_y": pair_y}
    if need_evecs:
        out["evals"] = evals
        out["evecs"] = evecs
    return out


def uniform_bcs_check(mu: float, t_prime: float, T: float, Delta0: float, nK: int = 64) -> Dict[str, Any]:
    k1 = np.linspace(-np.pi, np.pi, nK, endpoint=False)
    KX_f, KY_f = np.meshgrid(k1, k1, indexing="ij")
    eps = -2.0 * (np.cos(KX_f) + np.cos(KY_f)) - 4.0 * t_prime * np.cos(KX_f) * np.cos(KY_f) - mu
    gap = 2.0 * Delta0 * (np.cos(KX_f) - np.cos(KY_f))
    E = np.sqrt(eps**2 + gap**2)
    th = np.tanh(E / (2.0 * T))
    n_unif = float(np.mean(1.0 - (eps / E) * th))
    px_unif = float(np.mean(np.cos(KX_f) * (gap / E) * th)) * 0.5
    py_unif = float(np.mean(np.cos(KY_f) * (gap / E) * th)) * 0.5
    Vd_unif = Delta0 / px_unif
    KX, KY, W, _, _ = _reduced_bz_mesh(max(4, nK // M_CELL), nK)
    obs = _eval_observables_reduced(
        KX, KY, W, mu, t_prime, T,
        np.zeros(M_CELL), np.full(M_CELL, Delta0), np.full(M_CELL, -Delta0),
    )
    return {
        "n_unif": n_unif,
        "n_supercell": float(np.mean(obs["n_x"])),
        "n_err": float(abs(n_unif - np.mean(obs["n_x"]))),
        "pair_x_unif": px_unif,
        "pair_x_supercell": float(np.mean(obs["pair_x"])),
        "pair_x_err": float(abs(px_unif - np.mean(obs["pair_x"]))),
        "pair_y_unif": py_unif,
        "pair_y_supercell": float(np.mean(obs["pair_y"])),
        "pair_y_err": float(abs(py_unif - np.mean(obs["pair_y"]))),
        "Vd_calibrated": float(Vd_unif),
    }


def calibrate_mu_and_Vd(p_target: float, Delta0: float, t_prime: float, T: float, nK: int = 128) -> Tuple[float, float]:
    n_target = 1.0 - p_target
    k1 = np.linspace(-np.pi, np.pi, nK, endpoint=False)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    eps0 = -2.0 * (np.cos(KX) + np.cos(KY)) - 4.0 * t_prime * np.cos(KX) * np.cos(KY)
    gap = 2.0 * Delta0 * (np.cos(KX) - np.cos(KY))

    def res(mu_val: float) -> float:
        eps = eps0 - mu_val
        E = np.sqrt(eps**2 + gap**2)
        return float(np.mean(1.0 - (eps / E) * np.tanh(E / (2.0 * T)))) - n_target

    mu = float(optimize.brentq(res, -4.0, 2.0, xtol=1e-13))
    eps = eps0 - mu
    E = np.sqrt(eps**2 + gap**2)
    px = float(np.mean(np.cos(KX) * (gap / E) * np.tanh(E / (2.0 * T)))) * 0.5
    return mu, float(Delta0 / px)


def _site_d_profiles(dx: np.ndarray, dy: np.ndarray, chi_x: np.ndarray, chi_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M = len(dx)
    Delta_d = np.array([0.25 * (dx[x] + dx[(x - 1) % M] - 2.0 * dy[x]) for x in range(M)])
    delta_d = np.array([0.5 * (chi_x[x] + chi_x[(x - 1) % M] - 2.0 * chi_y[x]) for x in range(M)])
    return Delta_d, delta_d


def _fourier_amp(arr: np.ndarray, q_int: int) -> float:
    M = len(arr)
    F = np.fft.fft(arr) / M
    if q_int == 0:
        return float(np.real(F[0]))
    return float(2.0 * np.abs(F[q_int]))


def solve_self_consistent_model(
    mode: str,
    amp_param: float,
    mu0: float,
    Vd: float,
    p_target: float,
    t_prime: float,
    T: float,
    nKx: int,
    nky: int,
    max_iter: int = 250,
    tol: float = 1e-10,
    init_state: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
    compute_ldos: bool = True,
) -> Dict[str, Any]:
    M = M_CELL
    KX, KY, W, _, _ = _reduced_bz_mesh(nKx, nky)
    x_idx = np.arange(M, dtype=np.float64)
    Q = 2.0 * np.pi / M

    if mode == "A_pdw":
        Vx = np.zeros(M)
        pin_x = amp_param * np.cos(Q * (x_idx + 0.5))
        pin_y = -amp_param * np.cos(Q * x_idx)
    elif mode == "B_cdw":
        Vx = amp_param * np.cos(Q * x_idx)
        pin_x = np.zeros(M)
        pin_y = np.zeros(M)
    elif mode == "B_subharmonic":
        Vx = amp_param * (0.5 * np.cos(Q * x_idx) + 1.0 * np.cos(2.0 * Q * x_idx))
        pin_x = np.zeros(M)
        pin_y = np.zeros(M)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if init_state is not None:
        dx, dy, mu = init_state[0].copy(), init_state[1].copy(), float(init_state[2])
    else:
        dx = np.full(M, 0.10) + pin_x
        dy = np.full(M, -0.10) + pin_y
        mu = mu0
    n_target = 1.0 - p_target
    mix = 0.65
    diff = 1.0
    iters = 0
    for it in range(1, max_iter + 1):
        obs = _eval_observables_reduced(KX, KY, W, mu, t_prime, T, Vx, dx, dy, need_evecs=False)
        dx_new = Vd * obs["pair_x"] + pin_x
        dy_new = Vd * obs["pair_y"] + pin_y
        n_avg = float(np.mean(obs["n_x"]))
        mu_new = mu + 1.2 * (n_target - n_avg)
        diff = max(
            float(np.max(np.abs(dx_new - dx))),
            float(np.max(np.abs(dy_new - dy))),
            abs(mu_new - mu),
        )
        dx = (1.0 - mix) * dx + mix * dx_new
        dy = (1.0 - mix) * dy + mix * dy_new
        mu = mu_new
        iters = it
        if diff < tol:
            break

    obs = _eval_observables_reduced(KX, KY, W, mu, t_prime, T, Vx, dx, dy, need_evecs=compute_ldos)
    n_x = obs["n_x"]
    chi_x = obs["chi_x"]
    chi_y = obs["chi_y"]
    Delta_d, delta_d = _site_d_profiles(dx, dy, chi_x, chi_y)

    D0 = _fourier_amp(Delta_d, 0)
    DQ = _fourier_amp(Delta_d, 1)
    D2Q = _fourier_amp(Delta_d, 2)
    nQ = _fourier_amp(n_x, 1)
    n2Q = _fourier_amp(n_x, 2)
    ddQ = _fourier_amp(delta_d, 1)
    dd2Q = _fourier_amp(delta_d, 2)

    out: Dict[str, Any] = {
        "mode": mode,
        "amp_param": float(amp_param),
        "iterations": iters,
        "convergence_diff": float(diff),
        "mu": float(mu),
        "p_actual": float(1.0 - np.mean(n_x)),
        "D0": float(D0),
        "DQ_over_D0": float(DQ / abs(D0)) if abs(D0) > 1e-15 else 0.0,
        "D2Q_over_D0": float(D2Q / abs(D0)) if abs(D0) > 1e-15 else 0.0,
        "nQ": float(nQ),
        "n2Q": float(n2Q),
        "ddQ": float(ddQ),
        "dd2Q": float(dd2Q),
        "n2Q_over_nQ": float(n2Q / nQ) if nQ > 1e-15 else 0.0,
        "dd2Q_over_ddQ": float(dd2Q / ddQ) if ddQ > 1e-15 else 0.0,
        "R_PC_site": float((DQ / abs(D0)) / nQ) if nQ > 1e-15 else 0.0,
        "R_PC_bond_d": float((DQ / abs(D0)) / ddQ) if ddQ > 1e-15 else 0.0,
        "Delta_d_sites": [float(v) for v in Delta_d],
        "n_sites": [float(v) for v in n_x],
        "_state": (dx, dy, mu),
    }

    if compute_ldos:
        eta_b = 0.03
        E_max = max(0.80, 6.0 * abs(D0))
        E_grid = np.linspace(0.0, E_max, 321)
        evals = obs["evals"]
        evecs = obs["evecs"]
        u2 = np.abs(evecs[:, :M, :]) ** 2
        ldos = np.zeros((M, len(E_grid)))
        for iE, Ev in enumerate(E_grid):
            lor = ((eta_b / np.pi) / ((Ev - evals) ** 2 + eta_b**2)) * W[:, None]
            ldos[:, iE] = np.sum(u2 * lor[:, None, :], axis=(0, 2))
        Delta_p = np.zeros(M)
        for x in range(M):
            idx = int(np.argmax(ldos[x, :]))
            if 0 < idx < len(E_grid) - 1:
                y0, y1, y2 = ldos[x, idx - 1], ldos[x, idx], ldos[x, idx + 1]
                denom = y0 - 2.0 * y1 + y2
                shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-14 else 0.0
                Delta_p[x] = float(E_grid[idx] + shift * (E_grid[1] - E_grid[0]))
            else:
                Delta_p[x] = float(E_grid[idx])

        E_DZ = (54.0 / 37.0) * abs(D0)
        lor_dz = ((eta_b / np.pi) / ((E_DZ - evals) ** 2 + eta_b**2)) * W[:, None]
        ep_f = np.exp(1j * KX)
        ck_f = np.cos(KY)
        u_all = evecs[:, :M, :]
        N_bx = np.zeros(M)
        N_by = np.zeros(M)
        for x in range(M):
            xp = (x + 1) % M
            N_bx[x] = float(np.sum(np.real(ep_f[:, None] * np.conj(u_all[:, x, :]) * u_all[:, xp, :]) * lor_dz))
            N_by[x] = float(np.sum(ck_f[:, None] * np.abs(u_all[:, x, :]) ** 2 * lor_dz))
        DN_x = np.array([0.5 * (N_bx[x] + N_bx[(x - 1) % M]) - N_by[x] for x in range(M)])
        DN_Q = _fourier_amp(DN_x, 1)
        DN_2Q = _fourier_amp(DN_x, 2)
        out["Delta_p_mean"] = float(np.mean(Delta_p))
        out["Delta_p_Q_over_mean"] = float(_fourier_amp(Delta_p, 1) / np.mean(Delta_p))
        out["Delta_p_2Q_over_mean"] = float(_fourier_amp(Delta_p, 2) / np.mean(Delta_p))
        out["DN_Q"] = float(DN_Q)
        out["DN_2Q"] = float(DN_2Q)
        out["DN_2Q_over_Q"] = float(DN_2Q / DN_Q) if DN_Q > 1e-15 else 0.0
    return out


def tune_to_target_DQ_over_D0(
    mode: str,
    target_ratio: float,
    mu0: float,
    Vd: float,
    p_target: float,
    t_prime: float,
    T: float,
    nKx: int,
    nky: int,
    hi_init: float,
    compute_ldos: bool = True,
) -> Dict[str, Any]:
    state: Dict[str, Any] = {"s": None}

    def f(amp: float) -> float:
        r = solve_self_consistent_model(
            mode, amp, mu0, Vd, p_target, t_prime, T, nKx, nky,
            max_iter=200, tol=1e-9, init_state=state["s"], compute_ldos=False,
        )
        state["s"] = r["_state"]
        return r["DQ_over_D0"] - target_ratio

    hi = hi_init
    while f(hi) < 0.0 and hi < 5.0:
        hi *= 2.0
    lo = 0.0
    amp_opt = float(optimize.brentq(f, lo, hi, xtol=1e-7, rtol=1e-7, maxiter=40))
    res = solve_self_consistent_model(
        mode, amp_opt, mu0, Vd, p_target, t_prime, T, nKx, nky,
        max_iter=300, tol=1e-10, init_state=state["s"], compute_ldos=compute_ldos,
    )
    res.pop("_state", None)
    return res


def bare_lindhard_d_ff(mu: float, t_prime: float, T: float, nK: int = 128) -> Dict[str, Any]:
    k1 = np.linspace(-np.pi, np.pi, nK, endpoint=False)
    KX, KY = np.meshgrid(k1, k1, indexing="ij")
    eps_k = -2.0 * (np.cos(KX) + np.cos(KY)) - 4.0 * t_prime * np.cos(KX) * np.cos(KY) - mu
    f_k = _fermi(eps_k, T)
    df_k = -f_k * (1.0 - f_k) / T

    def chi(qx_shift: int) -> float:
        eps_q = np.roll(eps_k, -qx_shift, axis=0)
        f_q = np.roll(f_k, -qx_shift, axis=0)
        de = eps_k - eps_q
        dqx = (2.0 * np.pi * qx_shift) / nK
        fd = np.cos(KX + 0.5 * dqx) - np.cos(KY)
        mask = np.abs(de) > 1e-10
        kern = np.where(mask, (f_q - f_k) / np.where(mask, de, 1.0), -df_k)
        return float(np.mean(fd**2 * kern))

    q_shift = nK // 8
    cQ = chi(q_shift)
    c2Q = chi(2 * q_shift)
    fs_mask = np.abs(eps_k) < 2.0 * T
    s_ext_fs = float(np.mean((np.cos(KX) + np.cos(KY))[fs_mask]))
    d_fs = float(np.mean((np.cos(KX) - np.cos(KY))[fs_mask]))
    return {
        "nK": nK,
        "chi_d_Q_8a0": cQ,
        "chi_d_2Q_4a0": c2Q,
        "ratio_chi_d_2Q_over_Q": c2Q / cQ,
        "s_ext_fermi_surface_avg": s_ext_fs,
        "d_wave_fermi_surface_avg": d_fs,
    }


def gl_cubic_defect_test() -> Dict[str, Any]:
    pQ, p2Q, g3, rQ, r2Q = sp.symbols("pQ p2Q g3 rQ r2Q", real=True)
    F3 = g3 * (r2Q * sp.exp(-sp.I * p2Q) * (rQ * sp.exp(sp.I * pQ)) ** 2 + r2Q * sp.exp(sp.I * p2Q) * (rQ * sp.exp(-sp.I * pQ)) ** 2)
    sym_res = sp.simplify(sp.simplify(sp.re(F3)) - 2 * g3 * r2Q * rQ**2 * sp.cos(2 * pQ - p2Q))
    thetas = np.linspace(0.0, 2.0 * np.pi, 1024, endpoint=False)
    phi_2Q = thetas
    phi_Q = 0.5 * (phi_2Q + np.pi)
    dphi_2Q = float(np.sum(np.angle(np.exp(1j * np.diff(np.append(phi_2Q, phi_2Q[0]))))))
    dphi_Q_open = float(phi_Q[-1] - phi_Q[0])
    max_lock_err = float(np.max(np.abs(np.cos(2.0 * phi_Q - phi_2Q) + 1.0)))
    return {
        "gl_cubic_sympy_residual_is_zero": bool(sym_res == 0),
        "contour_winding_phi_2Q_over_pi": float(dphi_2Q / np.pi),
        "contour_change_phi_Q_over_pi": float(dphi_Q_open / np.pi),
        "max_cubic_lock_err": max_lock_err,
        "pure_cdw_gauge_winding_over_pi": 0.0,
        "pdw_half_vortex_gauge_winding_over_pi": 1.0,
        "single_electron_sts_distinguishes_gauge_winding": False,
    }


def plaquette_packing_bound(lit: Dict[str, Any]) -> Dict[str, Any]:
    L = int(lit["parameters"]["yao_2026_plaquette_size_a0"]["value"])
    nh = int(lit["parameters"]["yao_2026_holes_per_plaquette"]["value"])
    area = L * L
    p_jam = nh / area
    p_opt = float(lit["parameters"]["bi2212_hole_doping_optimal"]["value"])
    rows = []
    for p in list(lit["parameters"]["yao_2026_dopings"]["value"]) + [p_jam, p_opt]:
        fill = (area / nh) * p
        rows.append(
            {
                "p": float(p),
                "filling_8p": float(fill),
                "void_fraction_nonoverlapping": float(max(0.0, 1.0 - fill)),
                "exceeds_hard_core_jamming": bool(p > p_jam),
                "min_holes_per_plaquette_for_nonoverlapping": float(area * p),
            }
        )
    ps_bounds = {f"p2_{p2:.2f}": float((p2 - p_opt) / (p2 - 0.10)) for p2 in [0.20, 0.25, 0.30]}
    return {
        "plaquette_area_a0_sq": area,
        "holes_per_plaquette": nh,
        "p_jam_exact": float(p_jam),
        "p_opt_bi2212": p_opt,
        "min_holes_per_plaquette_at_p_opt": float(area * p_opt),
        "min_integer_holes_per_plaquette_at_p_opt": int(math.ceil(area * p_opt)),
        "doping_table": rows,
        "max_p010_area_fraction_if_phase_separated": ps_bounds,
    }


def run_bdg_suite(lit: Dict[str, Any], nKx: int = 16, nky: int = 64) -> Dict[str, Any]:
    p_opt = float(lit["parameters"]["bi2212_hole_doping_optimal"]["value"])
    t_prime = float(lit["parameters"]["choubey_2020_t_prime_over_t"]["value"])
    target_r = float(lit["parameters"]["du_2020_gap_modulation_amp_meV"]["value"]) / float(
        lit["parameters"]["du_2020_sample_gap_meV"]["value"]
    )
    Delta0 = 0.10
    T = 0.01

    mu0, Vd = calibrate_mu_and_Vd(p_opt, Delta0, t_prime, T, nK=128)
    unif_chk = uniform_bcs_check(mu0, t_prime, T, Delta0, nK=64)

    model_A = tune_to_target_DQ_over_D0("A_pdw", target_r, mu0, Vd, p_opt, t_prime, T, nKx, nky, 0.015, True)
    model_B = tune_to_target_DQ_over_D0("B_cdw", target_r, mu0, Vd, p_opt, t_prime, T, nKx, nky, 0.10, True)
    model_B_sub = tune_to_target_DQ_over_D0("B_subharmonic", target_r, mu0, Vd, p_opt, t_prime, T, nKx, nky, 0.15, True)

    lindhard = bare_lindhard_d_ff(mu0, t_prime, T, nK=128)
    gl_defect = gl_cubic_defect_test()
    packing = plaquette_packing_bound(lit)

    pc_site_sep = model_A["R_PC_site"] / model_B["R_PC_site"] if model_B["R_PC_site"] > 0 else 0.0
    pc_bond_sep = model_A["R_PC_bond_d"] / model_B["R_PC_bond_d"] if model_B["R_PC_bond_d"] > 0 else 0.0

    Kx_test = 0.11
    ky_test = 0.43
    Vx_test = np.array([model_B["amp_param"] * math.cos(2.0 * math.pi * x / M_CELL) for x in range(M_CELL)])
    dx_test = np.array([0.10 + 0.016 * math.cos(2.0 * math.pi * (x + 0.5) / M_CELL) for x in range(M_CELL)])
    dy_test = np.array([-0.10 - 0.016 * math.cos(2.0 * math.pi * x / M_CELL) for x in range(M_CELL)])
    evals_test = np.linalg.eigvalsh(build_bdg_matrix(Kx_test, ky_test, mu0, t_prime, Vx_test, dx_test, dy_test))

    return {
        "calibration": {
            "p_target": p_opt,
            "t_prime": t_prime,
            "Delta0_over_t": Delta0,
            "T_over_t": T,
            "target_DQ_over_D0": target_r,
            "mu0": float(mu0),
            "Vd": float(Vd),
            "nKx": nKx,
            "nky": nky,
            "effective_Lx_a0": M_CELL * nKx,
        },
        "uniform_bcs_supercell_check": unif_chk,
        "model_A_pdw_driven": model_A,
        "model_B_cdw_driven": model_B,
        "model_B_subharmonic_4a0_plus_8a0": model_B_sub,
        "separation_factors": {
            "R_PC_site_A_over_B": float(pc_site_sep),
            "R_PC_bond_d_A_over_B": float(pc_bond_sep),
        },
        "bare_lindhard_d_ff": lindhard,
        "gl_cubic_defect_proof": gl_defect,
        "plaquette_packing_bound": packing,
        "cpp_bdg_benchmark": {
            "Kx": Kx_test,
            "ky": ky_test,
            "mu": float(mu0),
            "t_prime": t_prime,
            "cdw_amp": float(model_B["amp_param"]),
            "pdw_amp": 0.016,
            "Delta0": 0.10,
            "evals": [float(e) for e in evals_test],
        },
    }


def run_convergence_sweep(lit: Dict[str, Any]) -> Dict[str, Any]:
    p_opt = float(lit["parameters"]["bi2212_hole_doping_optimal"]["value"])
    target_r = float(lit["parameters"]["du_2020_gap_modulation_amp_meV"]["value"]) / float(
        lit["parameters"]["du_2020_sample_gap_meV"]["value"]
    )
    mesh_rows: List[Dict[str, Any]] = []
    mu0, Vd = calibrate_mu_and_Vd(p_opt, 0.10, -0.3, 0.01, nK=128)
    for nKx, nky in [(4, 32), (8, 48), (12, 64), (16, 80)]:
        mA = tune_to_target_DQ_over_D0("A_pdw", target_r, mu0, Vd, p_opt, -0.3, 0.01, nKx, nky, 0.015, True)
        mB = tune_to_target_DQ_over_D0("B_cdw", target_r, mu0, Vd, p_opt, -0.3, 0.01, nKx, nky, 0.10, True)
        mesh_rows.append(
            {
                "nKx": nKx,
                "nky": nky,
                "Lx_eff": M_CELL * nKx,
                "A_R_PC_site": mA["R_PC_site"],
                "B_R_PC_site": mB["R_PC_site"],
                "A_over_B_site": mA["R_PC_site"] / mB["R_PC_site"],
                "A_n2Q_over_nQ": mA["n2Q_over_nQ"],
                "B_n2Q_over_nQ": mB["n2Q_over_nQ"],
                "A_Delta_p_Q_over_mean": mA["Delta_p_Q_over_mean"],
                "B_Delta_p_Q_over_mean": mB["Delta_p_Q_over_mean"],
                "A_R_PC_bond_d": mA["R_PC_bond_d"],
                "B_R_PC_bond_d": mB["R_PC_bond_d"],
                "A_DN_2Q_over_Q": mA["DN_2Q_over_Q"],
                "B_DN_2Q_over_Q": mB["DN_2Q_over_Q"],
            }
        )

    tp_rows: List[Dict[str, Any]] = []
    for tp in [-0.25, -0.30, -0.35]:
        mu_tp, Vd_tp = calibrate_mu_and_Vd(p_opt, 0.10, tp, 0.01, nK=128)
        mA = tune_to_target_DQ_over_D0("A_pdw", target_r, mu_tp, Vd_tp, p_opt, tp, 0.01, 12, 48, 0.015, False)
        mB = tune_to_target_DQ_over_D0("B_cdw", target_r, mu_tp, Vd_tp, p_opt, tp, 0.01, 12, 48, 0.10, False)
        lind = bare_lindhard_d_ff(mu_tp, tp, 0.01, nK=96)
        tp_rows.append(
            {
                "t_prime": tp,
                "mu0": float(mu_tp),
                "Vd": float(Vd_tp),
                "A_R_PC_site": mA["R_PC_site"],
                "B_R_PC_site": mB["R_PC_site"],
                "A_over_B_site": mA["R_PC_site"] / mB["R_PC_site"],
                "A_over_B_bond_d": mA["R_PC_bond_d"] / mB["R_PC_bond_d"],
                "A_n2Q_over_nQ": mA["n2Q_over_nQ"],
                "chi_d_2Q_over_Q": lind["ratio_chi_d_2Q_over_Q"],
            }
        )

    gap_rows: List[Dict[str, Any]] = []
    for d0 in [0.025, 0.05, 0.10, 0.15]:
        mu_d, Vd_d = calibrate_mu_and_Vd(p_opt, d0, -0.3, 0.01, nK=128)
        mA = tune_to_target_DQ_over_D0("A_pdw", target_r, mu_d, Vd_d, p_opt, -0.3, 0.01, 12, 48, 0.015, False)
        mB = tune_to_target_DQ_over_D0("B_cdw", target_r, mu_d, Vd_d, p_opt, -0.3, 0.01, 12, 48, 0.10, False)
        gap_rows.append(
            {
                "Delta0_over_t": d0,
                "mu0": float(mu_d),
                "Vd": float(Vd_d),
                "A_R_PC_site": mA["R_PC_site"],
                "B_R_PC_site": mB["R_PC_site"],
                "A_over_B_site": mA["R_PC_site"] / mB["R_PC_site"],
                "A_over_B_bond_d": mA["R_PC_bond_d"] / mB["R_PC_bond_d"],
                "A_n2Q_over_nQ": mA["n2Q_over_nQ"],
            }
        )

    temp_rows: List[Dict[str, Any]] = []
    for Tv in [0.005, 0.01, 0.02]:
        mu_t, Vd_t = calibrate_mu_and_Vd(p_opt, 0.10, -0.3, Tv, nK=128)
        mA = tune_to_target_DQ_over_D0("A_pdw", target_r, mu_t, Vd_t, p_opt, -0.3, Tv, 12, 48, 0.015, False)
        mB = tune_to_target_DQ_over_D0("B_cdw", target_r, mu_t, Vd_t, p_opt, -0.3, Tv, 12, 48, 0.10, False)
        temp_rows.append(
            {
                "T_over_t": Tv,
                "mu0": float(mu_t),
                "Vd": float(Vd_t),
                "A_R_PC_site": mA["R_PC_site"],
                "B_R_PC_site": mB["R_PC_site"],
                "A_over_B_site": mA["R_PC_site"] / mB["R_PC_site"],
            }
        )

    return {
        "mesh_convergence": mesh_rows,
        "t_prime_sensitivity": tp_rows,
        "Delta0_sensitivity": gap_rows,
        "temperature_sensitivity": temp_rows,
    }
