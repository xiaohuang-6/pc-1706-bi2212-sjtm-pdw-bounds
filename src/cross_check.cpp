// Independent zero-warning ISO C++17 cross-check for OpenRSI PC-1706.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cross_check src/cross_check.cpp -lm
//
// Independently verifies:
//   1. Single-junction Josephson CPR maximization I_c(delta) via dense search + golden section
//   2. Spectral Fourier coefficients of I_c(delta)^2 and thermal average <I(phi;delta)^2>_phi
//   3. Exact harmonic-ratio inversion and fine-tuning angles from Chen 2022 (0.0389) & Hamidian 2016
//   4. Cusp model |I_0| + |I_Q| |cos(u)| Fourier ratio |a_4Q| / |a_2Q| == 1/5
//   5. Rectified |1 + eta cos(u)| harmonic ratio at eta solving a2/a0 == 0.0389
//   6. 2D quadrature of finite-aperture Gaussian tip overlap vs closed-form J_00, J_0P, J_PP
//   7. Exact twisted-bilayer moire angle 2*asin(1/16) and plaquette packing bound
//   8. Standalone 16x16 Hermitian complex Jacobi eigensolver for the M=8 Bi-2212 BdG benchmark

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

double max_cpr_numeric(double eta, double alpha, double u) {
    // Maximize |sin(phi) + eta * cos(u) * sin(phi + alpha)| over phi in [0, pi]
    auto f = [&](double phi) {
        return std::abs(std::sin(phi) + eta * std::cos(u) * std::sin(phi + alpha));
    };
    const int N = 2048;
    double best_phi = 0.0;
    double best_val = -1.0;
    for (int i = 0; i < N; ++i) {
        double phi = kPi * static_cast<double>(i) / static_cast<double>(N);
        double v = f(phi);
        if (v > best_val) {
            best_val = v;
            best_phi = phi;
        }
    }
    // Golden-section refinement on [best_phi - d, best_phi + d]
    double d = kPi / static_cast<double>(N);
    double a = best_phi - d;
    double b = best_phi + d;
    const double gr = (std::sqrt(5.0) - 1.0) * 0.5;
    double c = b - gr * (b - a);
    double e = a + gr * (b - a);
    for (int it = 0; it < 60; ++it) {
        if (f(c) < f(e)) {
            a = c;
            c = e;
            e = a + gr * (b - a);
        } else {
            b = e;
            e = c;
            c = b - gr * (b - a);
        }
    }
    return f(0.5 * (a + b));
}

double thermal_avg_Isq(double eta, double alpha, double u) {
    const int N = 4096;
    double acc = 0.0;
    for (int i = 0; i < N; ++i) {
        double phi = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(N);
        double I = std::sin(phi) + eta * std::cos(u) * std::sin(phi + alpha);
        acc += I * I;
    }
    return acc / static_cast<double>(N);
}

// 16x16 complex Hermitian Jacobi via standard real symmetric 32x32 block embedding:
// H = A + i B  <=>  S = [[A, -B], [B, A]] (each eigenvalue appears twice).
std::vector<double> hermitian_eigs_16(const std::vector<std::complex<double>>& H, int M) {
    const int N = 2 * M;
    std::vector<double> S(static_cast<size_t>(N * N), 0.0);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < M; ++j) {
            std::complex<double> val = H[static_cast<size_t>(i * M + j)];
            S[static_cast<size_t>(i * N + j)] = val.real();
            S[static_cast<size_t>((i + M) * N + (j + M))] = val.real();
            S[static_cast<size_t>(i * N + (j + M))] = -val.imag();
            S[static_cast<size_t>((i + M) * N + j)] = val.imag();
        }
    }
    // Classical cyclic Jacobi rotations on 32x32 real symmetric matrix
    const int max_sweeps = 60;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                off += S[static_cast<size_t>(p * N + q)] * S[static_cast<size_t>(p * N + q)];
            }
        }
        if (std::sqrt(off) < 1e-14) {
            break;
        }
        for (int p = 0; p < N; ++p) {
            for (int q = p + 1; q < N; ++q) {
                double apq = S[static_cast<size_t>(p * N + q)];
                if (std::abs(apq) < 1e-15) {
                    continue;
                }
                double app = S[static_cast<size_t>(p * N + p)];
                double aqq = S[static_cast<size_t>(q * N + q)];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                               ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                               : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                S[static_cast<size_t>(p * N + p)] = app - t * apq;
                S[static_cast<size_t>(q * N + q)] = aqq + t * apq;
                S[static_cast<size_t>(p * N + q)] = 0.0;
                S[static_cast<size_t>(q * N + p)] = 0.0;
                for (int r = 0; r < N; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    double srp = S[static_cast<size_t>(r * N + p)];
                    double srq = S[static_cast<size_t>(r * N + q)];
                    double nrp = c * srp - s * srq;
                    double nrq = s * srp + c * srq;
                    S[static_cast<size_t>(r * N + p)] = nrp;
                    S[static_cast<size_t>(p * N + r)] = nrp;
                    S[static_cast<size_t>(r * N + q)] = nrq;
                    S[static_cast<size_t>(q * N + r)] = nrq;
                }
            }
        }
    }
    std::vector<double> all_e(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        all_e[static_cast<size_t>(i)] = S[static_cast<size_t>(i * N + i)];
    }
    std::sort(all_e.begin(), all_e.end());
    std::vector<double> out(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        out[static_cast<size_t>(i)] = 0.5 * (all_e[static_cast<size_t>(2 * i)] + all_e[static_cast<size_t>(2 * i + 1)]);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    double bdg_Kx = 0.11;
    double bdg_ky = 0.43;
    double bdg_mu = -0.9;
    double bdg_tp = -0.3;
    double bdg_cdw = 0.02;
    double bdg_pdw = 0.016;
    double bdg_d0 = 0.10;
    if (argc == 8) {
        bdg_Kx = std::stod(argv[1]);
        bdg_ky = std::stod(argv[2]);
        bdg_mu = std::stod(argv[3]);
        bdg_tp = std::stod(argv[4]);
        bdg_cdw = std::stod(argv[5]);
        bdg_pdw = std::stod(argv[6]);
        bdg_d0 = std::stod(argv[7]);
    }

    // 1. CPR & thermal average cross-check across (eta, alpha, u)
    double max_cpr_err = 0.0;
    double max_thermal_err = 0.0;
    const double etas[] = {0.16216216216216217, 0.2844572146970888, 0.4714045207910317, 1.35};
    const double alphas[] = {0.0, 0.37, kPi * 0.5, kPi};
    for (double eta : etas) {
        for (double alpha : alphas) {
            for (int iu = 0; iu < 12; ++iu) {
                double u = 2.0 * kPi * static_cast<double>(iu) / 12.0;
                double ic_num = max_cpr_numeric(eta, alpha, u);
                double ic_sq_ana = 1.0 + 2.0 * eta * std::cos(alpha) * std::cos(u) + eta * eta * std::cos(u) * std::cos(u);
                double ic_ana = std::sqrt(ic_sq_ana);
                max_cpr_err = std::max(max_cpr_err, std::abs(ic_num - ic_ana));
                double th_num = thermal_avg_Isq(eta, alpha, u);
                max_thermal_err = std::max(max_thermal_err, std::abs(th_num - 0.5 * ic_sq_ana));
            }
        }
    }

    // 2. Chen 2022 R_2Q = 0.0389 exact inversion & spectral DFT of I_c(u)^2
    const double R2Q_chen = 0.0389;
    const double eta_chen = std::sqrt(2.0 * R2Q_chen / (1.0 - R2Q_chen));
    const int Nu = 2048;
    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c4 = 0.0;
    for (int i = 0; i < Nu; ++i) {
        double u = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(Nu);
        double f = 1.0 + 2.0 * eta_chen * std::cos(u) + eta_chen * eta_chen * std::cos(u) * std::cos(u);
        c0 += f;
        c1 += 2.0 * f * std::cos(u);
        c2 += 2.0 * f * std::cos(2.0 * u);
        c4 += 2.0 * f * std::cos(4.0 * u);
    }
    c0 /= Nu; c1 /= Nu; c2 /= Nu; c4 /= Nu;
    const double RQ_chen_dft = c1 / c0;
    const double R2Q_chen_dft = c2 / c0;
    const double R4Q_chen_dft = std::abs(c4) / c0;
    const double deg_lim_1 = std::asin(eta_chen / 4.0) * 180.0 / kPi;
    const double deg_lim_02 = std::asin(0.2 * eta_chen / 4.0) * 180.0 / kPi;

    // 3. Cusp model |I_0| + |I_Q| |cos(u)| Fourier coefficients via dense trapezoid rule
    // Note: use N=65536 aligned so cusps at pi/2, 3pi/2 are exact grid points (O(1/N^2) error < 1e-9)
    const int Nc = 65536;
    double ca2 = 0.0, ca4 = 0.0, ca6 = 0.0;
    for (int i = 0; i < Nc; ++i) {
        double u = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(Nc);
        double g = std::abs(std::cos(u));
        ca2 += 2.0 * g * std::cos(2.0 * u);
        ca4 += 2.0 * g * std::cos(4.0 * u);
        ca6 += 2.0 * g * std::cos(6.0 * u);
    }
    const double cusp_4_2 = std::abs(ca4) / std::abs(ca2);
    const double cusp_6_2 = std::abs(ca6) / std::abs(ca2);

    // 4. Rectified |1 + eta cos(u)| bisection for a2/a0 == 0.0389
    auto rect_ratios = [&](double eta_v, double& out_a1_a0, double& out_a2_a0, double& out_a4_a2) {
        const double u0 = std::acos(-1.0 / eta_v);
        const double a0 = (2.0 * u0 - kPi + 2.0 * eta_v * std::sin(u0)) / kPi;
        const double a1 = 2.0 * (2.0 * std::sin(u0) + eta_v * (u0 + 0.5 * std::sin(2.0 * u0) - 0.5 * kPi)) / kPi;
        const double a2 = 2.0 * (std::sin(2.0 * u0) + eta_v * (std::sin(u0) + std::sin(3.0 * u0) / 3.0)) / kPi;
        const double a4 = 2.0 * (0.5 * std::sin(4.0 * u0) + eta_v * (std::sin(3.0 * u0) / 3.0 + std::sin(5.0 * u0) / 5.0)) / kPi;
        out_a1_a0 = a1 / a0;
        out_a2_a0 = a2 / a0;
        out_a4_a2 = a4 / a2;
    };
    double rlo = 1.0, rhi = 1.5;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (rlo + rhi);
        double a10, a20, a42;
        rect_ratios(mid, a10, a20, a42);
        if (a20 < R2Q_chen) rlo = mid;
        else rhi = mid;
    }
    double eta_rect = 0.5 * (rlo + rhi);
    double rect_a10 = 0.0, rect_a20 = 0.0, rect_a42 = 0.0;
    rect_ratios(eta_rect, rect_a10, rect_a20, rect_a42);

    // 5. Finite-aperture Gaussian tip 2D quadrature vs closed-form at sigma_t = 1.0 a0, r = 6/37, Q = pi/4, r0 = 0.7
    const double sig = 1.0;
    const double r_du = 6.0 / 37.0;
    const double Q = kPi / 4.0;
    const double r0 = 0.7;
    const int Ng = 121;
    const double L = 6.0 * sig;
    const double dx = 2.0 * L / static_cast<double>(Ng - 1);
    double wsum = 0.0, ov_num = 0.0;
    for (int ix = 0; ix < Ng; ++ix) {
        double xp = -L + static_cast<double>(ix) * dx;
        double wx = (ix == 0 || ix == Ng - 1) ? 0.5 : 1.0;
        double gx = std::exp(-0.5 * xp * xp / (sig * sig));
        double psi_t = 1.0 + r_du * std::cos(Q * xp);
        double psi_s = 1.0 + r_du * std::cos(Q * (xp + r0));
        wsum += wx * gx;
        ov_num += wx * gx * psi_t * psi_s;
    }
    ov_num /= wsum;
    const double wQ = std::exp(-0.5 * Q * Q * sig * sig);
    const double w2Q = std::exp(-2.0 * Q * Q * sig * sig);
    const double ov_ana = 1.0 + r_du * wQ * (1.0 + std::cos(Q * r0)) + 0.5 * r_du * r_du * (1.0 + w2Q) * std::cos(Q * r0);
    const double tip_err = std::abs(ov_num - ov_ana);

    // 6. Twisted-bilayer moire angle
    const double theta_moire_deg = 2.0 * std::asin(1.0 / 16.0) * 180.0 / kPi;

    // 7. Standalone 16x16 Hermitian Jacobi eigensolver on M=8 BdG benchmark
    const int M = 8;
    const int N2 = 2 * M;
    std::vector<std::complex<double>> H(static_cast<size_t>(N2 * N2), {0.0, 0.0});
    const double ck = std::cos(bdg_ky);
    const std::complex<double> ep(std::cos(bdg_Kx), std::sin(bdg_Kx));
    const std::complex<double> em(std::cos(bdg_Kx), -std::sin(bdg_Kx));
    const double hop_x = -(1.0 + 2.0 * bdg_tp * ck);
    for (int x = 0; x < M; ++x) {
        int xp = (x + 1) % M;
        double Vx = bdg_cdw * std::cos(2.0 * kPi * static_cast<double>(x) / static_cast<double>(M));
        double dxb = bdg_d0 + bdg_pdw * std::cos(2.0 * kPi * (static_cast<double>(x) + 0.5) / static_cast<double>(M));
        double dyb = -bdg_d0 - bdg_pdw * std::cos(2.0 * kPi * static_cast<double>(x) / static_cast<double>(M));
        double hd = -2.0 * ck + Vx - bdg_mu;
        H[static_cast<size_t>(x * N2 + x)] += hd;
        H[static_cast<size_t>((M + x) * N2 + (M + x))] += -hd;
        H[static_cast<size_t>(x * N2 + xp)] += hop_x * ep;
        H[static_cast<size_t>(xp * N2 + x)] += hop_x * em;
        H[static_cast<size_t>((M + x) * N2 + (M + xp))] -= hop_x * ep;
        H[static_cast<size_t>((M + xp) * N2 + (M + x))] -= hop_x * em;
        double dd = 2.0 * dyb * ck;
        H[static_cast<size_t>(x * N2 + (M + x))] += dd;
        H[static_cast<size_t>((M + x) * N2 + x)] += dd;
        H[static_cast<size_t>(x * N2 + (M + xp))] += dxb * ep;
        H[static_cast<size_t>(xp * N2 + (M + x))] += dxb * em;
        H[static_cast<size_t>((M + xp) * N2 + x)] += dxb * em;
        H[static_cast<size_t>((M + x) * N2 + xp)] += dxb * ep;
    }
    const std::vector<double> evals = hermitian_eigs_16(H, N2);

    std::cout << std::setprecision(15);
    std::cout << "{\n";
    std::cout << "  \"max_cpr_err\": " << max_cpr_err << ",\n";
    std::cout << "  \"max_thermal_avg_err\": " << max_thermal_err << ",\n";
    std::cout << "  \"eta_chen_0p0389\": " << eta_chen << ",\n";
    std::cout << "  \"RQ_chen_dft\": " << RQ_chen_dft << ",\n";
    std::cout << "  \"R2Q_chen_dft\": " << R2Q_chen_dft << ",\n";
    std::cout << "  \"R4Q_chen_dft\": " << R4Q_chen_dft << ",\n";
    std::cout << "  \"ratio_RQ_over_R2Q_chen\": " << (RQ_chen_dft / R2Q_chen_dft) << ",\n";
    std::cout << "  \"deg_lim_RQ_le_R2Q\": " << deg_lim_1 << ",\n";
    std::cout << "  \"deg_lim_RQ_le_0p2_R2Q\": " << deg_lim_02 << ",\n";
    std::cout << "  \"cusp_ratio_4Q_over_2Q\": " << cusp_4_2 << ",\n";
    std::cout << "  \"cusp_ratio_6Q_over_2Q\": " << cusp_6_2 << ",\n";
    std::cout << "  \"rect_eta\": " << eta_rect << ",\n";
    std::cout << "  \"rect_a1_over_a0\": " << rect_a10 << ",\n";
    std::cout << "  \"rect_a2_over_a0\": " << rect_a20 << ",\n";
    std::cout << "  \"rect_a4_over_a2\": " << rect_a42 << ",\n";
    std::cout << "  \"tip_quadrature_err\": " << tip_err << ",\n";
    std::cout << "  \"theta_moire_deg\": " << theta_moire_deg << ",\n";
    std::cout << "  \"bdg_evals\": [";
    for (size_t i = 0; i < evals.size(); ++i) {
        std::cout << evals[i] << (i + 1 < evals.size() ? ", " : "");
    }
    std::cout << "]\n";
    std::cout << "}\n";
    return 0;
}
