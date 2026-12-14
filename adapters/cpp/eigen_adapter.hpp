// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping Eigen3 (Eigen::PolynomialSolver for real
// polynomials and Eigen::ComplexEigenSolver companion matrix for complex polynomials).
// Layout-neutral: all SoA->AoS packing and VectorXd allocation occur outside the timer in prepare().

#pragma once

#include <polybench/polybench.hpp>
#include "market_omp_config.hpp"

#ifdef POLYPP_BENCH_HAS_EIGEN
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/Polynomials>
#endif

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

namespace polypp_market {

#ifdef POLYPP_BENCH_HAS_EIGEN

class EigenMarketAdapter : public polybench::ISolverAdapter {
public:
    explicit EigenMarketAdapter(bool use_omp = false) : use_omp_(use_omp) {}

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        m.name = use_omp_ ? "eigen3-omp" : "eigen3-1t";
        m.version = std::to_string(EIGEN_WORLD_VERSION) + "." +
                    std::to_string(EIGEN_MAJOR_VERSION) + "." +
                    std::to_string(EIGEN_MINOR_VERSION);
        m.isa = "eigen-qr";
        int thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) thr = omp_get_max_threads();
#endif
        m.threads = thr;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = polybench::CAP_COMPLEX_COEFFS;
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        real_polys_.clear();
        cmplx_polys_.clear();
        if (req.degree > 0) {
            const int D = req.degree;
            const std::size_t N = req.num_polys;
            if (req.is_complex) {
                auto fv = req.flat_view<std::complex<double>>();
                cmplx_polys_.resize(N, std::vector<std::complex<double>>(static_cast<std::size_t>(D) + 1));
                for (std::size_t j = 0; j < N; ++j) {
                    for (int k = 0; k <= D; ++k) {
                        cmplx_polys_[j][static_cast<std::size_t>(k)] = fv.row(k)[j];
                    }
                }
            } else {
                auto fv = req.flat_view<double>();
                real_polys_.resize(N, Eigen::VectorXd(D + 1));
                for (std::size_t j = 0; j < N; ++j) {
                    for (int k = 0; k <= D; ++k) {
                        real_polys_[j][k] = fv.row(k)[j];
                    }
                }
            }
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        const std::size_t N = req.num_polys;
        if (req.degree > 0) {
            const int D = req.degree;
            if (req.is_complex) {
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                if (use_omp_) {
#pragma omp parallel for schedule(dynamic, kMarketOmpChunk)
                    for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                        const auto idx = static_cast<std::size_t>(j);
                        solve_cmplx_one(cmplx_polys_[idx].data(), D, resp.poly_roots(idx));
                    }
                    return polybench::SolveStatus::OK;
                }
#endif
                for (std::size_t j = 0; j < N; ++j) {
                    solve_cmplx_one(cmplx_polys_[j].data(), D, resp.poly_roots(j));
                }
            } else {
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
                if (use_omp_) {
#pragma omp parallel for schedule(dynamic, kMarketOmpChunk)
                    for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                        const auto idx = static_cast<std::size_t>(j);
                        solve_real_one(real_polys_[idx], D, resp.poly_roots(idx));
                    }
                    return polybench::SolveStatus::OK;
                }
#endif
                for (std::size_t j = 0; j < N; ++j) {
                    solve_real_one(real_polys_[j], D, resp.poly_roots(j));
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Variable-degree shard
        for (std::size_t m = 0; m < req.num_lanes; ++m) {
            if (req.is_complex) {
                auto lv = req.lane<std::complex<double>>(m);
                for (std::size_t t = 0; t < lv.num_steps; ++t) {
                    solve_cmplx_one(lv.step_coeffs(t), lv.step_degree(t), resp.poly_roots(resp.poly_index(m, t)));
                }
            } else {
                auto lv = req.lane<double>(m);
                for (std::size_t t = 0; t < lv.num_steps; ++t) {
                    const int D = lv.step_degree(t);
                    Eigen::VectorXd c(D + 1);
                    const double* src = lv.step_coeffs(t);
                    for (int k = 0; k <= D; ++k) c[k] = src[k];
                    solve_real_one(c, D, resp.poly_roots(resp.poly_index(m, t)));
                }
            }
        }
        return polybench::SolveStatus::OK;
    }

private:
    static void solve_real_one(const Eigen::VectorXd& c, int D, std::complex<double>* out) {
        if (D <= 0) return;
        if (D == 1) {
            out[0] = (c[1] != 0.0) ? std::complex<double>(-c[0] / c[1], 0.0)
                                   : std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0);
            return;
        }
        Eigen::PolynomialSolver<double, Eigen::Dynamic> solver;
        solver.compute(c);
        const auto& r = solver.roots();
        const int nr = static_cast<int>(r.size());
        for (int k = 0; k < D; ++k) {
            out[k] = (k < nr) ? r[k] : std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0);
        }
    }

    static void solve_cmplx_one(const std::complex<double>* c, int D, std::complex<double>* out) {
        if (D <= 0) return;
        const std::complex<double> lead = c[D];
        if (std::abs(lead) == 0.0) {
            for (int k = 0; k < D; ++k) out[k] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
            return;
        }
        if (D == 1) {
            out[0] = -c[0] / lead;
            return;
        }
        Eigen::MatrixXcd comp = Eigen::MatrixXcd::Zero(D, D);
        for (int k = 1; k < D; ++k) comp(k, k - 1) = std::complex<double>(1.0, 0.0);
        for (int k = 0; k < D; ++k) comp(k, D - 1) = -c[k] / lead;
        Eigen::ComplexEigenSolver<Eigen::MatrixXcd> ces(comp, false);
        const auto& ev = ces.eigenvalues();
        for (int k = 0; k < D; ++k) out[k] = ev[k];
    }

    bool use_omp_;
    std::vector<Eigen::VectorXd> real_polys_;
    std::vector<std::vector<std::complex<double>>> cmplx_polys_;
};

#endif // POLYPP_BENCH_HAS_EIGEN

} // namespace polypp_market
