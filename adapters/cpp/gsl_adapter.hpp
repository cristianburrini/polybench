// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping GNU Scientific Library (gsl_poly_complex_solve).
// Layout- & allocation-neutral: all SoA->AoS packing and per-thread GSL workspace
// allocations occur outside the timer in prepare().

#pragma once

#include <polybench/polybench.hpp>
#include "market_omp_config.hpp"

#ifdef POLYPP_BENCH_HAS_GSL
#include <gsl/gsl_errno.h>
#include <gsl/gsl_poly.h>
#include <gsl/gsl_version.h>
#endif

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include <complex>
#include <limits>
#include <string>
#include <vector>

namespace polypp_market {

#ifdef POLYPP_BENCH_HAS_GSL

class GslMarketAdapter : public polybench::ISolverAdapter {
public:
    explicit GslMarketAdapter(bool use_omp = false) : use_omp_(use_omp) {}

    ~GslMarketAdapter() override { free_workspaces(); }

    GslMarketAdapter(const GslMarketAdapter&) = delete;
    GslMarketAdapter& operator=(const GslMarketAdapter&) = delete;

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        m.name = use_omp_ ? "gsl-omp" : "gsl-1t";
        m.version = GSL_VERSION;
        m.isa = "gsl-qr";
        int thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) thr = omp_get_max_threads();
#endif
        m.threads = thr;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = 0; // real coefficients only
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        free_workspaces();
        aos_coeffs_.clear();
        z_pool_.clear();
        if (req.is_complex || req.degree <= 0) return;

        const int D = req.degree;
        const std::size_t stride = static_cast<std::size_t>(D) + 1;
        const std::size_t N = req.num_polys;
        auto fv = req.flat_view<double>();
        aos_coeffs_.resize(N * stride);
        for (std::size_t j = 0; j < N; ++j) {
            double* dst = &aos_coeffs_[j * stride];
            for (int k = 0; k <= D; ++k) dst[k] = fv.row(k)[j];
        }

        int n_thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) n_thr = omp_get_max_threads();
#endif
        ws_pool_.resize(static_cast<std::size_t>(n_thr), nullptr);
        z_pool_.resize(static_cast<std::size_t>(n_thr), std::vector<double>(2 * static_cast<std::size_t>(D)));
        if (D >= 2) {
            for (int t = 0; t < n_thr; ++t) {
                ws_pool_[static_cast<std::size_t>(t)] = gsl_poly_complex_workspace_alloc(stride);
            }
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.is_complex) return polybench::SolveStatus::UNSUPPORTED;
        gsl_error_handler_t* prev_handler = gsl_set_error_handler_off();

        const std::size_t N = req.num_polys;
        if (req.degree > 0) {
            const int D = req.degree;
            const std::size_t stride = static_cast<std::size_t>(D) + 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
            if (use_omp_) {
#pragma omp parallel
                {
                    const auto tid = static_cast<std::size_t>(omp_get_thread_num());
                    gsl_poly_complex_workspace* ws = ws_pool_[tid];
                    double* z = z_pool_[tid].data();
#pragma omp for schedule(dynamic, kMarketOmpChunk)
                    for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                        const auto idx = static_cast<std::size_t>(j);
                        solve_one(&aos_coeffs_[idx * stride], D, ws, z, resp.poly_roots(idx));
                    }
                }
                gsl_set_error_handler(prev_handler);
                return polybench::SolveStatus::OK;
            }
#endif
            gsl_poly_complex_workspace* ws = ws_pool_[0];
            double* z = z_pool_[0].data();
            for (std::size_t j = 0; j < N; ++j) {
                solve_one(&aos_coeffs_[j * stride], D, ws, z, resp.poly_roots(j));
            }
            gsl_set_error_handler(prev_handler);
            return polybench::SolveStatus::OK;
        }

        // Variable-degree shard
        for (std::size_t m = 0; m < req.num_lanes; ++m) {
            auto lv = req.lane<double>(m);
            for (std::size_t t = 0; t < lv.num_steps; ++t) {
                const int D = lv.step_degree(t);
                gsl_poly_complex_workspace* ws = (D >= 2) ? gsl_poly_complex_workspace_alloc(static_cast<size_t>(D + 1)) : nullptr;
                std::vector<double> z(2 * static_cast<std::size_t>(D));
                solve_one(lv.step_coeffs(t), D, ws, z.data(), resp.poly_roots(resp.poly_index(m, t)));
                if (ws) gsl_poly_complex_workspace_free(ws);
            }
        }
        gsl_set_error_handler(prev_handler);
        return polybench::SolveStatus::OK;
    }

private:
    void free_workspaces() {
        for (auto* ws : ws_pool_) {
            if (ws) gsl_poly_complex_workspace_free(ws);
        }
        ws_pool_.clear();
    }

    static void solve_one(const double* c, int D, gsl_poly_complex_workspace* ws,
                          double* z, std::complex<double>* out) {
        if (D <= 0) return;
        if (D == 1) {
            out[0] = (c[1] != 0.0) ? std::complex<double>(-c[0] / c[1], 0.0)
                                   : std::complex<double>(std::numeric_limits<double>::quiet_NaN(), 0.0);
            return;
        }
        const int rc = gsl_poly_complex_solve(c, static_cast<size_t>(D + 1), ws, z);
        if (rc != GSL_SUCCESS) {
            for (int k = 0; k < D; ++k) out[k] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
            return;
        }
        for (int k = 0; k < D; ++k) {
            out[k] = {z[2 * k], z[2 * k + 1]};
        }
    }

    bool use_omp_;
    std::vector<double> aos_coeffs_;
    std::vector<gsl_poly_complex_workspace*> ws_pool_;
    std::vector<std::vector<double>> z_pool_;
};

#endif // POLYPP_BENCH_HAS_GSL

} // namespace polypp_market
