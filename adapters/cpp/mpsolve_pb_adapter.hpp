// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping MPSolve 3.2 (libmps secular GA, APPROXIMATE & ISOLATE)
// via the isolated translation unit in benchmarks/cpp/mpsolve_adapter.hpp.

#pragma once

#include <polybench/polybench.hpp>
#include "mpsolve_adapter.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace polypp_market {

#ifdef POLYPP_BENCH_HAS_MPSOLVE

class MpsolveMarketAdapter : public polybench::ISolverAdapter {
public:
    MpsolveMarketAdapter(bench::MpsGoal goal, int prec_bits = 53, bool exact_rational = false)
        : goal_(goal), prec_bits_(prec_bits), exact_rational_(exact_rational) {}

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        m.name = (goal_ == bench::MpsGoal::Isolate) ? "mpsolve-isolate-1t" : "mpsolve-approx-1t";
        m.version = "3.2";
        m.isa = "libmps-secular-ga";
        m.threads = 1;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = polybench::CAP_COMPLEX_COEFFS;
        if (goal_ == bench::MpsGoal::Isolate) m.caps |= polybench::CAP_CERTIFIED;
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        const bool want_cert = (goal_ == bench::MpsGoal::Isolate) && !req.is_complex;
        if (want_cert) resp.has_certification = true;

        std::vector<std::complex<double>> roots;
        std::vector<double> radii;
        std::vector<std::uint8_t> statuses;

        if (req.degree > 0) {
            const int D = req.degree;
            const std::size_t N = req.num_polys;
            if (req.is_complex) {
                auto fv = req.flat_view<std::complex<double>>();
                std::vector<std::complex<double>> c(static_cast<std::size_t>(D) + 1);
                for (std::size_t j = 0; j < N; ++j) {
                    for (int k = 0; k <= D; ++k) c[static_cast<std::size_t>(k)] = fv.row(k)[j];
                    bench::solve_mpsolve_cmplx_one(c.data(), D, goal_, prec_bits_, 1, roots);
                    auto* dst = resp.poly_roots(j);
                    for (int k = 0; k < D; ++k) dst[k] = roots[static_cast<std::size_t>(k)];
                }
            } else {
                auto fv = req.flat_view<double>();
                std::vector<double> c(static_cast<std::size_t>(D) + 1);
                for (std::size_t j = 0; j < N; ++j) {
                    for (int k = 0; k <= D; ++k) c[static_cast<std::size_t>(k)] = fv.row(k)[j];
                    bench::solve_mpsolve_real_one(c.data(), D, goal_, prec_bits_, 1,
                                                  roots, want_cert ? &radii : nullptr, exact_rational_,
                                                  want_cert ? &statuses : nullptr);
                    auto* dst = resp.poly_roots(j);
                    const std::size_t r0 = resp.root_offsets[j];
                    for (int k = 0; k < D; ++k) {
                        dst[k] = roots[static_cast<std::size_t>(k)];
                        if (want_cert) {
                            const double rad = radii[static_cast<std::size_t>(k)];
                            const std::uint8_t st = statuses[static_cast<std::size_t>(k)];
                            resp.radii[r0 + static_cast<std::size_t>(k)] = rad;
                            resp.cluster_ids[r0 + static_cast<std::size_t>(k)] =
                                (st == 2) ? static_cast<std::uint16_t>(0) : static_cast<std::uint16_t>(k);
                            resp.root_status[r0 + static_cast<std::size_t>(k)] =
                                (st == 1 && std::isfinite(rad)) ? polybench::RootStatus::ISOLATED :
                                (st == 2 && std::isfinite(rad)) ? polybench::RootStatus::CLUSTER :
                                                                  polybench::RootStatus::UNCERTIFIED;
                        }
                    }
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Variable-degree shard
        for (std::size_t m = 0; m < req.num_lanes; ++m) {
            if (req.is_complex) {
                auto lv = req.lane<std::complex<double>>(m);
                for (std::size_t t = 0; t < lv.num_steps; ++t) {
                    const int D = lv.step_degree(t);
                    bench::solve_mpsolve_cmplx_one(lv.step_coeffs(t), D, goal_, prec_bits_, 1, roots);
                    auto* dst = resp.poly_roots(resp.poly_index(m, t));
                    for (int k = 0; k < D; ++k) dst[k] = roots[static_cast<std::size_t>(k)];
                }
            } else {
                auto lv = req.lane<double>(m);
                for (std::size_t t = 0; t < lv.num_steps; ++t) {
                    const int D = lv.step_degree(t);
                    const std::size_t idx = resp.poly_index(m, t);
                    bench::solve_mpsolve_real_one(lv.step_coeffs(t), D, goal_, prec_bits_, 1,
                                                  roots, want_cert ? &radii : nullptr, exact_rational_,
                                                  want_cert ? &statuses : nullptr);
                    auto* dst = resp.poly_roots(idx);
                    const std::size_t r0 = resp.root_offsets[idx];
                    for (int k = 0; k < D; ++k) {
                        dst[k] = roots[static_cast<std::size_t>(k)];
                        if (want_cert) {
                            const double rad = radii[static_cast<std::size_t>(k)];
                            const std::uint8_t st = statuses[static_cast<std::size_t>(k)];
                            resp.radii[r0 + static_cast<std::size_t>(k)] = rad;
                            resp.cluster_ids[r0 + static_cast<std::size_t>(k)] =
                                (st == 2) ? static_cast<std::uint16_t>(0) : static_cast<std::uint16_t>(k);
                            resp.root_status[r0 + static_cast<std::size_t>(k)] =
                                (st == 1 && std::isfinite(rad)) ? polybench::RootStatus::ISOLATED :
                                (st == 2 && std::isfinite(rad)) ? polybench::RootStatus::CLUSTER :
                                                                  polybench::RootStatus::UNCERTIFIED;
                        }
                    }
                }
            }
        }
        return polybench::SolveStatus::OK;
    }

private:
    bench::MpsGoal goal_;
    int prec_bits_;
    bool exact_rational_;
};

#endif // POLYPP_BENCH_HAS_MPSOLVE

} // namespace polypp_market
