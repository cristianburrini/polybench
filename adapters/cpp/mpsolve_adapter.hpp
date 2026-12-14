// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Isolated translation unit wrapper for MPSolve (libmps) so <mps/mps.h>'s
// internal mpc_t / isnan / isinf macros never collide with GNU MPC / Boost.

#ifndef POLYPP_BENCH_MPSOLVE_ADAPTER_HPP
#define POLYPP_BENCH_MPSOLVE_ADAPTER_HPP

#include <complex>
#include <cstdint>
#include <vector>

namespace bench {

enum class MpsGoal {
    Approximate = 0,
    Isolate = 1,
};

bool mpsolve_is_available() noexcept;

// out_status (optional): 0=UNCERTIFIED, 1=ISOLATED, 2=CLUSTER
void solve_mpsolve_real_one(const double* c_asc,
                            int deg,
                            MpsGoal goal,
                            int prec_bits,
                            int n_threads,
                            std::vector<std::complex<double>>& out,
                            std::vector<double>* out_radii = nullptr,
                            bool exact_rational = false,
                            std::vector<std::uint8_t>* out_status = nullptr);

void solve_mpsolve_cmplx_one(const std::complex<double>* c_asc,
                             int deg,
                             MpsGoal goal,
                             int prec_bits,
                             int n_threads,
                             std::vector<std::complex<double>>& out);

} // namespace bench

#endif // POLYPP_BENCH_MPSOLVE_ADAPTER_HPP
