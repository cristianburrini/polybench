// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Shared OpenMP chunk granularity for apples-to-apples multi-threaded market
// comparisons across polypp, Eigen3, GSL, and Yuksel cyPolynomial adapters.

#pragma once

#include <cstddef>

namespace polypp_market {

// Uniform minimum chunk size (multiple of 4 SIMD FP64 lanes) so every solver
// receives identical thread utilization on both small (N=128..256) and large batches.
inline constexpr std::size_t kMarketOmpChunk = 16;

} // namespace polypp_market
