// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping Cem Yuksel's cyPolynomial.h (MIT License,
// cemyuksel/cyCodeBase) — real-roots-only solver via recursive Rolle-theorem
// derivative bracketing + Newton/bisection.
//
// Layout-neutral: all SoA->AoS packing and hang-guard screening occur outside
// the timer in prepare(). Raw unnormalized coefficients are passed directly to
// cy::PolynomialRoots<N, double> (matching Yuksel's documented API).

#pragma once

#include <polybench/polybench.hpp>
#include "market_omp_config.hpp"

#ifdef POLYPP_BENCH_HAS_YUKSEL
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wtype-limits"
#pragma GCC diagnostic ignored "-Wparentheses"
#endif
#include <cyPolynomial.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace polypp_market {

#ifdef POLYPP_BENCH_HAS_YUKSEL

namespace yuksel_detail {

// cyPolynomial.h FindOpen() doubles delta *= 2 without checking std::isfinite(xr),
// causing an infinite loop on extreme-scale polynomials like TOMS Table 1 Case 22
// (max|c_k / c_D| ~ 1e307). Screen >1e290 in untimed prepare() only to avoid hangs.
inline bool is_non_hanging_scale(const double* c, int D) noexcept {
    const double lead = std::abs(c[D]);
    if (!std::isfinite(lead) || lead == 0.0) return false;
    for (int k = 0; k < D; ++k) {
        const double ak = std::abs(c[k]);
        if (!std::isfinite(ak) || (ak / lead) > 1e290) return false;
    }
    return true;
}

inline int solve_dispatch(int D, const double* c_asc, double* roots_out, double x_err) noexcept {
    switch (D) {
        case 1:  return cy::PolynomialRoots<1, double>(roots_out, c_asc, x_err);
        case 2:  return cy::PolynomialRoots<2, double>(roots_out, c_asc, x_err);
        case 3:  return cy::PolynomialRoots<3, double>(roots_out, c_asc, x_err);
        case 4:  return cy::PolynomialRoots<4, double>(roots_out, c_asc, x_err);
        case 5:  return cy::PolynomialRoots<5, double>(roots_out, c_asc, x_err);
        case 6:  return cy::PolynomialRoots<6, double>(roots_out, c_asc, x_err);
        case 7:  return cy::PolynomialRoots<7, double>(roots_out, c_asc, x_err);
        case 8:  return cy::PolynomialRoots<8, double>(roots_out, c_asc, x_err);
        case 9:  return cy::PolynomialRoots<9, double>(roots_out, c_asc, x_err);
        case 10: return cy::PolynomialRoots<10, double>(roots_out, c_asc, x_err);
        case 12: return cy::PolynomialRoots<12, double>(roots_out, c_asc, x_err);
        case 16: return cy::PolynomialRoots<16, double>(roots_out, c_asc, x_err);
        case 20: return cy::PolynomialRoots<20, double>(roots_out, c_asc, x_err);
        default: return -2; // unsupported degree
    }
}

template <typename T>
inline int solve_interval_dispatch(int D, const T* c_asc, T tmin, T tmax, T* roots_out, T x_err) noexcept {
    switch (D) {
        case 1: {
            if (c_asc[1] == T(0)) return 0;
            T r = -c_asc[0] / c_asc[1];
            if (r >= tmin && r <= tmax) { roots_out[0] = r; return 1; }
            return 0;
        }
        case 2:  return cy::PolynomialRoots<2, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 3:  return cy::PolynomialRoots<3, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 4:  return cy::PolynomialRoots<4, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 5:  return cy::PolynomialRoots<5, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 6:  return cy::PolynomialRoots<6, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 7:  return cy::PolynomialRoots<7, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 8:  return cy::PolynomialRoots<8, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 9:  return cy::PolynomialRoots<9, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 10: return cy::PolynomialRoots<10, T>(roots_out, c_asc, tmin, tmax, x_err);
        case 12: return cy::PolynomialRoots<12, T>(roots_out, c_asc, tmin, tmax, x_err);
        default: return -2;
    }
}

template <typename T>
inline bool solve_first_root_dispatch(int D, const T* c_asc, T tmin, T tmax, T& root_out, T x_err) noexcept {
    switch (D) {
        case 1: {
            if (c_asc[1] == T(0)) return false;
            T r = -c_asc[0] / c_asc[1];
            if (r >= tmin && r <= tmax) { root_out = r; return true; }
            return false;
        }
        case 2:  return cy::PolynomialFirstRoot<2, T>(root_out, c_asc, tmin, tmax, x_err);
        case 3:  return cy::PolynomialFirstRoot<3, T>(root_out, c_asc, tmin, tmax, x_err);
        case 4:  return cy::PolynomialFirstRoot<4, T>(root_out, c_asc, tmin, tmax, x_err);
        case 5:  return cy::PolynomialFirstRoot<5, T>(root_out, c_asc, tmin, tmax, x_err);
        case 6:  return cy::PolynomialFirstRoot<6, T>(root_out, c_asc, tmin, tmax, x_err);
        case 7:  return cy::PolynomialFirstRoot<7, T>(root_out, c_asc, tmin, tmax, x_err);
        case 8:  return cy::PolynomialFirstRoot<8, T>(root_out, c_asc, tmin, tmax, x_err);
        case 9:  return cy::PolynomialFirstRoot<9, T>(root_out, c_asc, tmin, tmax, x_err);
        case 10: return cy::PolynomialFirstRoot<10, T>(root_out, c_asc, tmin, tmax, x_err);
        case 12: return cy::PolynomialFirstRoot<12, T>(root_out, c_asc, tmin, tmax, x_err);
        default: return false;
    }
}

inline bool degree_supported(int D) noexcept {
    switch (D) {
        case 1: case 2: case 3: case 4: case 5: case 6: case 7:
        case 8: case 9: case 10: case 12: case 16: case 20:
            return true;
        default:
            return false;
    }
}

} // namespace yuksel_detail

class YukselMarketAdapter : public polybench::ISolverAdapter {
public:
    YukselMarketAdapter(bool use_omp = false, double x_error = 1e-12, const std::string& tag = "f64")
        : use_omp_(use_omp), x_error_(x_error), tag_(tag) {}

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        m.name = "yuksel-cyPoly-" + tag_ + (use_omp_ ? "-omp" : "-1t");
        m.version = "2022";
        m.isa = "cy-rolle-newton";
        int thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) thr = omp_get_max_threads();
#endif
        m.threads = thr;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = polybench::CAP_REAL_ONLY;
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        aos_coeffs_.clear();
        safe_mask_.clear();
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) return;

        const int D = req.degree;
        const std::size_t stride = static_cast<std::size_t>(D) + 1;
        const std::size_t N = req.num_polys;
        auto fv = req.flat_view<double>();
        aos_coeffs_.resize(N * stride);
        safe_mask_.resize(N, 0);
        for (std::size_t j = 0; j < N; ++j) {
            double* dst = &aos_coeffs_[j * stride];
            for (int k = 0; k <= D; ++k) dst[k] = fv.row(k)[j];
            safe_mask_[j] = yuksel_detail::is_non_hanging_scale(dst, D) ? 1 : 0;
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) {
            return polybench::SolveStatus::UNSUPPORTED;
        }
        const int D = req.degree;
        const std::size_t Du = static_cast<std::size_t>(D);
        const std::size_t stride = Du + 1;
        const std::size_t N = req.num_polys;

        resp.has_nreal = true;
        resp.nreal.assign(N, 0);

        auto solve_idx = [&](std::size_t j) {
            auto* dst = resp.poly_roots(j);
            if (!safe_mask_[j]) {
                resp.nreal[j] = 0;
                for (std::size_t k = 0; k < Du; ++k) {
                    dst[k] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
                }
                return;
            }
            double r[20] = {};
            int nr = yuksel_detail::solve_dispatch(D, &aos_coeffs_[j * stride], r, x_error_);
            nr = std::clamp(nr, 0, D);
            resp.nreal[j] = nr;
            for (int k = 0; k < nr; ++k) dst[static_cast<std::size_t>(k)] = {r[k], 0.0};
            for (std::size_t k = static_cast<std::size_t>(nr); k < Du; ++k) dst[k] = {0.0, 0.0};
        };

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) {
#pragma omp parallel for schedule(dynamic, kMarketOmpChunk)
            for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                solve_idx(static_cast<std::size_t>(j));
            }
            return polybench::SolveStatus::OK;
        }
#endif
        for (std::size_t j = 0; j < N; ++j) solve_idx(j);
        return polybench::SolveStatus::OK;
    }

private:
    bool use_omp_;
    double x_error_;
    std::string tag_;
    std::vector<double> aos_coeffs_;
    std::vector<std::uint8_t> safe_mask_;
};

// Bounded [t_min, t_max] interval all-real-roots adapter wrapping cy::PolynomialRoots<D, T>(r, c, tmin, tmax, xErr)
template <typename T>
class YukselIntervalAdapter : public polybench::ISolverAdapter {
public:
    YukselIntervalAdapter(bool use_omp = false, T x_error = cy::PolynomialDefaultError<T>(), const std::string& tag = "default")
        : use_omp_(use_omp), x_error_(x_error), tag_(tag) {}

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        const std::string ptag = std::is_same_v<T, float> ? "f32" : "f64";
        m.name = "yuksel-interval-" + ptag + "-" + tag_ + (use_omp_ ? "-omp" : "-1t");
        m.version = "2022";
        m.isa = "cy-rolle-newton";
        int thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) thr = omp_get_max_threads();
#endif
        m.threads = thr;
        m.coeff_type = std::is_same_v<T, float> ? polybench::NumericType::FP32 : polybench::NumericType::FP64;
        m.precision_bits = std::is_same_v<T, float> ? 24 : 53;
        m.caps = polybench::CAP_REAL_ONLY | polybench::CAP_INTERVAL;
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        aos_coeffs_.clear();
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) return;
        const int D = req.degree;
        const std::size_t stride = static_cast<std::size_t>(D) + 1;
        const std::size_t N = req.num_polys;
        auto fv = req.flat_view<T>();
        aos_coeffs_.resize(N * stride);
        for (std::size_t j = 0; j < N; ++j) {
            T* dst = &aos_coeffs_[j * stride];
            for (int k = 0; k <= D; ++k) dst[k] = fv.row(k)[j];
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) {
            return polybench::SolveStatus::UNSUPPORTED;
        }
        const int D = req.degree;
        const std::size_t Du = static_cast<std::size_t>(D);
        const std::size_t stride = Du + 1;
        const std::size_t N = req.num_polys;
        const T tmin = static_cast<T>(req.options.interval_min);
        const T tmax = static_cast<T>(req.options.interval_max);

        resp.has_nreal = true;
        resp.has_interval_roots = true;
        resp.nreal.assign(N, 0);

        auto solve_idx = [&](std::size_t j) {
            T r[20] = {};
            int nr = yuksel_detail::solve_interval_dispatch<T>(D, &aos_coeffs_[j * stride], tmin, tmax, r, x_error_);
            nr = std::clamp(nr, 0, D);
            resp.nreal[j] = nr;
            auto* dst = resp.poly_roots(j);
            for (int k = 0; k < nr; ++k) dst[static_cast<std::size_t>(k)] = {static_cast<double>(r[k]), 0.0};
            for (std::size_t k = static_cast<std::size_t>(nr); k < Du; ++k) dst[k] = {0.0, 0.0};
        };

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) {
#pragma omp parallel for schedule(dynamic, kMarketOmpChunk)
            for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                solve_idx(static_cast<std::size_t>(j));
            }
            return polybench::SolveStatus::OK;
        }
#endif
        for (std::size_t j = 0; j < N; ++j) solve_idx(j);
        return polybench::SolveStatus::OK;
    }

private:
    bool use_omp_;
    T x_error_;
    std::string tag_;
    std::vector<T> aos_coeffs_;
};

// Nearest-hit [t_min, t_max] first-root adapter wrapping cy::PolynomialFirstRoot<D, T>(root, c, tmin, tmax, xErr)
template <typename T>
class YukselFirstRootAdapter : public polybench::ISolverAdapter {
public:
    YukselFirstRootAdapter(bool use_omp = false, T x_error = cy::PolynomialDefaultError<T>(), const std::string& tag = "default")
        : use_omp_(use_omp), x_error_(x_error), tag_(tag) {}

    polybench::SolverMetadata metadata() const override {
        polybench::SolverMetadata m;
        const std::string ptag = std::is_same_v<T, float> ? "f32" : "f64";
        m.name = "yuksel-firstroot-" + ptag + "-" + tag_ + (use_omp_ ? "-omp" : "-1t");
        m.version = "2022";
        m.isa = "cy-rolle-newton";
        int thr = 1;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) thr = omp_get_max_threads();
#endif
        m.threads = thr;
        m.coeff_type = std::is_same_v<T, float> ? polybench::NumericType::FP32 : polybench::NumericType::FP64;
        m.precision_bits = std::is_same_v<T, float> ? 24 : 53;
        m.caps = polybench::CAP_REAL_ONLY | polybench::CAP_INTERVAL | polybench::CAP_FIRST_ROOT;
        m.preferred_layout = polybench::LayoutPreference::AoS_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        aos_coeffs_.clear();
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) return;
        const int D = req.degree;
        const std::size_t stride = static_cast<std::size_t>(D) + 1;
        const std::size_t N = req.num_polys;
        auto fv = req.flat_view<T>();
        aos_coeffs_.resize(N * stride);
        for (std::size_t j = 0; j < N; ++j) {
            T* dst = &aos_coeffs_[j * stride];
            for (int k = 0; k <= D; ++k) dst[k] = fv.row(k)[j];
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.is_complex || req.degree <= 0 || !yuksel_detail::degree_supported(req.degree)) {
            return polybench::SolveStatus::UNSUPPORTED;
        }
        const int D = req.degree;
        const std::size_t stride = static_cast<std::size_t>(D) + 1;
        const std::size_t N = req.num_polys;
        const T tmin = static_cast<T>(req.options.interval_min);
        const T tmax = static_cast<T>(req.options.interval_max);

        resp.has_first_root = true;

        auto solve_idx = [&](std::size_t j) {
            T root = T(0);
            const bool hit = yuksel_detail::solve_first_root_dispatch<T>(D, &aos_coeffs_[j * stride], tmin, tmax, root, x_error_);
            resp.hit_mask[j] = hit ? 1u : 0u;
            resp.first_root[j] = hit ? static_cast<double>(root) : std::numeric_limits<double>::quiet_NaN();
        };

#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
        if (use_omp_) {
#pragma omp parallel for schedule(dynamic, kMarketOmpChunk)
            for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                solve_idx(static_cast<std::size_t>(j));
            }
            return polybench::SolveStatus::OK;
        }
#endif
        for (std::size_t j = 0; j < N; ++j) solve_idx(j);
        return polybench::SolveStatus::OK;
    }

private:
    bool use_omp_;
    T x_error_;
    std::string tag_;
    std::vector<T> aos_coeffs_;
};

#endif // POLYPP_BENCH_HAS_YUKSEL

} // namespace polypp_market
