// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping strictly the public polypp C11 Binary SDK
// (<polypp/polypp_capi.h>). Zero private internal headers and zero OpenMP
// dependency: multi-threaded modes partition SoA buffers across a reusable
// C++17 std::thread worker pool using the zero-copy strided C11 ABI.

#pragma once

#include <polybench/polybench.hpp>
#include <polypp/polypp_capi.h>
#include "market_omp_config.hpp"

#include <algorithm>
#include <atomic>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace polypp_market {

namespace detail {

inline int default_mt_threads() noexcept {
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0u ? static_cast<int>(hc) : 1;
}

// Lightweight reusable C++17 worker pool for zero-copy strided SoA dispatch.
// Keeps dispatch overhead in the low-microsecond range for repeated benchmark
// iterations without linking any OpenMP runtime.
class StridedThreadPool {
public:
    static StridedThreadPool& instance() {
        static StridedThreadPool pool;
        return pool;
    }

    int num_threads() const noexcept { return total_threads_; }

    template <typename Fn>
    void parallel_slices(std::size_t n, std::size_t min_chunk, Fn&& fn) {
        if (n == 0) return;
        const std::size_t aligned_min = std::max<std::size_t>(8, ((min_chunk + 7u) / 8u) * 8u);
        const std::size_t max_tasks = (n + aligned_min - 1u) / aligned_min;
        const std::size_t n_tasks = std::min<std::size_t>(
            static_cast<std::size_t>(total_threads_), max_tasks);
        if (n_tasks <= 1u) {
            fn(0u, n);
            return;
        }

        // Compute 8-aligned slice boundaries for bit-exact 1T == NT parity.
        const std::size_t raw_chunk = (n + n_tasks - 1u) / n_tasks;
        const std::size_t chunk = ((raw_chunk + 7u) / 8u) * 8u;
        std::vector<std::pair<std::size_t, std::size_t>> slices;
        slices.reserve(n_tasks);
        for (std::size_t s = 0; s < n; s += chunk) {
            slices.emplace_back(s, std::min(chunk, n - s));
        }
        if (slices.size() <= 1u) {
            fn(0u, n);
            return;
        }

        std::unique_lock<std::mutex> call_lk(call_mtx_);
        std::function<void(std::size_t, std::size_t)> task_fn =
            [&fn](std::size_t s, std::size_t c) { fn(s, c); };
        const std::size_t worker_tasks = slices.size() - 1u;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            current_fn_ = &task_fn;
            current_slices_ = &slices;
            active_workers_ = worker_tasks;
            pending_.store(worker_tasks, std::memory_order_release);
            ++generation_;
        }
        cv_.notify_all();

        // Calling thread executes slice 0 directly.
        fn(slices[0].first, slices[0].second);

        // Wait for worker slices 1..worker_tasks to complete.
        std::unique_lock<std::mutex> lk(mtx_);
        done_cv_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0u; });
        current_fn_ = nullptr;
        current_slices_ = nullptr;
    }

private:
    StridedThreadPool() {
        total_threads_ = default_mt_threads();
        const int workers = std::max(0, total_threads_ - 1);
        threads_.reserve(static_cast<std::size_t>(workers));
        for (int i = 0; i < workers; ++i) {
            threads_.emplace_back([this, i]() { worker_loop(static_cast<std::size_t>(i)); });
        }
    }

    ~StridedThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
    }

    void worker_loop(std::size_t worker_idx) {
        std::uint64_t seen_gen = 0;
        for (;;) {
            std::function<void(std::size_t, std::size_t)>* fn_ptr = nullptr;
            std::pair<std::size_t, std::size_t> slice{0, 0};
            bool has_work = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this, seen_gen]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                if (worker_idx < active_workers_ && current_fn_ && current_slices_) {
                    fn_ptr = current_fn_;
                    slice = (*current_slices_)[worker_idx + 1u];
                    has_work = true;
                }
            }
            if (has_work) {
                (*fn_ptr)(slice.first, slice.second);
                if (pending_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    int total_threads_ = 1;
    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_ = false;
    std::uint64_t generation_ = 0;
    std::size_t active_workers_ = 0;
    std::atomic<std::size_t> pending_{0};
    std::function<void(std::size_t, std::size_t)>* current_fn_ = nullptr;
    const std::vector<std::pair<std::size_t, std::size_t>>* current_slices_ = nullptr;
    std::vector<std::thread> threads_;
};

template <typename Fn>
inline void dispatch_slices(std::size_t n, bool use_mt, Fn&& fn) {
    if (!use_mt || n <= kMarketOmpChunk) {
        fn(0u, n);
        return;
    }
    StridedThreadPool::instance().parallel_slices(n, kMarketOmpChunk, std::forward<Fn>(fn));
}

} // namespace detail

inline polybench::RootStatus map_sdk_status(std::uint8_t st) {
    if (st == POLYPP_ROOT_CERTIFIED || st == POLYPP_ROOT_ISOLATED) return polybench::RootStatus::ISOLATED;
    if (st == POLYPP_ROOT_CLUSTERED) return polybench::RootStatus::CLUSTER;
    return polybench::RootStatus::UNCERTIFIED;
}

enum class SdkMode {
    STANDARD,
    CERTIFIED,
    DIAGNOSED
};

class PolyppSdkAdapter : public polybench::ISolverAdapter {
public:
    PolyppSdkAdapter(int isa_id = POLYPP_ISA_AUTO,
                     int precision_bits = 53,
                     SdkMode mode = SdkMode::STANDARD,
                     bool use_mt = false)
        : isa_id_(isa_id), precision_bits_(precision_bits), mode_(mode), use_mt_(use_mt) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;

        int eff_isa = (isa_id_ == POLYPP_ISA_AUTO) ? polypp_get_active_isa() : isa_id_;
        const char* isa_nm = polypp_isa_name(eff_isa);
        const char* mode_tag = (mode_ == SdkMode::CERTIFIED) ? "certified-" :
                               (mode_ == SdkMode::DIAGNOSED) ? "diagnosed-" : "";
        const char* prec_tag = (precision_bits_ <= 24) ? "f32" : "f64";
        const int n_thr = use_mt_ ? detail::default_mt_threads() : 1;
        const char* thr_tag = (use_mt_ && n_thr > 1) ? "-mt" : "-1t";

        polybench::SolverMetadata m;
        m.name = std::string("polypp-") + mode_tag + prec_tag + thr_tag;
        if (isa_id_ != POLYPP_ISA_AUTO && isa_nm) {
            m.name += std::string("-") + isa_nm;
        }
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = n_thr;
        m.coeff_type = (precision_bits_ <= 24) ? polybench::NumericType::FP32 : polybench::NumericType::FP64;
        m.precision_bits = precision_bits_;
        m.caps = polybench::CAP_COMPLEX_COEFFS | polybench::CAP_WARM_STATE;
        if (mode_ == SdkMode::CERTIFIED || mode_ == SdkMode::DIAGNOSED) m.caps |= polybench::CAP_CERTIFIED;
        if (mode_ == SdkMode::DIAGNOSED) m.caps |= polybench::CAP_DIAGNOSED;
        m.preferred_layout = polybench::LayoutPreference::SoA_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        if (req.degree <= 0) return;
        const std::size_t Du = static_cast<std::size_t>(req.degree);
        const std::size_t N = req.num_polys;
        const std::size_t L = req.num_lanes;
        if (precision_bits_ <= 24) {
            re_f32_.resize(Du * N);
            im_f32_.resize(Du * N);
            if (req.is_complex) {
                auto fv = req.flat_view<std::complex<float>>();
                cr_f32_.resize((Du + 1) * N);
                ci_f32_.resize((Du + 1) * N);
                for (std::size_t k = 0; k <= Du; ++k) {
                    const auto* row = fv.row(static_cast<int>(k));
                    for (std::size_t j = 0; j < N; ++j) {
                        cr_f32_[k * N + j] = row[j].real();
                        ci_f32_[k * N + j] = row[j].imag();
                    }
                }
            }
            return;
        }
        re_.resize(Du * std::max(N, L));
        im_.resize(Du * std::max(N, L));
        if (req.is_complex) {
            if (req.uniform_steps > 1 && mode_ == SdkMode::STANDARD) {
                step_cr_.resize((Du + 1) * L);
                step_ci_.resize((Du + 1) * L);
            } else {
                auto fv = req.flat_view<std::complex<double>>();
                cr_.resize((Du + 1) * N);
                ci_.resize((Du + 1) * N);
                for (std::size_t k = 0; k <= Du; ++k) {
                    const auto* row = fv.row(static_cast<int>(k));
                    for (std::size_t j = 0; j < N; ++j) {
                        cr_[k * N + j] = row[j].real();
                        ci_[k * N + j] = row[j].imag();
                    }
                }
            }
        }
        if (mode_ == SdkMode::CERTIFIED || mode_ == SdkMode::DIAGNOSED) {
            rad_.resize(Du * N);
            cid_.resize(Du * N);
            st_.resize(Du * N);
        }
        if (mode_ == SdkMode::DIAGNOSED) {
            cond_.resize(Du * N);
            berr_.resize(Du * N);
            eff_deg_.resize(N);
            lane_st_.resize(N);
        }
        if (req.uniform_steps > 1 && mode_ == SdkMode::STANDARD) {
            hre_.resize(Du * L);
            him_.resize(Du * L);
            hvalid_.resize(L);
            hits_.resize(L);
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (isa_id_ != POLYPP_ISA_AUTO) {
            if (polypp_set_active_isa(isa_id_) != 0) return polybench::SolveStatus::UNSUPPORTED;
        } else {
            polypp_set_active_isa(POLYPP_ISA_AUTO);
        }

        // Variable-degree stress/industry shards (Wilkinson, Mignotte, TOMS 493, MPSolve pol_tests, clusters)
        if (req.degree <= 0) {
            if (precision_bits_ < 53) return polybench::SolveStatus::UNSUPPORTED;
            if (mode_ == SdkMode::CERTIFIED || mode_ == SdkMode::DIAGNOSED) {
                resp.has_certification = true;
                if (mode_ == SdkMode::DIAGNOSED) resp.has_diagnostics = true;
            }
            for (std::size_t m = 0; m < req.num_lanes; ++m) {
                if (req.is_complex) {
                    auto lv = req.lane<std::complex<double>>(m);
                    for (std::size_t t = 0; t < lv.num_steps; ++t) {
                        const int D = lv.step_degree(t);
                        const std::size_t Du = static_cast<std::size_t>(D);
                        std::vector<double> cr(Du + 1), ci(Du + 1);
                        const auto* c = lv.step_coeffs(t);
                        for (std::size_t k = 0; k <= Du; ++k) { cr[k] = c[k].real(); ci[k] = c[k].imag(); }
                        solve_var_one(D, true, cr.data(), ci.data(), req, resp, resp.poly_index(m, t));
                    }
                } else {
                    auto lv = req.lane<double>(m);
                    for (std::size_t t = 0; t < lv.num_steps; ++t) {
                        const int D = lv.step_degree(t);
                        solve_var_one(D, false, lv.step_coeffs(t), nullptr, req, resp, resp.poly_index(m, t));
                    }
                }
            }
            return polybench::SolveStatus::OK;
        }

        const int D = req.degree;
        const std::size_t Du = static_cast<std::size_t>(D);
        const std::size_t N = req.num_polys;

        // FP32 path
        if (precision_bits_ <= 24) {
            if (mode_ != SdkMode::STANDARD) return polybench::SolveStatus::UNSUPPORTED;
            if (req.is_complex) {
                detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                    polypp_solve_batch_cmplx_float_strided(
                        D, c, cr_f32_.data() + s, ci_f32_.data() + s,
                        re_f32_.data() + s, im_f32_.data() + s, N);
                });
            } else {
                auto fv = req.flat_view<float>();
                detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                    polypp_solve_batch_float_strided(
                        D, c, fv.data + s, re_f32_.data() + s, im_f32_.data() + s, N);
                });
            }
            for (std::size_t j = 0; j < N; ++j) {
                auto* dst = resp.poly_roots(j);
                for (std::size_t r = 0; r < Du; ++r) {
                    dst[r] = {static_cast<double>(re_f32_[r * N + j]), static_cast<double>(im_f32_[r * N + j])};
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Diagnosed DD-106 path
        if (mode_ == SdkMode::DIAGNOSED) {
            std::atomic<std::size_t> total_escalated{0};
            if (req.is_complex) {
                detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                    polypp_options_t opts;
                    polypp_options_init(&opts);
                    opts.rel_tol = req.options.rel_tol;
                    opts.abs_tol = req.options.abs_tol;
                    opts.row_stride = N;

                    polypp_diagnostics_t diag;
                    polypp_diagnostics_init(&diag);
                    diag.radii_soa = rad_.data() + s;
                    diag.cond_soa = cond_.data() + s;
                    diag.berr_soa = berr_.data() + s;
                    diag.cluster_ids_soa = cid_.data() + s;
                    diag.root_status_soa = st_.data() + s;
                    diag.effective_degree = eff_deg_.data() + s;
                    diag.lane_status = lane_st_.data() + s;

                    polypp_solve_batch_diagnosed_cmplx_double(
                        D, c, cr_.data() + s, ci_.data() + s,
                        re_.data() + s, im_.data() + s, &opts, &diag);
                    total_escalated.fetch_add(diag.escalated_count, std::memory_order_relaxed);
                });
            } else {
                auto fv = req.flat_view<double>();
                detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                    polypp_options_t opts;
                    polypp_options_init(&opts);
                    opts.rel_tol = req.options.rel_tol;
                    opts.abs_tol = req.options.abs_tol;
                    opts.row_stride = N;

                    polypp_diagnostics_t diag;
                    polypp_diagnostics_init(&diag);
                    diag.radii_soa = rad_.data() + s;
                    diag.cond_soa = cond_.data() + s;
                    diag.berr_soa = berr_.data() + s;
                    diag.cluster_ids_soa = cid_.data() + s;
                    diag.root_status_soa = st_.data() + s;
                    diag.effective_degree = eff_deg_.data() + s;
                    diag.lane_status = lane_st_.data() + s;

                    polypp_solve_batch_diagnosed_double(
                        D, c, fv.data + s, re_.data() + s, im_.data() + s, &opts, &diag);
                    total_escalated.fetch_add(diag.escalated_count, std::memory_order_relaxed);
                });
            }
            resp.set_flat_roots_soa(re_.data(), im_.data());
            resp.has_certification = true;
            resp.has_diagnostics = true;
            resp.has_dd_escalated = true;
            resp.dd_escalated_polys = total_escalated.load(std::memory_order_relaxed);
            for (std::size_t j = 0; j < N; ++j) {
                const std::size_t r0 = resp.root_offsets[j];
                for (std::size_t r = 0; r < Du; ++r) {
                    resp.radii[r0 + r] = rad_[r * N + j];
                    resp.cond[r0 + r] = cond_[r * N + j];
                    resp.berr[r0 + r] = berr_[r * N + j];
                    resp.cluster_ids[r0 + r] = static_cast<std::uint16_t>(cid_[r * N + j]);
                    resp.root_status[r0 + r] = map_sdk_status(st_[r * N + j]);
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Certified DD-106 path
        if (mode_ == SdkMode::CERTIFIED) {
            std::atomic<std::size_t> esc{0};
            if (req.is_complex) {
                detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                    const std::size_t local = polypp_solve_batch_certified_cmplx_double_strided(
                        D, c, cr_.data() + s, ci_.data() + s, re_.data() + s, im_.data() + s,
                        rad_.data() + s, cid_.data() + s, st_.data() + s,
                        req.options.rel_tol, req.options.abs_tol, 1, N);
                    esc.fetch_add(local, std::memory_order_relaxed);
                });
            } else {
                auto fv = req.flat_view<double>();
                detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                    const std::size_t local = polypp_solve_batch_certified_double_strided(
                        D, c, fv.data + s, re_.data() + s, im_.data() + s,
                        rad_.data() + s, cid_.data() + s, st_.data() + s,
                        req.options.rel_tol, req.options.abs_tol, 1, N);
                    esc.fetch_add(local, std::memory_order_relaxed);
                });
            }
            resp.set_flat_roots_soa(re_.data(), im_.data());
            resp.has_certification = true;
            resp.has_dd_escalated = true;
            resp.dd_escalated_polys = esc.load(std::memory_order_relaxed);
            for (std::size_t j = 0; j < N; ++j) {
                const std::size_t r0 = resp.root_offsets[j];
                for (std::size_t r = 0; r < Du; ++r) {
                    resp.radii[r0 + r] = rad_[r * N + j];
                    resp.cluster_ids[r0 + r] = static_cast<std::uint16_t>(cid_[r * N + j]);
                    resp.root_status[r0 + r] = map_sdk_status(st_[r * N + j]);
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Warm-start continuation path (real & complex)
        if (req.uniform_steps > 1) {
            const std::size_t L = req.num_lanes;
            std::fill(hvalid_.begin(), hvalid_.end(), static_cast<std::uint8_t>(0));
            for (std::size_t t = 0; t < req.uniform_steps; ++t) {
                if (req.is_complex) {
                    auto sv = req.step_view<std::complex<double>>(t);
                    for (std::size_t k = 0; k <= Du; ++k) {
                        const auto* row = sv.row(static_cast<int>(k));
                        for (std::size_t m = 0; m < L; ++m) {
                            step_cr_[k * L + m] = row[m].real();
                            step_ci_[k * L + m] = row[m].imag();
                        }
                    }
                    if (t == 0) {
                        detail::dispatch_slices(L, use_mt_, [&](std::size_t s, std::size_t c) {
                            polypp_solve_batch_cmplx_double_strided(
                                D, c, step_cr_.data() + s, step_ci_.data() + s,
                                re_.data() + s, im_.data() + s, L);
                        });
                        std::copy_n(re_.data(), Du * L, hre_.data());
                        std::copy_n(im_.data(), Du * L, him_.data());
                        std::fill(hvalid_.begin(), hvalid_.end(), static_cast<std::uint8_t>(1));
                        std::fill(hits_.begin(), hits_.end(), static_cast<std::uint8_t>(0));
                    } else {
                        std::atomic<std::size_t> nhits{0};
                        detail::dispatch_slices(L, use_mt_, [&](std::size_t s, std::size_t c) {
                            const std::size_t h = polypp_try_solve_batch_warm_cmplx_double_strided(
                                D, c, step_cr_.data() + s, step_ci_.data() + s,
                                re_.data() + s, im_.data() + s,
                                hre_.data() + s, him_.data() + s,
                                hvalid_.data() + s, hits_.data() + s, 12, 1e-12, L);
                            nhits.fetch_add(h, std::memory_order_relaxed);
                        });
                        if (nhits.load(std::memory_order_relaxed) < L) {
                            detail::dispatch_slices(L, use_mt_, [&](std::size_t s, std::size_t c) {
                                polypp_solve_batch_warm_cmplx_double_strided(
                                    D, c, step_cr_.data() + s, step_ci_.data() + s,
                                    re_.data() + s, im_.data() + s,
                                    hre_.data() + s, him_.data() + s,
                                    hvalid_.data() + s, 12, 1e-12, L);
                            });
                        }
                    }
                    resp.set_step_roots_soa(t, re_.data(), im_.data(), hits_.data());
                } else {
                    auto sv = req.step_view<double>(t);
                    if (t == 0) {
                        detail::dispatch_slices(L, use_mt_, [&](std::size_t s, std::size_t c) {
                            polypp_solve_batch_double_strided(
                                D, c, sv.data + s, re_.data() + s, im_.data() + s, L);
                        });
                        std::copy_n(re_.data(), Du * L, hre_.data());
                        std::copy_n(im_.data(), Du * L, him_.data());
                        std::fill(hvalid_.begin(), hvalid_.end(), static_cast<std::uint8_t>(1));
                        std::fill(hits_.begin(), hits_.end(), static_cast<std::uint8_t>(0));
                    } else {
                        std::atomic<std::size_t> nhits{0};
                        detail::dispatch_slices(L, use_mt_, [&](std::size_t s, std::size_t c) {
                            const std::size_t h = polypp_try_solve_batch_warm_double_strided(
                                D, c, sv.data + s, re_.data() + s, im_.data() + s,
                                hre_.data() + s, him_.data() + s,
                                hvalid_.data() + s, hits_.data() + s, 12, 1e-12, L);
                            nhits.fetch_add(h, std::memory_order_relaxed);
                        });
                        if (nhits.load(std::memory_order_relaxed) < L) {
                            detail::dispatch_slices(L, use_mt_, [&](std::size_t s, std::size_t c) {
                                polypp_solve_batch_warm_double_strided(
                                    D, c, sv.data + s, re_.data() + s, im_.data() + s,
                                    hre_.data() + s, him_.data() + s,
                                    hvalid_.data() + s, 12, 1e-12, L);
                            });
                        }
                    }
                    resp.set_step_roots_soa(t, re_.data(), im_.data(), hits_.data());
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Standard cold FP64 path
        if (req.is_complex) {
            detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                polypp_solve_batch_cmplx_double_strided(
                    D, c, cr_.data() + s, ci_.data() + s, re_.data() + s, im_.data() + s, N);
            });
        } else {
            auto fv = req.flat_view<double>();
            detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                polypp_solve_batch_double_strided(
                    D, c, fv.data + s, re_.data() + s, im_.data() + s, N);
            });
        }
        resp.set_flat_roots_soa(re_.data(), im_.data());
        return polybench::SolveStatus::OK;
    }

private:
    void solve_var_one(int D, bool is_cmplx, const double* cr, const double* ci,
                       const polybench::MultiLaneRequest& req,
                       polybench::MultiLaneResponse& resp, std::size_t idx) {
        const std::size_t Du = static_cast<std::size_t>(D);
        std::vector<double> re(Du), im(Du);
        if (mode_ == SdkMode::STANDARD) {
            if (is_cmplx) {
                polypp_solve_batch_cmplx_double(D, 1, cr, ci, re.data(), im.data());
            } else {
                polypp_solve_batch_double(D, 1, cr, re.data(), im.data());
            }
            auto* dst = resp.poly_roots(idx);
            for (std::size_t r = 0; r < Du; ++r) dst[r] = {re[r], im[r]};
            return;
        }

        std::vector<double> rad(Du), cond(Du), berr(Du);
        std::vector<int> cid(Du);
        std::vector<std::uint8_t> st(Du);
        if (mode_ == SdkMode::DIAGNOSED) {
            int eff_deg = D;
            std::uint8_t lst = 0;
            polypp_options_t opts;
            polypp_options_init(&opts);
            opts.rel_tol = req.options.rel_tol;
            opts.abs_tol = req.options.abs_tol;
            polypp_diagnostics_t diag;
            polypp_diagnostics_init(&diag);
            diag.radii_soa = rad.data();
            diag.cond_soa = cond.data();
            diag.berr_soa = berr.data();
            diag.cluster_ids_soa = cid.data();
            diag.root_status_soa = st.data();
            diag.effective_degree = &eff_deg;
            diag.lane_status = &lst;
            if (is_cmplx) {
                polypp_solve_batch_diagnosed_cmplx_double(D, 1, cr, ci, re.data(), im.data(), &opts, &diag);
            } else {
                polypp_solve_batch_diagnosed_double(D, 1, cr, re.data(), im.data(), &opts, &diag);
            }
            resp.has_dd_escalated = true;
            resp.dd_escalated_polys += diag.escalated_count;
            auto* dst = resp.poly_roots(idx);
            const std::size_t r0 = resp.root_offsets[idx];
            for (std::size_t r = 0; r < Du; ++r) {
                dst[r] = {re[r], im[r]};
                resp.radii[r0 + r] = rad[r];
                resp.cond[r0 + r] = cond[r];
                resp.berr[r0 + r] = berr[r];
                resp.cluster_ids[r0 + r] = static_cast<std::uint16_t>(cid[r]);
                resp.root_status[r0 + r] = map_sdk_status(st[r]);
            }
        } else {
            std::size_t esc = 0;
            if (is_cmplx) {
                esc = polypp_solve_batch_certified_cmplx_double(
                    D, 1, cr, ci, re.data(), im.data(), rad.data(), cid.data(), st.data(),
                    req.options.rel_tol, req.options.abs_tol, 1);
            } else {
                esc = polypp_solve_batch_certified_double(
                    D, 1, cr, re.data(), im.data(), rad.data(), cid.data(), st.data(),
                    req.options.rel_tol, req.options.abs_tol, 1);
            }
            resp.has_dd_escalated = true;
            resp.dd_escalated_polys += esc;
            auto* dst = resp.poly_roots(idx);
            const std::size_t r0 = resp.root_offsets[idx];
            for (std::size_t r = 0; r < Du; ++r) {
                dst[r] = {re[r], im[r]};
                resp.radii[r0 + r] = rad[r];
                resp.cluster_ids[r0 + r] = static_cast<std::uint16_t>(cid[r]);
                resp.root_status[r0 + r] = map_sdk_status(st[r]);
            }
        }
    }

    int isa_id_;
    int precision_bits_;
    SdkMode mode_;
    bool use_mt_;
    std::vector<double> re_, im_, cr_, ci_, step_cr_, step_ci_;
    std::vector<float> re_f32_, im_f32_, cr_f32_, ci_f32_;
    std::vector<double> rad_, cond_, berr_;
    std::vector<int> cid_;
    std::vector<std::uint8_t> st_, lane_st_;
    std::vector<int> eff_deg_;
    std::vector<double> hre_, him_;
    std::vector<std::uint8_t> hvalid_, hits_;
};

class PolyppSdkRealOnlyAdapter : public polybench::ISolverAdapter {
public:
    explicit PolyppSdkRealOnlyAdapter(bool use_mt = true) : use_mt_(use_mt) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;
        const char* isa_nm = polypp_isa_name(polypp_get_active_isa());
        const int n_thr = use_mt_ ? detail::default_mt_threads() : 1;

        polybench::SolverMetadata m;
        m.name = std::string("polypp-realonly-f64-") + ((use_mt_ && n_thr > 1) ? "mt" : "1t");
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = n_thr;
        m.coeff_type = polybench::NumericType::FP64;
        m.precision_bits = 53;
        m.caps = polybench::CAP_REAL_ONLY;
        m.preferred_layout = polybench::LayoutPreference::SoA_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        if (req.degree <= 0 || req.is_complex) return;
        real_roots_.resize(static_cast<std::size_t>(req.degree) * req.num_polys);
        nreal_.resize(req.num_polys);
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.degree <= 0 || req.is_complex) return polybench::SolveStatus::UNSUPPORTED;
        polypp_set_active_isa(POLYPP_ISA_AUTO);
        auto fv = req.flat_view<double>();
        const std::size_t N = req.num_polys;
        detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
            polypp_solve_batch_real_double_strided(
                req.degree, c, fv.data + s, real_roots_.data() + s, nreal_.data() + s, N);
        });
        resp.has_nreal = true;
        resp.nreal = nreal_;
        const std::size_t Du = static_cast<std::size_t>(req.degree);
        for (std::size_t j = 0; j < N; ++j) {
            auto* dst = resp.poly_roots(j);
            const int nr = std::clamp(nreal_[j], 0, req.degree);
            for (int r = 0; r < nr; ++r) dst[static_cast<std::size_t>(r)] = {real_roots_[static_cast<std::size_t>(r) * N + j], 0.0};
            for (std::size_t r = static_cast<std::size_t>(nr); r < Du; ++r) dst[r] = {0.0, 0.0};
        }
        return polybench::SolveStatus::OK;
    }

private:
    bool use_mt_;
    std::vector<double> real_roots_;
    std::vector<int> nreal_;
};

#if !defined(POLYPP_SDK_NO_INTERVAL_API)
template <typename T>
class PolyppSdkIntervalAdapter : public polybench::ISolverAdapter {
public:
    explicit PolyppSdkIntervalAdapter(bool use_mt = true) : use_mt_(use_mt) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;
        const char* isa_nm = polypp_isa_name(polypp_get_active_isa());
        const int n_thr = use_mt_ ? detail::default_mt_threads() : 1;

        polybench::SolverMetadata m;
        const std::string ptag = std::is_same_v<T, float> ? "f32" : "f64";
        m.name = "polypp-interval-" + ptag + ((use_mt_ && n_thr > 1) ? "-mt" : "-1t");
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = n_thr;
        m.coeff_type = std::is_same_v<T, float> ? polybench::NumericType::FP32 : polybench::NumericType::FP64;
        m.precision_bits = std::is_same_v<T, float> ? 24 : 53;
        m.caps = polybench::CAP_REAL_ONLY | polybench::CAP_INTERVAL;
        m.preferred_layout = polybench::LayoutPreference::SoA_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        if (req.degree <= 0 || req.is_complex) return;
        real_roots_.resize(static_cast<std::size_t>(req.degree) * req.num_polys);
        nreal_.resize(req.num_polys);
        const bool is_unit = (req.options.interval_min == 0.0 && req.options.interval_max == 1.0);
        is_unit_ = is_unit;
        if (!is_unit) {
            tmin_.assign(req.num_polys, static_cast<T>(req.options.interval_min));
            tmax_.assign(req.num_polys, static_cast<T>(req.options.interval_max));
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.degree <= 0 || req.is_complex) return polybench::SolveStatus::UNSUPPORTED;
        polypp_set_active_isa(POLYPP_ISA_AUTO);
        auto fv = req.flat_view<T>();
        const std::size_t N = req.num_polys;
        const T* tmin_base = is_unit_ ? nullptr : tmin_.data();
        const T* tmax_base = is_unit_ ? nullptr : tmax_.data();

        detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
            polypp_options_t opts;
            polypp_options_init(&opts);
            opts.row_stride = N;
            const T* tmin_p = tmin_base ? (tmin_base + s) : nullptr;
            const T* tmax_p = tmax_base ? (tmax_base + s) : nullptr;
            if constexpr (std::is_same_v<T, float>) {
                polypp_solve_batch_interval_float(
                    req.degree, c, fv.data + s, tmin_p, tmax_p,
                    real_roots_.data() + s, nreal_.data() + s, &opts);
            } else {
                polypp_solve_batch_interval_double(
                    req.degree, c, fv.data + s, tmin_p, tmax_p,
                    real_roots_.data() + s, nreal_.data() + s, &opts);
            }
        });

        resp.has_nreal = true;
        resp.has_interval_roots = true;
        resp.nreal = nreal_;
        const std::size_t Du = static_cast<std::size_t>(req.degree);
        for (std::size_t j = 0; j < N; ++j) {
            auto* dst = resp.poly_roots(j);
            const int nr = std::clamp(nreal_[j], 0, req.degree);
            for (int r = 0; r < nr; ++r) {
                dst[static_cast<std::size_t>(r)] = {static_cast<double>(real_roots_[static_cast<std::size_t>(r) * N + j]), 0.0};
            }
            for (std::size_t r = static_cast<std::size_t>(nr); r < Du; ++r) dst[r] = {0.0, 0.0};
        }
        return polybench::SolveStatus::OK;
    }

private:
    bool use_mt_;
    bool is_unit_ = true;
    std::vector<T> real_roots_, tmin_, tmax_;
    std::vector<int> nreal_;
};

template <typename T>
class PolyppSdkFirstRootAdapter : public polybench::ISolverAdapter {
public:
    explicit PolyppSdkFirstRootAdapter(bool use_mt = true) : use_mt_(use_mt) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;
        const char* isa_nm = polypp_isa_name(polypp_get_active_isa());
        const int n_thr = use_mt_ ? detail::default_mt_threads() : 1;

        polybench::SolverMetadata m;
        const std::string ptag = std::is_same_v<T, float> ? "f32" : "f64";
        m.name = "polypp-firstroot-" + ptag + ((use_mt_ && n_thr > 1) ? "-mt" : "-1t");
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = n_thr;
        m.coeff_type = std::is_same_v<T, float> ? polybench::NumericType::FP32 : polybench::NumericType::FP64;
        m.precision_bits = std::is_same_v<T, float> ? 24 : 53;
        m.caps = polybench::CAP_REAL_ONLY | polybench::CAP_INTERVAL | polybench::CAP_FIRST_ROOT;
        m.preferred_layout = polybench::LayoutPreference::SoA_Ascending;
        return m;
    }

    void prepare(const polybench::MultiLaneRequest& req) override {
        if (req.degree <= 0 || req.is_complex) return;
        first_root_.resize(req.num_polys);
        const bool is_unit = (req.options.interval_min == 0.0 && req.options.interval_max == 1.0);
        is_unit_ = is_unit;
        if (!is_unit) {
            tmin_.assign(req.num_polys, static_cast<T>(req.options.interval_min));
            tmax_.assign(req.num_polys, static_cast<T>(req.options.interval_max));
        }
    }

    polybench::SolveStatus solve(const polybench::MultiLaneRequest& req,
                                 polybench::MultiLaneResponse& resp) override {
        if (req.degree <= 0 || req.is_complex) return polybench::SolveStatus::UNSUPPORTED;
        polypp_set_active_isa(POLYPP_ISA_AUTO);
        auto fv = req.flat_view<T>();
        const std::size_t N = req.num_polys;
        const T* tmin_base = is_unit_ ? nullptr : tmin_.data();
        const T* tmax_base = is_unit_ ? nullptr : tmax_.data();

        resp.has_first_root = true;
        if constexpr (std::is_same_v<T, float>) {
            detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                polypp_options_t opts;
                polypp_options_init(&opts);
                opts.row_stride = N;
                const T* tmin_p = tmin_base ? (tmin_base + s) : nullptr;
                const T* tmax_p = tmax_base ? (tmax_base + s) : nullptr;
                polypp_solve_batch_first_root_float(
                    req.degree, c, fv.data + s, tmin_p, tmax_p,
                    first_root_.data() + s, resp.hit_mask.data() + s, &opts);
                for (std::size_t j = s; j < s + c; ++j) {
                    resp.first_root[j] = resp.hit_mask[j]
                        ? static_cast<double>(first_root_[j])
                        : std::numeric_limits<double>::quiet_NaN();
                }
            });
        } else {
            detail::dispatch_slices(N, use_mt_, [&](std::size_t s, std::size_t c) {
                polypp_options_t opts;
                polypp_options_init(&opts);
                opts.row_stride = N;
                const T* tmin_p = tmin_base ? (tmin_base + s) : nullptr;
                const T* tmax_p = tmax_base ? (tmax_base + s) : nullptr;
                polypp_solve_batch_first_root_double(
                    req.degree, c, fv.data + s, tmin_p, tmax_p,
                    resp.first_root.data() + s, resp.hit_mask.data() + s, &opts);
            });
        }
        return polybench::SolveStatus::OK;
    }

private:
    bool use_mt_;
    bool is_unit_ = true;
    std::vector<T> first_root_, tmin_, tmax_;
};
#endif // !POLYPP_SDK_NO_INTERVAL_API

} // namespace polypp_market
