// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// polybench ISolverAdapter wrapping strictly the public polypp C11 Binary SDK
// (<polypp/polypp_capi.h>). Zero private internal headers.

#pragma once

#include <polybench/polybench.hpp>
#include <polypp/polypp_capi.h>
#include "market_omp_config.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace polypp_market {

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
                     bool use_omp = false)
        : isa_id_(isa_id), precision_bits_(precision_bits), mode_(mode), use_omp_(use_omp) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, has_omp = 0, max_thr = 1, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &has_omp, &max_thr, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;

        int eff_isa = (isa_id_ == POLYPP_ISA_AUTO) ? polypp_get_active_isa() : isa_id_;
        const char* isa_nm = polypp_isa_name(eff_isa);
        const char* mode_tag = (mode_ == SdkMode::CERTIFIED) ? "certified-" :
                               (mode_ == SdkMode::DIAGNOSED) ? "diagnosed-" : "";
        const char* prec_tag = (precision_bits_ <= 24) ? "f32" : "f64";
        const char* thr_tag  = (use_omp_ && has_omp) ? "-omp" : "-1t";

        polybench::SolverMetadata m;
        m.name = std::string("polypp-") + mode_tag + prec_tag + thr_tag;
        if (isa_id_ != POLYPP_ISA_AUTO && isa_nm) {
            m.name += std::string("-") + isa_nm;
        }
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = (use_omp_ && has_omp) ? std::max(1, max_thr) : 1;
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
                if (use_omp_) {
                    polypp_solve_batch_cmplx_float_omp(D, N, cr_f32_.data(), ci_f32_.data(),
                                                       re_f32_.data(), im_f32_.data(), kMarketOmpChunk);
                } else {
                    polypp_solve_batch_cmplx_float(D, N, cr_f32_.data(), ci_f32_.data(),
                                                   re_f32_.data(), im_f32_.data());
                }
            } else {
                auto fv = req.flat_view<float>();
                if (use_omp_) {
                    polypp_solve_batch_float_omp(D, N, fv.data, re_f32_.data(), im_f32_.data(), kMarketOmpChunk);
                } else {
                    polypp_solve_batch_float(D, N, fv.data, re_f32_.data(), im_f32_.data());
                }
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
            polypp_options_t opts;
            polypp_options_init(&opts);
            opts.rel_tol = req.options.rel_tol;
            opts.abs_tol = req.options.abs_tol;
            opts.num_threads = use_omp_ ? 0 : 1;

            polypp_diagnostics_t diag;
            polypp_diagnostics_init(&diag);
            diag.radii_soa = rad_.data();
            diag.cond_soa = cond_.data();
            diag.berr_soa = berr_.data();
            diag.cluster_ids_soa = cid_.data();
            diag.root_status_soa = st_.data();
            diag.effective_degree = eff_deg_.data();
            diag.lane_status = lane_st_.data();

            if (req.is_complex) {
                polypp_solve_batch_diagnosed_cmplx_double(D, N, cr_.data(), ci_.data(),
                                                          re_.data(), im_.data(), &opts, &diag);
            } else {
                auto fv = req.flat_view<double>();
                polypp_solve_batch_diagnosed_double(D, N, fv.data, re_.data(), im_.data(), &opts, &diag);
            }
            resp.set_flat_roots_soa(re_.data(), im_.data());
            resp.has_certification = true;
            resp.has_diagnostics = true;
            resp.has_dd_escalated = true;
            resp.dd_escalated_polys = diag.escalated_count;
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
            std::size_t esc = 0;
            if (req.is_complex) {
                if (use_omp_) {
                    esc = polypp_solve_batch_certified_cmplx_double_omp(
                        D, N, cr_.data(), ci_.data(), re_.data(), im_.data(),
                        rad_.data(), cid_.data(), st_.data(),
                        req.options.rel_tol, req.options.abs_tol, 1, kMarketOmpChunk);
                } else {
                    esc = polypp_solve_batch_certified_cmplx_double(
                        D, N, cr_.data(), ci_.data(), re_.data(), im_.data(),
                        rad_.data(), cid_.data(), st_.data(),
                        req.options.rel_tol, req.options.abs_tol, 1);
                }
            } else {
                auto fv = req.flat_view<double>();
                if (use_omp_) {
                    esc = polypp_solve_batch_certified_double_omp(
                        D, N, fv.data, re_.data(), im_.data(),
                        rad_.data(), cid_.data(), st_.data(),
                        req.options.rel_tol, req.options.abs_tol, 1, kMarketOmpChunk);
                } else {
                    esc = polypp_solve_batch_certified_double(
                        D, N, fv.data, re_.data(), im_.data(),
                        rad_.data(), cid_.data(), st_.data(),
                        req.options.rel_tol, req.options.abs_tol, 1);
                }
            }
            resp.set_flat_roots_soa(re_.data(), im_.data());
            resp.has_certification = true;
            resp.has_dd_escalated = true;
            resp.dd_escalated_polys = esc;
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
                        if (use_omp_) {
                            polypp_solve_batch_cmplx_double_omp(D, L, step_cr_.data(), step_ci_.data(),
                                                                re_.data(), im_.data(), kMarketOmpChunk);
                        } else {
                            polypp_solve_batch_cmplx_double(D, L, step_cr_.data(), step_ci_.data(),
                                                            re_.data(), im_.data());
                        }
                        std::copy_n(re_.data(), Du * L, hre_.data());
                        std::copy_n(im_.data(), Du * L, him_.data());
                        std::fill(hvalid_.begin(), hvalid_.end(), static_cast<std::uint8_t>(1));
                        std::fill(hits_.begin(), hits_.end(), static_cast<std::uint8_t>(0));
                    } else {
                        std::size_t nhits = use_omp_
                            ? polypp_try_solve_batch_warm_cmplx_double_omp(
                                  D, L, step_cr_.data(), step_ci_.data(), re_.data(), im_.data(),
                                  hre_.data(), him_.data(), hvalid_.data(), hits_.data(), 12, 1e-12, kMarketOmpChunk)
                            : polypp_try_solve_batch_warm_cmplx_double(
                                  D, L, step_cr_.data(), step_ci_.data(), re_.data(), im_.data(),
                                  hre_.data(), him_.data(), hvalid_.data(), hits_.data(), 12, 1e-12);
                        if (nhits < L) {
                            if (use_omp_) {
                                polypp_solve_batch_warm_cmplx_double_omp(
                                    D, L, step_cr_.data(), step_ci_.data(), re_.data(), im_.data(),
                                    hre_.data(), him_.data(), hvalid_.data(), 12, 1e-12, kMarketOmpChunk);
                            } else {
                                polypp_solve_batch_warm_cmplx_double(
                                    D, L, step_cr_.data(), step_ci_.data(), re_.data(), im_.data(),
                                    hre_.data(), him_.data(), hvalid_.data(), 12, 1e-12);
                            }
                        }
                    }
                    resp.set_step_roots_soa(t, re_.data(), im_.data(), hits_.data());
                } else {
                    auto sv = req.step_view<double>(t);
                    if (t == 0) {
                        if (use_omp_) {
                            polypp_solve_batch_double_omp(D, L, sv.data, re_.data(), im_.data(), kMarketOmpChunk);
                        } else {
                            polypp_solve_batch_double(D, L, sv.data, re_.data(), im_.data());
                        }
                        std::copy_n(re_.data(), Du * L, hre_.data());
                        std::copy_n(im_.data(), Du * L, him_.data());
                        std::fill(hvalid_.begin(), hvalid_.end(), static_cast<std::uint8_t>(1));
                        std::fill(hits_.begin(), hits_.end(), static_cast<std::uint8_t>(0));
                    } else {
                        std::size_t nhits = use_omp_
                            ? polypp_try_solve_batch_warm_double_omp(
                                  D, L, sv.data, re_.data(), im_.data(),
                                  hre_.data(), him_.data(), hvalid_.data(), hits_.data(), 12, 1e-12, kMarketOmpChunk)
                            : polypp_try_solve_batch_warm_double(
                                  D, L, sv.data, re_.data(), im_.data(),
                                  hre_.data(), him_.data(), hvalid_.data(), hits_.data(), 12, 1e-12);
                        if (nhits < L) {
                            if (use_omp_) {
                                polypp_solve_batch_warm_double_omp(
                                    D, L, sv.data, re_.data(), im_.data(),
                                    hre_.data(), him_.data(), hvalid_.data(), 12, 1e-12, kMarketOmpChunk);
                            } else {
                                polypp_solve_batch_warm_double(
                                    D, L, sv.data, re_.data(), im_.data(),
                                    hre_.data(), him_.data(), hvalid_.data(), 12, 1e-12);
                            }
                        }
                    }
                    resp.set_step_roots_soa(t, re_.data(), im_.data(), hits_.data());
                }
            }
            return polybench::SolveStatus::OK;
        }

        // Standard cold FP64 path
        if (req.is_complex) {
            if (use_omp_) {
                polypp_solve_batch_cmplx_double_omp(D, N, cr_.data(), ci_.data(), re_.data(), im_.data(), kMarketOmpChunk);
            } else {
                polypp_solve_batch_cmplx_double(D, N, cr_.data(), ci_.data(), re_.data(), im_.data());
            }
        } else {
            auto fv = req.flat_view<double>();
            if (use_omp_) {
                polypp_solve_batch_double_omp(D, N, fv.data, re_.data(), im_.data(), kMarketOmpChunk);
            } else {
                polypp_solve_batch_double(D, N, fv.data, re_.data(), im_.data());
            }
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
            opts.num_threads = 1;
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
    bool use_omp_;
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
    explicit PolyppSdkRealOnlyAdapter(bool use_omp = true) : use_omp_(use_omp) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, has_omp = 0, max_thr = 1, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &has_omp, &max_thr, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;
        const char* isa_nm = polypp_isa_name(polypp_get_active_isa());

        polybench::SolverMetadata m;
        m.name = std::string("polypp-realonly-f64-") + ((use_omp_ && has_omp) ? "omp" : "1t");
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = (use_omp_ && has_omp) ? std::max(1, max_thr) : 1;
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
        if (use_omp_) {
            polypp_solve_batch_real_double_omp(req.degree, req.num_polys, fv.data,
                                               real_roots_.data(), nreal_.data(), kMarketOmpChunk);
        } else {
            polypp_solve_batch_real_double(req.degree, req.num_polys, fv.data,
                                           real_roots_.data(), nreal_.data());
        }
        resp.has_nreal = true;
        resp.nreal = nreal_;
        const std::size_t Du = static_cast<std::size_t>(req.degree);
        const std::size_t N = req.num_polys;
        for (std::size_t j = 0; j < N; ++j) {
            auto* dst = resp.poly_roots(j);
            const int nr = std::clamp(nreal_[j], 0, req.degree);
            for (int r = 0; r < nr; ++r) dst[static_cast<std::size_t>(r)] = {real_roots_[static_cast<std::size_t>(r) * N + j], 0.0};
            for (std::size_t r = static_cast<std::size_t>(nr); r < Du; ++r) dst[r] = {0.0, 0.0};
        }
        return polybench::SolveStatus::OK;
    }

private:
    bool use_omp_;
    std::vector<double> real_roots_;
    std::vector<int> nreal_;
};

#if !defined(POLYPP_SDK_NO_INTERVAL_API)
template <typename T>
class PolyppSdkIntervalAdapter : public polybench::ISolverAdapter {
public:
    explicit PolyppSdkIntervalAdapter(bool use_omp = true) : use_omp_(use_omp) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, has_omp = 0, max_thr = 1, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &has_omp, &max_thr, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;
        const char* isa_nm = polypp_isa_name(polypp_get_active_isa());

        polybench::SolverMetadata m;
        const std::string ptag = std::is_same_v<T, float> ? "f32" : "f64";
        m.name = "polypp-interval-" + ptag + ((use_omp_ && has_omp) ? "-omp" : "-1t");
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = (use_omp_ && has_omp) ? std::max(1, max_thr) : 1;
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
        polypp_options_t opts;
        polypp_options_init(&opts);
        opts.num_threads = use_omp_ ? 0 : 1;
        opts.min_chunk = kMarketOmpChunk;
        const polypp_options_t* opts_ptr = use_omp_ ? &opts : nullptr;
        const T* tmin_p = is_unit_ ? nullptr : tmin_.data();
        const T* tmax_p = is_unit_ ? nullptr : tmax_.data();

        if constexpr (std::is_same_v<T, float>) {
            polypp_solve_batch_interval_float(
                req.degree, req.num_polys, fv.data, tmin_p, tmax_p,
                real_roots_.data(), nreal_.data(), opts_ptr);
        } else {
            polypp_solve_batch_interval_double(
                req.degree, req.num_polys, fv.data, tmin_p, tmax_p,
                real_roots_.data(), nreal_.data(), opts_ptr);
        }

        resp.has_nreal = true;
        resp.has_interval_roots = true;
        resp.nreal = nreal_;
        const std::size_t Du = static_cast<std::size_t>(req.degree);
        const std::size_t N = req.num_polys;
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
    bool use_omp_;
    bool is_unit_ = true;
    std::vector<T> real_roots_, tmin_, tmax_;
    std::vector<int> nreal_;
};

template <typename T>
class PolyppSdkFirstRootAdapter : public polybench::ISolverAdapter {
public:
    explicit PolyppSdkFirstRootAdapter(bool use_omp = true) : use_omp_(use_omp) {}

    polybench::SolverMetadata metadata() const override {
        int maj = 0, min = 0, pat = 0;
        polypp_get_version(&maj, &min, &pat);
        int has_avx2 = 0, has_fma = 0, has_omp = 0, max_thr = 1, max_deg = 64;
        polypp_get_capabilities(&has_avx2, &has_fma, &has_omp, &max_thr, &max_deg);
        (void)has_avx2; (void)has_fma; (void)max_deg;
        const char* isa_nm = polypp_isa_name(polypp_get_active_isa());

        polybench::SolverMetadata m;
        const std::string ptag = std::is_same_v<T, float> ? "f32" : "f64";
        m.name = "polypp-firstroot-" + ptag + ((use_omp_ && has_omp) ? "-omp" : "-1t");
        m.version = std::to_string(maj) + "." + std::to_string(min) + "." + std::to_string(pat);
        m.isa = isa_nm ? isa_nm : "auto";
        m.threads = (use_omp_ && has_omp) ? std::max(1, max_thr) : 1;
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
        polypp_options_t opts;
        polypp_options_init(&opts);
        opts.num_threads = use_omp_ ? 0 : 1;
        opts.min_chunk = kMarketOmpChunk;
        const polypp_options_t* opts_ptr = use_omp_ ? &opts : nullptr;
        const T* tmin_p = is_unit_ ? nullptr : tmin_.data();
        const T* tmax_p = is_unit_ ? nullptr : tmax_.data();

        resp.has_first_root = true;
        if constexpr (std::is_same_v<T, float>) {
            polypp_solve_batch_first_root_float(
                req.degree, req.num_polys, fv.data, tmin_p, tmax_p,
                first_root_.data(), resp.hit_mask.data(), opts_ptr);
            const std::size_t N = req.num_polys;
#if defined(POLYPP_BENCH_HAS_OMP) && defined(_OPENMP)
            if (use_omp_ && N >= 2048) {
#pragma omp parallel for schedule(static)
                for (std::ptrdiff_t j = 0; j < static_cast<std::ptrdiff_t>(N); ++j) {
                    const std::size_t jj = static_cast<std::size_t>(j);
                    resp.first_root[jj] = resp.hit_mask[jj]
                        ? static_cast<double>(first_root_[jj])
                        : std::numeric_limits<double>::quiet_NaN();
                }
                return polybench::SolveStatus::OK;
            }
#endif
            for (std::size_t j = 0; j < N; ++j) {
                resp.first_root[j] = resp.hit_mask[j]
                    ? static_cast<double>(first_root_[j])
                    : std::numeric_limits<double>::quiet_NaN();
            }
        } else {
            polypp_solve_batch_first_root_double(
                req.degree, req.num_polys, fv.data, tmin_p, tmax_p,
                resp.first_root.data(), resp.hit_mask.data(), opts_ptr);
        }
        return polybench::SolveStatus::OK;
    }

private:
    bool use_omp_;
    bool is_unit_ = true;
    std::vector<T> first_root_, tmin_, tmax_;
};
#endif // !POLYPP_SDK_NO_INTERVAL_API

} // namespace polypp_market
