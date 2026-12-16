#pragma once
// SPDX-License-Identifier: MIT
// polybench: Deterministic SplitMix64 procedural polynomial soak generators.
// Produces domain-targeted, edge-case-rich LoadedDataset chunks (oracle_bits=0,
// zero disk footprint) for DRAM/L3 CPU+OMP soak, GPU SM saturation, and
// rotating-seed 10^5..10^8 statistical tail sweeps.

#include "format.hpp"
#include "reader.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace polybench {

struct ProceduralSpec {
    std::string recipe;              // e.g. "near_biquad_fam123_real", "gfx_ray_torus_01", ...
    std::size_t count = 65536;       // Number of lanes (L); total polys = L * steps
    int degree = 4;                  // Used by variable-degree recipes (poly_gaussian_dense, fp32_tier_a_24b, warm_continuation)
    std::size_t steps = 1;           // Sequence steps T (used by warm_continuation)
    std::uint64_t seed = 0x20261216ULL;
    bool is_complex = false;         // Used by variable-domain recipes
    double delta = 1e-4;             // Perturbation magnitude for warm_continuation
    double grazing_fraction = 0.05;  // Grazing tangent fraction for gfx_ray_torus_01
    double miss_injection = 0.02;    // Large-jump miss fraction for warm_continuation
    std::size_t lane_offset = 0;     // Offset for chunked streaming (deterministic per-lane seeding)
};

namespace detail {

inline double rng_u01(SplitMix64& rng) {
    // Exact 53-bit uniform double in [0, 1)
    return static_cast<double>(rng.next() >> 11) * (1.0 / 9007199254740992.0);
}

inline double rng_uniform(SplitMix64& rng, double lo, double hi) {
    return lo + (hi - lo) * rng_u01(rng);
}

inline double rng_sign(SplitMix64& rng) {
    return (rng.next() & 1ULL) ? 1.0 : -1.0;
}

inline double rng_log_uniform_signed(SplitMix64& rng, double log10_lo, double log10_hi) {
    double e = rng_uniform(rng, log10_lo, log10_hi);
    return rng_sign(rng) * std::pow(10.0, e);
}

inline double rng_normal(SplitMix64& rng) {
    // Marsaglia polar method (uses only portable sqrt/log + SplitMix64)
    for (;;) {
        double u = 2.0 * rng_u01(rng) - 1.0;
        double v = 2.0 * rng_u01(rng) - 1.0;
        double s = u * u + v * v;
        if (s > 0.0 && s < 1.0) {
            return u * std::sqrt(-2.0 * std::log(s) / s);
        }
    }
}

inline void expand_real_vieta(const double* roots, int deg, double* c_asc) {
    c_asc[0] = 1.0;
    for (int k = 1; k <= deg; ++k) c_asc[k] = 0.0;
    for (int i = 0; i < deg; ++i) {
        double r = roots[i];
        for (int k = i + 1; k >= 1; --k) {
            c_asc[k] = c_asc[k - 1] - r * c_asc[k];
        }
        c_asc[0] = -r * c_asc[0];
    }
}

inline void expand_cmplx_pair_quartic(double r1, double r2, double a, double b, double* c_asc) {
    // (x - r1)(x - r2)((x - a)^2 + b^2)
    double p0 = r1 * r2, p1 = -(r1 + r2);
    double q0 = a * a + b * b, q1 = -2.0 * a;
    c_asc[0] = p0 * q0;
    c_asc[1] = p0 * q1 + p1 * q0;
    c_asc[2] = p0 + p1 * q1 + q0;
    c_asc[3] = p1 + q1;
    c_asc[4] = 1.0;
}

inline void expand_two_cmplx_pairs_quartic(double a1, double b1, double a2, double b2, double* c_asc) {
    double p0 = a1 * a1 + b1 * b1, p1 = -2.0 * a1;
    double q0 = a2 * a2 + b2 * b2, q1 = -2.0 * a2;
    c_asc[0] = p0 * q0;
    c_asc[1] = p0 * q1 + p1 * q0;
    c_asc[2] = p0 + p1 * q1 + q0;
    c_asc[3] = p1 + q1;
    c_asc[4] = 1.0;
}

inline void generate_ray_torus_poly(SplitMix64& rng, bool want_hit, bool want_grazing, double* c_asc) {
    // Authentic 3D ray-torus intersection: (|o + t*d|^2 + R^2 - r^2)^2 - 4 R^2 ((ox + t*dx)^2 + (oy + t*dy)^2) = 0
    const double R = 1.0;
    const double r = 0.35;
    const double k_base = R * R - r * r;

    if (want_grazing) {
        // Construct a ray tangent or near-tangent to the outer rim (z=0 plane, tangent at radius R+r)
        double phi = rng_uniform(rng, 0.0, 6.283185307179586);
        double eps = rng_sign(rng) * std::pow(10.0, rng_uniform(rng, -9.0, -3.0));
        double t0 = rng_uniform(rng, 0.15, 0.85);
        double rim = R + r + eps;
        double dx = -std::sin(phi), dy = std::cos(phi), dz = rng_uniform(rng, -0.05, 0.05);
        double scale = rng_uniform(rng, 1.5, 4.0);
        dx *= scale; dy *= scale; dz *= scale;
        double px = rim * std::cos(phi), py = rim * std::sin(phi), pz = 0.0;
        double ox = px - t0 * dx, oy = py - t0 * dy, oz = pz - t0 * dz;
        double dd = dx * dx + dy * dy + dz * dz;
        double od = ox * dx + oy * dy + oz * dz;
        double oo = ox * ox + oy * oy + oz * oz;
        double s = oo + k_base;
        c_asc[4] = dd * dd;
        c_asc[3] = 4.0 * dd * od;
        c_asc[2] = 4.0 * od * od + 2.0 * dd * s - 4.0 * R * R * (dx * dx + dy * dy);
        c_asc[1] = 4.0 * od * s - 8.0 * R * R * (ox * dx + oy * dy);
        c_asc[0] = s * s - 4.0 * R * R * (ox * ox + oy * oy);
        return;
    }

    double ox, oy, oz, dx, dy, dz;
    if (want_hit) {
        // Pick a point inside the torus tube and shoot a ray through it at t in [0.1, 0.9]
        double u = rng_uniform(rng, 0.0, 6.283185307179586);
        double v = rng_uniform(rng, 0.0, 6.283185307179586);
        double rr = r * std::sqrt(rng_uniform(rng, 0.0, 0.85));
        double px = (R + rr * std::cos(v)) * std::cos(u);
        double py = (R + rr * std::cos(v)) * std::sin(u);
        double pz = rr * std::sin(v);
        dx = rng_normal(rng); dy = rng_normal(rng); dz = rng_normal(rng);
        double nrm = std::sqrt(dx * dx + dy * dy + dz * dz);
        double len = rng_uniform(rng, 2.5, 6.0);
        dx = dx / nrm * len; dy = dy / nrm * len; dz = dz / nrm * len;
        double t_hit = rng_uniform(rng, 0.15, 0.85);
        ox = px - t_hit * dx; oy = py - t_hit * dy; oz = pz - t_hit * dz;
    } else {
        // BVH-leaf miss ray: origin outside bounding box or tangent miss
        double angle = rng_uniform(rng, 0.0, 6.283185307179586);
        double rad = rng_uniform(rng, 1.8, 4.0);
        ox = rad * std::cos(angle);
        oy = rad * std::sin(angle);
        oz = rng_sign(rng) * rng_uniform(rng, 0.55, 2.5);
        dx = -0.3 * std::sin(angle) + rng_uniform(rng, -0.4, 0.4);
        dy =  0.3 * std::cos(angle) + rng_uniform(rng, -0.4, 0.4);
        dz = rng_uniform(rng, -0.1, 0.1);
    }
    double dd = dx * dx + dy * dy + dz * dz;
    double od = ox * dx + oy * dy + oz * dz;
    double oo = ox * ox + oy * oy + oz * oz;
    double s = oo + k_base;
    c_asc[4] = dd * dd;
    c_asc[3] = 4.0 * dd * od;
    c_asc[2] = 4.0 * od * od + 2.0 * dd * s - 4.0 * R * R * (dx * dx + dy * dy);
    c_asc[1] = 4.0 * od * s - 8.0 * R * R * (ox * dx + oy * dy);
    c_asc[0] = s * s - 4.0 * R * R * (ox * ox + oy * oy);
}

} // namespace detail

inline std::vector<std::string> list_procedural_recipes() {
    return {
        "near_biquad_fam123_real",
        "near_biquad_cmplx",
        "toms_sample_f",
        "toms_sample_a",
        "toms_sample_b",
        "quartic_balanced_real",
        "quartic_cmplx",
        "gfx_ray_torus_01",
        "gfx_ray_bezier_d06_01",
        "poly_gaussian_dense",
        "statanalysis_general_d",
        "fp32_tier_a_24b",
        "warm_continuation",
    };
}

inline LoadedDataset generate_procedural_dataset(const ProceduralSpec& spec) {
    const std::string& rec = spec.recipe;
    const std::size_t L = spec.count;
    int deg = spec.degree;
    std::size_t T = 1;
    bool is_cmplx = spec.is_complex;
    bool is_fp32 = false;
    bool has_planted = false;

    if (rec == "near_biquad_fam123_real" || rec == "toms_sample_f" ||
        rec == "toms_sample_a" || rec == "toms_sample_b" ||
        rec == "quartic_balanced_real" || rec == "gfx_ray_torus_01") {
        deg = 4; is_cmplx = false;
        has_planted = (rec == "toms_sample_a" || rec == "toms_sample_b");
    } else if (rec == "near_biquad_cmplx" || rec == "quartic_cmplx") {
        deg = 4; is_cmplx = true;
    } else if (rec == "gfx_ray_bezier_d06_01") {
        deg = 6; is_cmplx = false;
    } else if (rec == "poly_gaussian_dense") {
        if (deg < 1) throw std::invalid_argument("poly_gaussian_dense requires degree >= 1");
    } else if (rec == "statanalysis_general_d") {
        if (deg < 2) deg = 6;
        is_cmplx = false;
    } else if (rec == "fp32_tier_a_24b") {
        if (deg < 1) throw std::invalid_argument("fp32_tier_a_24b requires degree >= 1");
        is_fp32 = true;
    } else if (rec == "warm_continuation") {
        if (deg < 1) deg = 4;
        T = std::max<std::size_t>(2, spec.steps);
    } else {
        throw std::invalid_argument("Unknown procedural soak recipe: " + rec);
    }

    const std::size_t N = L * T;
    LoadedDataset ds;
    ds.header.dataset_kind = (T > 1) ? DatasetKind::SEQUENCE : DatasetKind::INDEPENDENT;
    ds.header.coeff_encoding = is_fp32 ? NumericType::FP32 : NumericType::FP64;
    ds.header.root_encoding = NumericType::DD106;
    ds.header.is_complex_coeffs = is_cmplx ? 1u : 0u;
    ds.header.coeff_exact_bits = is_fp32 ? 24u : 53u;
    ds.header.oracle_bits = 0u; // Procedural oracle-free dataset
    ds.header.flags = FLAG_UNIFORM_STEPS | (has_planted ? FLAG_HAS_PLANTED : 0u);
    ds.header.num_polys = static_cast<std::uint32_t>(N);
    ds.header.num_lanes = static_cast<std::uint32_t>(L);
    ds.header.uniform_steps = static_cast<std::uint32_t>(T);
    ds.header.degree_min = static_cast<std::uint32_t>(deg);
    ds.header.degree_max = static_cast<std::uint32_t>(deg);
    ds.header.total_coeffs = static_cast<std::uint64_t>(N) * static_cast<std::uint64_t>(deg + 1);
    ds.header.total_roots = static_cast<std::uint64_t>(N) * static_cast<std::uint64_t>(deg);

    ds.meta.dataset_id = "proc_" + rec + "_d" + std::to_string(deg);
    ds.meta.summary = "Deterministic procedural soak batch (" + rec + ", N=" + std::to_string(N) + ")";
    ds.meta.math_family = rec;
    ds.meta.sampling_policy = "always_full";
    ds.meta.tags = {"procedural", "soak", is_cmplx ? "complex" : "real"};
    if (deg == 4) ds.meta.tags.push_back("quartic");
    if (rec.rfind("gfx_", 0) == 0) ds.meta.tags.push_back("graphics");
    if (rec.find("near_biquad") != std::string::npos) ds.meta.tags.push_back("near-biquad");
    if (T > 1) { ds.meta.tags.push_back("sequence"); ds.meta.tags.push_back("warm_start"); }
    if (is_fp32) { ds.meta.tags.push_back("fp32"); ds.meta.tags.push_back("tier_a"); }

    ds.records.resize(N);
    ds.local_ids.resize(N);
    ds.case_ids.resize(N);
    ds.poly_coeff_index.resize(N + 1);
    ds.poly_root_index.resize(N + 1);
    ds.lane_offsets.resize(L + 1);
    if (T > 1) ds.step_deltas.assign(N, 0.0);

    if (is_cmplx) {
        ds.coeffs_cmplx_f64.resize(N * static_cast<std::size_t>(deg + 1));
        ds.coeffs_cmplx_f32.resize(N * static_cast<std::size_t>(deg + 1));
    } else {
        ds.coeffs_real_f64.resize(N * static_cast<std::size_t>(deg + 1));
        ds.coeffs_real_f32.resize(N * static_cast<std::size_t>(deg + 1));
    }
    if (has_planted) {
        ds.planted_roots_dd.resize(N * static_cast<std::size_t>(deg));
    }

    const std::uint64_t recipe_hash = fnv1a_64_update(fnv1a_64_init(), rec.data(), rec.size());

    std::vector<double> rbuf(static_cast<std::size_t>(deg + 1));
    std::vector<std::complex<double>> cbuf(static_cast<std::size_t>(deg + 1));

    for (std::size_t m = 0; m < L; ++m) {
        ds.lane_offsets[m] = static_cast<std::uint32_t>(m * T);
        const std::size_t global_lane = spec.lane_offset + m;
        SplitMix64 rng(spec.seed ^ recipe_hash ^ (static_cast<std::uint64_t>(global_lane) * 0x9E3779B97F4A7C15ULL + 1ULL));

        for (std::size_t t = 0; t < T; ++t) {
            const std::size_t idx = m * T + t;
            ds.poly_coeff_index[idx] = idx * static_cast<std::size_t>(deg + 1);
            ds.poly_root_index[idx] = idx * static_cast<std::size_t>(deg);

            if (rec == "near_biquad_fam123_real") {
                int fam = static_cast<int>(global_lane % 3);
                double d = ((global_lane / 3) % 2 == 0)
                    ? -detail::rng_uniform(rng, 0.05, 20.0)
                    :  detail::rng_uniform(rng, 0.05, 20.0);
                double b = 0.0, c1 = 0.0, c3 = 0.0;
                if (fam == 1) {
                    b = detail::rng_log_uniform_signed(rng, -20.0, -8.0);
                } else if (fam == 2) {
                    b = (detail::rng_u01(rng) < 0.5) ? 0.0 : detail::rng_log_uniform_signed(rng, -20.0, -8.0);
                    c1 = detail::rng_log_uniform_signed(rng, -18.0, -8.0);
                    c3 = detail::rng_log_uniform_signed(rng, -18.0, -8.0);
                }
                rbuf[0] = d; rbuf[1] = c1; rbuf[2] = b; rbuf[3] = c3; rbuf[4] = 1.0;
            } else if (rec == "near_biquad_cmplx") {
                double d_re = detail::rng_uniform(rng, -20.0, 20.0);
                double d_im = detail::rng_uniform(rng, -20.0, 20.0);
                if (std::hypot(d_re, d_im) < 0.05) d_re = 1.0;
                std::complex<double> b(detail::rng_log_uniform_signed(rng, -20.0, -8.0),
                                       detail::rng_log_uniform_signed(rng, -20.0, -8.0));
                std::complex<double> c1(detail::rng_log_uniform_signed(rng, -18.0, -8.0),
                                        detail::rng_log_uniform_signed(rng, -18.0, -8.0));
                std::complex<double> c3(detail::rng_log_uniform_signed(rng, -18.0, -8.0),
                                        detail::rng_log_uniform_signed(rng, -18.0, -8.0));
                cbuf[0] = {d_re, d_im}; cbuf[1] = c1; cbuf[2] = b; cbuf[3] = c3; cbuf[4] = {1.0, 0.0};
            } else if (rec == "toms_sample_f") {
                rbuf[0] = 1.0;
                rbuf[1] = detail::rng_uniform(rng, -10.0, 10.0);
                rbuf[2] = detail::rng_uniform(rng, -10.0, 10.0);
                rbuf[3] = detail::rng_uniform(rng, -10.0, 10.0);
                rbuf[4] = 1.0;
            } else if (rec == "toms_sample_a" || rec == "toms_sample_b") {
                double roots[4];
                if (rec == "toms_sample_a") {
                    for (int k = 0; k < 4; ++k) roots[k] = detail::rng_log_uniform_signed(rng, -6.0, 6.0);
                } else {
                    double base = std::pow(10.0, detail::rng_uniform(rng, -3.0, 3.0));
                    for (int k = 0; k < 4; ++k) roots[k] = base * detail::rng_log_uniform_signed(rng, -1.0, 1.0);
                }
                detail::expand_real_vieta(roots, 4, rbuf.data());
                for (int k = 0; k < 4; ++k) {
                    ds.planted_roots_dd[idx * 4 + static_cast<std::size_t>(k)] = {roots[k], 0.0, 0.0, 0.0};
                }
            } else if (rec == "quartic_balanced_real") {
                int kind_sel = static_cast<int>(global_lane % 3);
                if (kind_sel == 0) {
                    double roots[4];
                    for (int k = 0; k < 4; ++k) roots[k] = detail::rng_uniform(rng, -5.0, 5.0);
                    detail::expand_real_vieta(roots, 4, rbuf.data());
                } else if (kind_sel == 1) {
                    detail::expand_cmplx_pair_quartic(
                        detail::rng_uniform(rng, -5.0, 5.0), detail::rng_uniform(rng, -5.0, 5.0),
                        detail::rng_uniform(rng, -3.0, 3.0), detail::rng_uniform(rng, 0.2, 4.0),
                        rbuf.data());
                } else {
                    detail::expand_two_cmplx_pairs_quartic(
                        detail::rng_uniform(rng, -3.0, 3.0), detail::rng_uniform(rng, 0.2, 4.0),
                        detail::rng_uniform(rng, -3.0, 3.0), detail::rng_uniform(rng, 0.2, 4.0),
                        rbuf.data());
                }
            } else if (rec == "quartic_cmplx") {
                for (int k = 0; k < 4; ++k) {
                    cbuf[static_cast<std::size_t>(k)] = {detail::rng_normal(rng), detail::rng_normal(rng)};
                }
                cbuf[4] = {1.0, 0.0};
            } else if (rec == "gfx_ray_torus_01") {
                double u = detail::rng_u01(rng);
                bool grazing = u < spec.grazing_fraction;
                bool hit = !grazing && (u < spec.grazing_fraction + 0.20);
                detail::generate_ray_torus_poly(rng, hit, grazing, rbuf.data());
            } else if (rec == "gfx_ray_bezier_d06_01") {
                bool want_hit = detail::rng_u01(rng) < 0.20;
                if (want_hit) {
                    double r0 = detail::rng_uniform(rng, 0.05, 0.95);
                    double r1 = detail::rng_uniform(rng, 0.05, 0.95);
                    double c_rem[5];
                    detail::expand_two_cmplx_pairs_quartic(
                        detail::rng_uniform(rng, -1.0, 2.0), detail::rng_uniform(rng, 0.25, 2.0),
                        detail::rng_uniform(rng, -1.0, 2.0), detail::rng_uniform(rng, 0.25, 2.0),
                        c_rem);
                    // Multiply c_rem (deg 4) by (x - r0)(x - r1)
                    double q0 = r0 * r1, q1 = -(r0 + r1);
                    for (int k = 0; k <= 6; ++k) rbuf[static_cast<std::size_t>(k)] = 0.0;
                    for (int k = 0; k <= 4; ++k) {
                        rbuf[static_cast<std::size_t>(k)]     += c_rem[k] * q0;
                        rbuf[static_cast<std::size_t>(k + 1)] += c_rem[k] * q1;
                        rbuf[static_cast<std::size_t>(k + 2)] += c_rem[k];
                    }
                } else {
                    // Strictly positive polynomial on [0, 1] (100% miss)
                    for (int k = 0; k <= 6; ++k) {
                        rbuf[static_cast<std::size_t>(k)] = detail::rng_uniform(rng, 0.05, 2.0);
                    }
                }
            } else if (rec == "statanalysis_general_d") {
                // Cristiano De Michele statanalysis.cpp Samples A-E generalized to arbitrary degree D >= 2
                // Cycles fam 0..4: A (all real, sig=1), B (half cmplx + half real, sig=1),
                // C (all cmplx pairs, sig=1), D (bimodal sig=1, sig2=1e6), E (all cmplx, sig=1e6)
                const std::size_t fam = global_lane % 5;
                const double sig = (fam == 4) ? 1e6 : 1.0;
                const double sig2 = (fam == 3 || fam == 4) ? 1e6 : 1.0;
                std::fill(rbuf.begin(), rbuf.end(), 0.0);
                rbuf[0] = 1.0;
                int cur_deg = 0;
                auto mul_linear = [&](double r) {
                    for (int k = cur_deg; k >= 0; --k) {
                        rbuf[static_cast<std::size_t>(k + 1)] += rbuf[static_cast<std::size_t>(k)];
                        rbuf[static_cast<std::size_t>(k)] *= (-r);
                    }
                    ++cur_deg;
                };
                auto mul_quad = [&](double re, double im) {
                    const double a1 = -2.0 * re;
                    const double a0 = re * re + im * im;
                    for (int k = cur_deg; k >= 0; --k) {
                        const double v = rbuf[static_cast<std::size_t>(k)];
                        rbuf[static_cast<std::size_t>(k + 2)] += v;
                        rbuf[static_cast<std::size_t>(k + 1)] += a1 * v;
                        rbuf[static_cast<std::size_t>(k)] = a0 * v;
                    }
                    cur_deg += 2;
                };
                if (fam == 0) {
                    for (int k = 0; k < deg; ++k) mul_linear(sig * (detail::rng_u01(rng) - 0.5));
                } else if (fam == 1 || fam == 3) {
                    int n_pairs = deg / 4;
                    if (n_pairs < 1) n_pairs = 1;
                    for (int p = 0; p < n_pairs; ++p) {
                        mul_quad(sig2 * (detail::rng_u01(rng) - 0.5), sig2 * (detail::rng_u01(rng) - 0.5));
                    }
                    while (cur_deg < deg) mul_linear(sig * (detail::rng_u01(rng) - 0.5));
                } else {
                    const int n_pairs = deg / 2;
                    for (int p = 0; p < n_pairs; ++p) {
                        mul_quad(sig * (detail::rng_u01(rng) - 0.5), sig * (detail::rng_u01(rng) - 0.5));
                    }
                    if (cur_deg < deg) mul_linear(sig2 * (detail::rng_u01(rng) - 0.5));
                }
            } else if (rec == "poly_gaussian_dense" || rec == "fp32_tier_a_24b") {
                if (is_cmplx) {
                    for (int k = 0; k < deg; ++k) {
                        double re = detail::rng_normal(rng);
                        double im = detail::rng_normal(rng);
                        if (is_fp32) { re = static_cast<double>(static_cast<float>(re)); im = static_cast<double>(static_cast<float>(im)); }
                        cbuf[static_cast<std::size_t>(k)] = {re, im};
                    }
                    cbuf[static_cast<std::size_t>(deg)] = {1.0, 0.0};
                } else {
                    for (int k = 0; k < deg; ++k) {
                        double v = detail::rng_normal(rng);
                        if (is_fp32) v = static_cast<double>(static_cast<float>(v));
                        rbuf[static_cast<std::size_t>(k)] = v;
                    }
                    rbuf[static_cast<std::size_t>(deg)] = 1.0;
                }
            } else if (rec == "warm_continuation") {
                if (t == 0) {
                    if (is_cmplx) {
                        for (int k = 0; k < deg; ++k) cbuf[static_cast<std::size_t>(k)] = {detail::rng_normal(rng), detail::rng_normal(rng)};
                        cbuf[static_cast<std::size_t>(deg)] = {1.0, 0.0};
                    } else {
                        for (int k = 0; k < deg; ++k) rbuf[static_cast<std::size_t>(k)] = detail::rng_normal(rng);
                        rbuf[static_cast<std::size_t>(deg)] = 1.0;
                    }
                    ds.step_deltas[idx] = 0.0;
                } else {
                    bool inject_miss = detail::rng_u01(rng) < spec.miss_injection;
                    double step_d = inject_miss ? 0.5 : spec.delta;
                    ds.step_deltas[idx] = step_d;
                    if (is_cmplx) {
                        for (int k = 0; k < deg; ++k) {
                            cbuf[static_cast<std::size_t>(k)] += std::complex<double>(
                                step_d * detail::rng_normal(rng), step_d * detail::rng_normal(rng));
                        }
                    } else {
                        for (int k = 0; k < deg; ++k) {
                            rbuf[static_cast<std::size_t>(k)] += step_d * detail::rng_normal(rng);
                        }
                    }
                }
            }

            // Store coefficients and compute canonical coeff_hash
            std::size_t c0 = ds.poly_coeff_index[idx];
            if (is_cmplx) {
                for (int k = 0; k <= deg; ++k) {
                    const auto v = cbuf[static_cast<std::size_t>(k)];
                    ds.coeffs_cmplx_f64[c0 + static_cast<std::size_t>(k)] = v;
                    ds.coeffs_cmplx_f32[c0 + static_cast<std::size_t>(k)] = {
                        static_cast<float>(v.real()), static_cast<float>(v.imag())
                    };
                }
            } else {
                for (int k = 0; k <= deg; ++k) {
                    const double v = rbuf[static_cast<std::size_t>(k)];
                    ds.coeffs_real_f64[c0 + static_cast<std::size_t>(k)] = v;
                    ds.coeffs_real_f32[c0 + static_cast<std::size_t>(k)] = static_cast<float>(v);
                }
            }

            PolyRecord& pr = ds.records[idx];
            pr.degree = static_cast<std::uint32_t>(deg);
            pr.exact_nreal = -1; // No oracle exact_nreal
            if (is_cmplx) {
                pr.coeff_hash = compute_coeff_hash(
                    pr.degree, true, ds.header.coeff_encoding,
                    reinterpret_cast<const std::uint8_t*>(ds.coeffs_cmplx_f64.data() + c0),
                    static_cast<std::size_t>(deg + 1) * sizeof(std::complex<double>));
            } else {
                pr.coeff_hash = compute_coeff_hash(
                    pr.degree, false, ds.header.coeff_encoding,
                    reinterpret_cast<const std::uint8_t*>(ds.coeffs_real_f64.data() + c0),
                    static_cast<std::size_t>(deg + 1) * sizeof(double));
            }
            if (T > 1) {
                ds.local_ids[idx] = "seq" + std::to_string(global_lane) + "_step" + std::to_string(t);
            } else {
                ds.local_ids[idx] = std::to_string(global_lane);
            }
            ds.case_ids[idx] = ds.meta.dataset_id + "/" + ds.local_ids[idx];
        }
    }

    ds.lane_offsets[L] = static_cast<std::uint32_t>(N);
    ds.poly_coeff_index[N] = N * static_cast<std::size_t>(deg + 1);
    ds.poly_root_index[N] = N * static_cast<std::size_t>(deg);
    return ds;
}

} // namespace polybench
