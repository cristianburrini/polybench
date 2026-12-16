#pragma once
// SPDX-License-Identifier: MIT
// polybench: Composable Evaluator Pipeline (IEvaluator + 7 built-in evaluators).
// Includes exact minimum-bottleneck root matching, overflow-safe reversed-Horner
// Oettli-Prager backward error, and exact Kuhn bipartite Rouché soundness verification.

#include "adapter.hpp"
#include "json_lite.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace polybench {

struct FailureRecord {
    std::string case_id;
    std::string coeff_hash;
    std::size_t lane = 0;
    std::size_t step = 0;
    std::size_t poly_index = 0;
    std::string evaluator;
    std::string reason;
    std::string repro_path;
};

struct TimingStats {
    double ns_per_poly_median = 0.0;
    double ns_per_poly_p90 = 0.0;
    double ns_per_poly_p99 = 0.0;
    double ns_per_poly_iqr = 0.0;
    double ns_per_poly_min = 0.0;
    double mpolys_per_sec = 0.0;
    double timed_window_ms = 0.0;
    std::uint64_t working_set_bytes = 0;
    int inner_iters = 1;
    int repeats = 0;
};

struct DatasetMetrics {
    std::string dataset_id;
    std::vector<std::string> tags;
    std::size_t count = 0;
    std::size_t lanes = 0;
    bool skipped = false;
    std::string skip_reason;
    bool coeff_downcast_mode = false;
    bool passed = true;
    std::map<std::string, double> scalars;
    TimingStats timing;
};

struct AggregateMetrics {
    std::map<std::string, double> scalars;
};

struct FailureCollector {
    std::vector<FailureRecord> items;
    std::size_t max_stored = 200;

    void add(const LoadedDataset& ds, std::size_t poly_idx,
             const std::string& evaluator, const std::string& reason) {
        if (items.size() >= max_stored) return;
        auto ls = ds.lane_step_of(poly_idx);
        FailureRecord f;
        f.case_id = ds.case_ids[poly_idx];
        f.coeff_hash = format_hex64(ds.records[poly_idx].coeff_hash);
        f.lane = ls.first;
        f.step = ls.second;
        f.poly_index = poly_idx;
        f.evaluator = evaluator;
        f.reason = reason;
        items.push_back(std::move(f));
    }
};

// ---------------- Numerical & Graph Primitives ----------------

namespace detail {

inline std::string fmt_sci(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.3e", v);
    return buf;
}

inline double quantile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double pos = q * static_cast<double>(sorted.size() - 1);
    std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline bool kuhn_dfs(int u, const std::vector<std::vector<int>>& adj,
                     std::vector<int>& vis, int stamp, std::vector<int>& match_r) {
    for (int v : adj[static_cast<std::size_t>(u)]) {
        if (vis[static_cast<std::size_t>(v)] == stamp) continue;
        vis[static_cast<std::size_t>(v)] = stamp;
        if (match_r[static_cast<std::size_t>(v)] < 0 ||
            kuhn_dfs(match_r[static_cast<std::size_t>(v)], adj, vis, stamp, match_r)) {
            match_r[static_cast<std::size_t>(v)] = u;
            return true;
        }
    }
    return false;
}

inline int max_bipartite_matching(int n_left, int n_right,
                                  const std::vector<std::vector<int>>& adj,
                                  std::vector<int>* out_match_r = nullptr) {
    std::vector<int> match_r(static_cast<std::size_t>(n_right), -1);
    std::vector<int> vis(static_cast<std::size_t>(n_right), 0);
    int matched = 0;
    for (int u = 0; u < n_left; ++u) {
        if (kuhn_dfs(u, adj, vis, u + 1, match_r)) ++matched;
    }
    if (out_match_r) *out_match_r = std::move(match_r);
    return matched;
}

// Exact minimum-bottleneck bijection between computed roots z[0..D-1] and oracle roots ref[0..D-1].
// Cost[i][j] = |z_i - ref_j| / max(1, |ref_j|) (or pure relative when ref != 0; uses standard max(1, |ref|) scale
// if relative_to_unit=true, or pure relative |z-ref|/|ref| when |ref|>0).
// Returns {max_err, matched_ref_index_for_computed_i}.
inline std::pair<double, std::vector<int>> exact_min_bottleneck_match(
    const std::complex<double>* z,
    const DDComplex* ref,
    std::size_t D,
    bool pure_relative = false) {
    if (D == 0) return {0.0, {}};
    std::vector<double> cost(D * D, std::numeric_limits<double>::infinity());
    std::vector<double> edges;
    edges.reserve(D * D);
    for (std::size_t i = 0; i < D; ++i) {
        if (!std::isfinite(z[i].real()) || !std::isfinite(z[i].imag())) {
            return {std::numeric_limits<double>::infinity(), std::vector<int>(D, -1)};
        }
        for (std::size_t j = 0; j < D; ++j) {
            double abs_r = dd_abs(ref[j]);
            double denom = pure_relative ? (abs_r > 0.0 ? abs_r : 1.0) : std::max(1.0, abs_r);
            double d = dd_dist(ref[j], z[i]) / denom;
            cost[i * D + j] = d;
            edges.push_back(d);
        }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    int n = static_cast<int>(D);
    std::size_t lo = 0, hi = edges.size() - 1;
    std::vector<int> best_match_r(D, -1);
    std::vector<std::vector<int>> adj(D);

    auto feasible = [&](double thresh, std::vector<int>& mr) {
        for (std::size_t i = 0; i < D; ++i) {
            adj[i].clear();
            for (std::size_t j = 0; j < D; ++j) {
                if (cost[i * D + j] <= thresh) adj[i].push_back(static_cast<int>(j));
            }
        }
        return max_bipartite_matching(n, n, adj, &mr) == n;
    };

    while (lo < hi) {
        std::size_t mid = lo + (hi - lo) / 2;
        std::vector<int> mr;
        if (feasible(edges[mid], mr)) {
            hi = mid;
            best_match_r = std::move(mr);
        } else {
            lo = mid + 1;
        }
    }
    if (best_match_r[0] < 0) {
        feasible(edges[lo], best_match_r);
    }
    std::vector<int> match_l(D, -1);
    for (std::size_t j = 0; j < D; ++j) {
        if (best_match_r[j] >= 0) match_l[static_cast<std::size_t>(best_match_r[j])] = static_cast<int>(j);
    }
    return {edges[lo], match_l};
}

// Overflow-safe Oettli-Prager normwise backward error (ascending coeffs c[0..D])
template <typename CoeffT>
inline double normwise_bwd_err(const CoeffT* c, std::size_t D, const std::complex<double>& z) {
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
        return std::numeric_limits<double>::infinity();
    }
    double az = std::abs(z);
    if (az <= 1.0) {
        std::complex<double> p = c[D];
        double s = std::abs(c[D]);
        for (std::size_t k = D; k-- > 0;) {
            p = p * z + std::complex<double>(c[k]);
            s = s * az + std::abs(c[k]);
        }
        return (s > 0.0) ? (std::abs(p) / s) : (std::abs(p) == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    } else {
        std::complex<double> w = std::complex<double>(1.0, 0.0) / z;
        double aw = std::abs(w);
        std::complex<double> p = c[0];
        double s = std::abs(c[0]);
        for (std::size_t k = 1; k <= D; ++k) {
            p = p * w + std::complex<double>(c[k]);
            s = s * aw + std::abs(c[k]);
        }
        return (s > 0.0) ? (std::abs(p) / s) : (std::abs(p) == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    }
}

inline double poly_bwd_err_max(const LoadedDataset& ds, std::size_t poly_idx,
                               const std::complex<double>* roots) {
    std::size_t D = ds.records[poly_idx].degree;
    std::size_t c0 = ds.poly_coeff_index[poly_idx];
    double mx = 0.0;
    for (std::size_t r = 0; r < D; ++r) {
        double e = ds.header.is_complex_coeffs
            ? normwise_bwd_err(ds.coeffs_cmplx_f64.data() + c0, D, roots[r])
            : normwise_bwd_err(ds.coeffs_real_f64.data() + c0, D, roots[r]);
        if (e > mx) mx = e;
    }
    return mx;
}

inline double conjugate_symmetry_err(const std::complex<double>* roots, std::size_t D) {
    double worst = 0.0;
    for (std::size_t i = 0; i < D; ++i) {
        if (std::fabs(roots[i].imag()) <= 1e-14 * std::max(1.0, std::abs(roots[i]))) continue;
        std::complex<double> conj_z = std::conj(roots[i]);
        double best = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < D; ++j) {
            double d = std::abs(roots[j] - conj_z) / std::max(1.0, std::abs(roots[i]));
            if (d < best) best = d;
        }
        if (best > worst) worst = best;
    }
    return worst;
}

inline double vieta_sum_prod_err(const LoadedDataset& ds, std::size_t poly_idx,
                                 const std::complex<double>* roots) {
    std::size_t D = ds.records[poly_idx].degree;
    if (D == 0) return 0.0;
    std::size_t c0 = ds.poly_coeff_index[poly_idx];
    std::complex<double> lead = ds.header.is_complex_coeffs
        ? ds.coeffs_cmplx_f64[c0 + D]
        : std::complex<double>(ds.coeffs_real_f64[c0 + D], 0.0);
    if (std::abs(lead) == 0.0) return 0.0;
    std::complex<double> sum_r(0.0, 0.0);
    for (std::size_t i = 0; i < D; ++i) sum_r += roots[i];
    std::complex<double> c_dm1 = ds.header.is_complex_coeffs
        ? ds.coeffs_cmplx_f64[c0 + D - 1]
        : std::complex<double>(ds.coeffs_real_f64[c0 + D - 1], 0.0);
    std::complex<double> target_sum = -c_dm1 / lead;
    return std::abs(sum_r - target_sum) / std::max(1.0, std::abs(target_sum));
}

} // namespace detail

// ---------------- IEvaluator Interface ----------------

class IEvaluator {
public:
    virtual ~IEvaluator() = default;
    virtual std::string name() const = 0;
    virtual bool supports(const LoadedDataset& ds, const SolverMetadata& solver,
                          const MultiLaneResponse& resp, bool coeff_downcast) const = 0;
    virtual void evaluate_dataset(const LoadedDataset& ds,
                                  const MultiLaneResponse& resp,
                                  const TimingStats& timing,
                                  DatasetMetrics& out_metrics,
                                  FailureCollector& failures) const = 0;
    virtual void aggregate(const std::vector<DatasetMetrics>& per_dataset,
                           AggregateMetrics& out_agg) const = 0;
};

// ---------------- 1. ForwardAccuracyEvaluator ----------------

class ForwardAccuracyEvaluator : public IEvaluator {
public:
    explicit ForwardAccuracyEvaluator(double fail_thresh = 1e-4) : fail_thresh_(fail_thresh) {}
    std::string name() const override { return "ForwardAccuracyEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return !ds.oracle_roots_dd.empty() &&
               resp.eval_mode != EvalMode::REAL_INTERVAL &&
               resp.eval_mode != EvalMode::FIRST_ROOT &&
               !resp.has_interval_roots &&
               !resp.has_first_root;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        std::size_t N = ds.num_polys();
        std::vector<double> errs;
        errs.reserve(N);
        std::size_t non_finite = 0;
        std::size_t c14 = 0, c12 = 0, c10 = 0, c8 = 0, c6 = 0, c4 = 0;
        double cond_norm_max = 0.0;
        double planted_fwd_max = 0.0;
        bool has_kappa = !ds.oracle_kappa.empty();
        bool has_planted = !ds.planted_roots_dd.empty();
        double eps_m = 2.220446049250313e-16;

        for (std::size_t i = 0; i < N; ++i) {
            std::size_t D = ds.records[i].degree;
            const auto* z = resp.poly_roots(i);
            const auto* ref = ds.oracle_roots_dd.data() + ds.poly_root_index[i];
            auto matched = detail::exact_min_bottleneck_match(z, ref, D, false);
            double e = matched.first;
            if (!std::isfinite(e)) {
                ++non_finite;
                failures.add(ds, i, name(), "Non-finite root produced");
                errs.push_back(std::numeric_limits<double>::infinity());
                continue;
            }
            errs.push_back(e);
            if (e > 1e-14) ++c14;
            if (e > 1e-12) ++c12;
            if (e > 1e-10) ++c10;
            if (e > 1e-8)  ++c8;
            if (e > 1e-6)  ++c6;
            if (e > 1e-4)  ++c4;
            if (!out.coeff_downcast_mode && e > fail_thresh_) {
                failures.add(ds, i, name(), "fwd_err=" + detail::fmt_sci(e) + " > " + detail::fmt_sci(fail_thresh_));
            }
            if (has_kappa) {
                for (std::size_t r = 0; r < D; ++r) {
                    int j = matched.second[r];
                    if (j >= 0) {
                        double k = std::max(1.0, ds.oracle_kappa[ds.poly_root_index[i] + static_cast<std::size_t>(j)]);
                        double abs_r = dd_abs(ref[j]);
                        double re = dd_dist(ref[j], z[r]) / std::max(1.0, abs_r);
                        double cn = re / (k * eps_m);
                        if (cn > cond_norm_max) cond_norm_max = cn;
                    }
                }
            }
            if (has_planted) {
                const auto* pref = ds.planted_roots_dd.data() + ds.poly_root_index[i];
                double pe = detail::exact_min_bottleneck_match(z, pref, D, true).first;
                if (pe > planted_fwd_max) planted_fwd_max = pe;
            }
        }
        std::sort(errs.begin(), errs.end());
        double inv_n = N > 0 ? 1.0 / static_cast<double>(N) : 0.0;
        out.scalars["fwd_median"] = detail::quantile_sorted(errs, 0.50);
        out.scalars["fwd_p50"] = out.scalars["fwd_median"];
        out.scalars["fwd_p90"] = detail::quantile_sorted(errs, 0.90);
        out.scalars["fwd_p95"] = detail::quantile_sorted(errs, 0.95);
        out.scalars["fwd_p99"] = detail::quantile_sorted(errs, 0.99);
        out.scalars["fwd_p999"] = detail::quantile_sorted(errs, 0.999);
        out.scalars["fwd_max"] = errs.empty() ? 0.0 : errs.back();
        out.scalars["survival_gt_1e-14"] = static_cast<double>(c14) * inv_n;
        out.scalars["survival_gt_1e-12"] = static_cast<double>(c12) * inv_n;
        out.scalars["survival_gt_1e-10"] = static_cast<double>(c10) * inv_n;
        out.scalars["survival_gt_1e-8"] = static_cast<double>(c8) * inv_n;
        out.scalars["survival_gt_1e-6"] = static_cast<double>(c6) * inv_n;
        out.scalars["survival_gt_1e-4"] = static_cast<double>(c4) * inv_n;
        out.scalars["non_finite_count"] = static_cast<double>(non_finite);
        if (has_kappa) out.scalars["cond_norm_max"] = cond_norm_max;
        if (has_planted) out.scalars["planted_fwd_max"] = planted_fwd_max;
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double max_fwd = 0.0, nf = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto it = d.scalars.find("fwd_max");
            if (it != d.scalars.end() && it->second > max_fwd) max_fwd = it->second;
            auto it2 = d.scalars.find("non_finite_count");
            if (it2 != d.scalars.end()) nf += it2->second;
        }
        out.scalars["fwd_max"] = max_fwd;
        out.scalars["non_finite_count"] = nf;
    }

private:
    double fail_thresh_;
};

// ---------------- 2. BackwardStabilityEvaluator ----------------

class BackwardStabilityEvaluator : public IEvaluator {
public:
    explicit BackwardStabilityEvaluator(double bwd_fail_thresh = 1e-10) : fail_thresh_(bwd_fail_thresh) {}
    std::string name() const override { return "BackwardStabilityEvaluator"; }
    bool supports(const LoadedDataset&, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return resp.eval_mode != EvalMode::REAL_INTERVAL &&
               resp.eval_mode != EvalMode::FIRST_ROOT &&
               !resp.has_interval_roots &&
               !resp.has_first_root;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        std::size_t N = ds.num_polys();
        std::vector<double> bwds;
        bwds.reserve(N);
        double vieta_max = 0.0, conj_max = 0.0;
        std::size_t fail_cnt = 0;
        // Adapt default backward-error threshold to FP32 Tier-A shards when caller did not tighten it
        double eff_thresh = (ds.header.coeff_exact_bits > 0 && ds.header.coeff_exact_bits <= 24)
            ? std::max(fail_thresh_, 1e-4)
            : fail_thresh_;

        for (std::size_t i = 0; i < N; ++i) {
            const auto* z = resp.poly_roots(i);
            double b = detail::poly_bwd_err_max(ds, i, z);
            bwds.push_back(b);
            if (!std::isfinite(b) || b > eff_thresh) {
                ++fail_cnt;
                failures.add(ds, i, name(), "bwd_err=" + detail::fmt_sci(b) + " > " + detail::fmt_sci(eff_thresh));
            }
            double v = detail::vieta_sum_prod_err(ds, i, z);
            if (v > vieta_max) vieta_max = v;
            if (!ds.header.is_complex_coeffs) {
                double cs = detail::conjugate_symmetry_err(z, ds.records[i].degree);
                if (cs > conj_max) conj_max = cs;
            }
        }
        std::sort(bwds.begin(), bwds.end());
        out.scalars["bwd_median"] = detail::quantile_sorted(bwds, 0.50);
        out.scalars["bwd_p50"] = out.scalars["bwd_median"];
        out.scalars["bwd_p90"] = detail::quantile_sorted(bwds, 0.90);
        out.scalars["bwd_p99"] = detail::quantile_sorted(bwds, 0.99);
        out.scalars["bwd_p999"] = detail::quantile_sorted(bwds, 0.999);
        out.scalars["bwd_max"] = bwds.empty() ? 0.0 : bwds.back();
        out.scalars["vieta_max"] = vieta_max;
        out.scalars["conj_sym_max"] = conj_max;
        out.scalars["bwd_fail_count"] = static_cast<double>(fail_cnt);
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double bmax = 0.0, fails = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto it = d.scalars.find("bwd_max");
            if (it != d.scalars.end() && it->second > bmax) bmax = it->second;
            auto it2 = d.scalars.find("bwd_fail_count");
            if (it2 != d.scalars.end()) fails += it2->second;
        }
        out.scalars["bwd_max"] = bmax;
        out.scalars["bwd_fail_count"] = fails;
    }

private:
    double fail_thresh_;
};

// ---------------- 3. RealRootEvaluator ----------------

class RealRootEvaluator : public IEvaluator {
public:
    std::string name() const override { return "RealRootEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return !ds.oracle_roots_dd.empty() &&
               !ds.header.is_complex_coeffs &&
               resp.has_nreal &&
               !resp.has_interval_roots &&
               !resp.has_first_root &&
               resp.eval_mode != EvalMode::REAL_INTERVAL &&
               resp.eval_mode != EvalMode::FIRST_ROOT &&
               ((ds.header.flags & FLAG_HAS_EXACT_NREAL) != 0);
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        std::size_t N = ds.num_polys();
        std::size_t matches = 0, mismatches = 0, well_cond_mismatches = 0, checked = 0;
        double real_fwd_max = 0.0;
        std::vector<double> real_errs;
        real_errs.reserve(N);
        for (std::size_t i = 0; i < N; ++i) {
            if (ds.records[i].exact_nreal < 0 || resp.nreal[i] < 0) continue;
            ++checked;
            if (resp.nreal[i] == ds.records[i].exact_nreal) {
                ++matches;
                // Compare sorted real roots when counts agree
                std::vector<double> got_r, ref_r;
                const auto* z = resp.poly_roots(i);
                for (int r = 0; r < resp.nreal[i]; ++r) got_r.push_back(z[r].real());
                std::size_t r0 = ds.poly_root_index[i], r1 = ds.poly_root_index[i + 1];
                for (std::size_t r = r0; r < r1; ++r) {
                    if (std::fabs(ds.oracle_roots_dd[r].im()) <= 1e-12 * std::max(1.0, dd_abs(ds.oracle_roots_dd[r]))) {
                        ref_r.push_back(ds.oracle_roots_dd[r].re());
                    }
                }
                if (got_r.size() == ref_r.size()) {
                    std::sort(got_r.begin(), got_r.end());
                    std::sort(ref_r.begin(), ref_r.end());
                    double poly_e = 0.0;
                    for (std::size_t k = 0; k < got_r.size(); ++k) {
                        double e = std::fabs(got_r[k] - ref_r[k]) / std::max(1.0, std::fabs(ref_r[k]));
                        if (e > poly_e) poly_e = e;
                        if (e > real_fwd_max) real_fwd_max = e;
                    }
                    real_errs.push_back(poly_e);
                }
            } else {
                ++mismatches;
                // Check if this polynomial sits on a singular multiple-root real/complex bifurcation
                // (kappa > 1e8 or a conjugate pair inside the FP64 backward-stability bifurcation disk).
                bool singular_bifurcation = false;
                constexpr double eps_f64 = 2.220446049250313e-16;
                std::size_t r0 = ds.poly_root_index[i], r1 = ds.poly_root_index[i + 1];
                for (std::size_t r = r0; r < r1; ++r) {
                    double k = ds.oracle_kappa.empty() ? 1.0 : std::max(1.0, ds.oracle_kappa[r]);
                    if (k > 1e8) {
                        singular_bifurcation = true;
                        break;
                    }
                    double im = std::fabs(ds.oracle_roots_dd[r].im());
                    double mag = std::max(1.0, dd_abs(ds.oracle_roots_dd[r]));
                    if (im > 0.0 && im <= 100.0 * k * eps_f64 * mag) {
                        singular_bifurcation = true;
                        break;
                    }
                }
                if (!singular_bifurcation) {
                    ++well_cond_mismatches;
                    failures.add(ds, i, name(),
                                 "nreal mismatch: got " + std::to_string(resp.nreal[i]) +
                                 ", expected " + std::to_string(ds.records[i].exact_nreal));
                }
            }
        }
        std::sort(real_errs.begin(), real_errs.end());
        out.scalars["nreal_exact_match_rate"] = checked > 0 ? static_cast<double>(matches) / static_cast<double>(checked) : 1.0;
        out.scalars["nreal_mismatch_count"] = static_cast<double>(mismatches);
        out.scalars["nreal_well_cond_mismatches"] = static_cast<double>(well_cond_mismatches);
        out.scalars["real_fwd_p50"] = detail::quantile_sorted(real_errs, 0.50);
        out.scalars["real_fwd_p90"] = detail::quantile_sorted(real_errs, 0.90);
        out.scalars["real_fwd_p99"] = detail::quantile_sorted(real_errs, 0.99);
        out.scalars["real_fwd_max"] = real_fwd_max;
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double mm = 0.0, wc_mm = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto it = d.scalars.find("nreal_mismatch_count");
            if (it != d.scalars.end()) mm += it->second;
            auto it2 = d.scalars.find("nreal_well_cond_mismatches");
            if (it2 != d.scalars.end()) wc_mm += it2->second;
        }
        out.scalars["nreal_mismatch_count"] = mm;
        out.scalars["nreal_well_cond_mismatches"] = wc_mm;
    }
};

// ---------------- 3b. IntervalRealRootEvaluator (Graphics / [t_min, t_max]) ----------------

class IntervalRealRootEvaluator : public IEvaluator {
public:
    std::string name() const override { return "IntervalRealRootEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return !ds.oracle_roots_dd.empty() &&
               !ds.header.is_complex_coeffs && resp.has_nreal &&
               (resp.has_interval_roots || resp.eval_mode == EvalMode::REAL_INTERVAL);
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        std::size_t N = ds.num_polys();
        const double tmin = resp.interval_min;
        const double tmax = resp.interval_max;
        const double eps_im = 1e-12;
        const double eps_bnd = 1e-12 * std::max(1.0, std::max(std::fabs(tmin), std::fabs(tmax)));

        std::size_t matches = 0, mismatches = 0, well_cond_mismatches = 0, non_finite = 0;
        std::vector<double> fwd_errs, bwd_errs;
        fwd_errs.reserve(N);
        bwd_errs.reserve(N);

        for (std::size_t i = 0; i < N; ++i) {
            std::size_t D = ds.records[i].degree;
            std::size_t c0 = ds.poly_coeff_index[i];
            std::size_t r0 = ds.poly_root_index[i], r1 = ds.poly_root_index[i + 1];

            std::vector<double> ref_r;
            bool singular_or_boundary = false;
            for (std::size_t r = r0; r < r1; ++r) {
                double re = ds.oracle_roots_dd[r].re();
                double im = ds.oracle_roots_dd[r].im();
                double mag = std::max(1.0, dd_abs(ds.oracle_roots_dd[r]));
                if (std::fabs(im) <= eps_im * mag) {
                    if (re >= tmin - eps_bnd && re <= tmax + eps_bnd) {
                        ref_r.push_back(re);
                        if (std::fabs(re - tmin) < 1e-5 || std::fabs(re - tmax) < 1e-5) {
                            singular_or_boundary = true;
                        }
                        if (!ds.oracle_kappa.empty() && ds.oracle_kappa[r] > 1e8) {
                            singular_or_boundary = true;
                        }
                    }
                } else if (std::fabs(im) < 1e-3 * mag && re >= tmin - 1e-3 && re <= tmax + 1e-3) {
                    // Near-tangent complex conjugate pair close to [tmin, tmax]
                    singular_or_boundary = true;
                }
            }
            std::sort(ref_r.begin(), ref_r.end());

            int got_n = resp.nreal[i];
            if (got_n < 0) got_n = 0;
            if (static_cast<std::size_t>(got_n) > D) got_n = static_cast<int>(D);

            std::vector<double> got_r;
            got_r.reserve(static_cast<std::size_t>(got_n));
            const auto* z = resp.poly_roots(i);
            bool any_nf = false;
            double poly_bwd = 0.0;
            for (int k = 0; k < got_n; ++k) {
                double x = z[k].real();
                if (!std::isfinite(x)) {
                    any_nf = true;
                } else {
                    got_r.push_back(x);
                    double b = detail::normwise_bwd_err(ds.coeffs_real_f64.data() + c0, D, {x, 0.0});
                    if (b > poly_bwd) poly_bwd = b;
                }
            }
            if (any_nf) {
                ++non_finite;
                failures.add(ds, i, name(), "Non-finite interval root produced");
                continue;
            }
            if (!got_r.empty()) bwd_errs.push_back(poly_bwd);
            std::sort(got_r.begin(), got_r.end());

            if (got_r.size() == ref_r.size()) {
                ++matches;
                if (!got_r.empty()) {
                    double poly_e = 0.0;
                    for (std::size_t k = 0; k < got_r.size(); ++k) {
                        double e = std::fabs(got_r[k] - ref_r[k]) / std::max(1.0, std::fabs(ref_r[k]));
                        if (e > poly_e) poly_e = e;
                    }
                    fwd_errs.push_back(poly_e);
                }
            } else {
                ++mismatches;
                if (!singular_or_boundary) {
                    ++well_cond_mismatches;
                    failures.add(ds, i, name(),
                                 "interval nreal mismatch on [" + std::to_string(tmin) + "," + std::to_string(tmax) +
                                 "]: got " + std::to_string(got_r.size()) +
                                 ", expected " + std::to_string(ref_r.size()));
                }
            }
        }

        std::sort(fwd_errs.begin(), fwd_errs.end());
        std::sort(bwd_errs.begin(), bwd_errs.end());
        out.scalars["interval_nreal_exact_match_rate"] = N > 0 ? static_cast<double>(matches) / static_cast<double>(N) : 1.0;
        out.scalars["interval_nreal_mismatch_count"] = static_cast<double>(mismatches);
        out.scalars["interval_nreal_well_cond_mismatches"] = static_cast<double>(well_cond_mismatches);
        out.scalars["nreal_well_cond_mismatches"] = static_cast<double>(well_cond_mismatches);
        out.scalars["interval_fwd_p50"] = detail::quantile_sorted(fwd_errs, 0.50);
        out.scalars["interval_fwd_p90"] = detail::quantile_sorted(fwd_errs, 0.90);
        out.scalars["interval_fwd_p99"] = detail::quantile_sorted(fwd_errs, 0.99);
        out.scalars["interval_fwd_max"] = fwd_errs.empty() ? 0.0 : fwd_errs.back();
        out.scalars["interval_bwd_p50"] = detail::quantile_sorted(bwd_errs, 0.50);
        out.scalars["interval_bwd_p90"] = detail::quantile_sorted(bwd_errs, 0.90);
        out.scalars["interval_bwd_p99"] = detail::quantile_sorted(bwd_errs, 0.99);
        out.scalars["interval_bwd_max"] = bwd_errs.empty() ? 0.0 : bwd_errs.back();
        out.scalars["non_finite_count"] = static_cast<double>(non_finite);
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double mm = 0.0, wc = 0.0, nf = 0.0, fmax = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto it = d.scalars.find("interval_nreal_mismatch_count");
            if (it != d.scalars.end()) mm += it->second;
            auto it2 = d.scalars.find("interval_nreal_well_cond_mismatches");
            if (it2 != d.scalars.end()) wc += it2->second;
            auto it3 = d.scalars.find("interval_fwd_max");
            if (it3 != d.scalars.end() && it3->second > fmax) fmax = it3->second;
            auto it4 = d.scalars.find("non_finite_count");
            if (it4 != d.scalars.end()) nf += it4->second;
        }
        out.scalars["interval_nreal_mismatch_count"] = mm;
        out.scalars["interval_nreal_well_cond_mismatches"] = wc;
        out.scalars["interval_fwd_max"] = fmax;
        out.scalars["non_finite_count"] = nf;
    }
};

// ---------------- 3c. FirstRootEvaluator (Ray-Tracing Nearest Hit on [t_min, t_max]) ----------------

class FirstRootEvaluator : public IEvaluator {
public:
    std::string name() const override { return "FirstRootEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return !ds.oracle_roots_dd.empty() && !ds.header.is_complex_coeffs && resp.has_first_root;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        std::size_t N = ds.num_polys();
        const double tmin = resp.interval_min;
        const double tmax = resp.interval_max;
        const double eps_im = 1e-12;
        const double eps_bnd = 1e-12 * std::max(1.0, std::max(std::fabs(tmin), std::fabs(tmax)));

        std::size_t exp_hits = 0, got_hits = 0;
        std::size_t false_miss = 0, false_miss_wc = 0;
        std::size_t false_hit = 0, false_hit_wc = 0;
        std::size_t non_finite = 0;
        std::vector<double> fwd_errs, bwd_errs;
        fwd_errs.reserve(N);
        bwd_errs.reserve(N);

        for (std::size_t i = 0; i < N; ++i) {
            std::size_t D = ds.records[i].degree;
            std::size_t c0 = ds.poly_coeff_index[i];
            std::size_t r0 = ds.poly_root_index[i], r1 = ds.poly_root_index[i + 1];

            bool has_ref = false;
            double t_ref = std::numeric_limits<double>::infinity();
            bool singular_or_boundary = false;
            for (std::size_t r = r0; r < r1; ++r) {
                double re = ds.oracle_roots_dd[r].re();
                double im = ds.oracle_roots_dd[r].im();
                double mag = std::max(1.0, dd_abs(ds.oracle_roots_dd[r]));
                if (std::fabs(im) <= eps_im * mag) {
                    if (re >= tmin - eps_bnd && re <= tmax + eps_bnd) {
                        if (!has_ref || re < t_ref) {
                            has_ref = true;
                            t_ref = re;
                        }
                        if (std::fabs(re - tmin) < 1e-5 || std::fabs(re - tmax) < 1e-5) {
                            singular_or_boundary = true;
                        }
                        if (!ds.oracle_kappa.empty() && ds.oracle_kappa[r] > 1e8) {
                            singular_or_boundary = true;
                        }
                    }
                } else if (std::fabs(im) < 1e-3 * mag && re >= tmin - 1e-3 && re <= tmax + 1e-3) {
                    singular_or_boundary = true;
                }
            }

            if (has_ref) ++exp_hits;
            bool hit = (resp.hit_mask[i] != 0u);
            if (hit) ++got_hits;

            if (hit) {
                double t_got = resp.first_root[i];
                if (!std::isfinite(t_got)) {
                    ++non_finite;
                    failures.add(ds, i, name(), "Non-finite first_root produced on hit");
                    continue;
                }
                double b = detail::normwise_bwd_err(ds.coeffs_real_f64.data() + c0, D, {t_got, 0.0});
                bwd_errs.push_back(b);
                if (has_ref) {
                    double e = std::fabs(t_got - t_ref) / std::max(1.0, std::fabs(t_ref));
                    fwd_errs.push_back(e);
                } else {
                    ++false_hit;
                    if (!singular_or_boundary) {
                        ++false_hit_wc;
                        failures.add(ds, i, name(), "False hit at t=" + detail::fmt_sci(t_got) + " (expected miss)");
                    }
                }
            } else if (has_ref) {
                ++false_miss;
                if (!singular_or_boundary) {
                    ++false_miss_wc;
                    failures.add(ds, i, name(), "False miss (expected first root t=" + detail::fmt_sci(t_ref) + ")");
                }
            }
        }

        std::sort(fwd_errs.begin(), fwd_errs.end());
        std::sort(bwd_errs.begin(), bwd_errs.end());
        out.scalars["hit_rate"] = N > 0 ? static_cast<double>(got_hits) / static_cast<double>(N) : 0.0;
        out.scalars["expected_hit_rate"] = N > 0 ? static_cast<double>(exp_hits) / static_cast<double>(N) : 0.0;
        out.scalars["false_miss_count"] = static_cast<double>(false_miss);
        out.scalars["false_miss_well_cond_count"] = static_cast<double>(false_miss_wc);
        out.scalars["false_hit_count"] = static_cast<double>(false_hit);
        out.scalars["false_hit_well_cond_count"] = static_cast<double>(false_hit_wc);
        out.scalars["first_root_fwd_p50"] = detail::quantile_sorted(fwd_errs, 0.50);
        out.scalars["first_root_fwd_p90"] = detail::quantile_sorted(fwd_errs, 0.90);
        out.scalars["first_root_fwd_p99"] = detail::quantile_sorted(fwd_errs, 0.99);
        out.scalars["first_root_fwd_max"] = fwd_errs.empty() ? 0.0 : fwd_errs.back();
        out.scalars["first_root_bwd_p50"] = detail::quantile_sorted(bwd_errs, 0.50);
        out.scalars["first_root_bwd_p90"] = detail::quantile_sorted(bwd_errs, 0.90);
        out.scalars["first_root_bwd_p99"] = detail::quantile_sorted(bwd_errs, 0.99);
        out.scalars["first_root_bwd_max"] = bwd_errs.empty() ? 0.0 : bwd_errs.back();
        out.scalars["non_finite_count"] = static_cast<double>(non_finite);
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double fm = 0.0, fm_wc = 0.0, fh = 0.0, fh_wc = 0.0, nf = 0.0, fmax = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto add = [&](const char* k, double& dst) {
                auto it = d.scalars.find(k);
                if (it != d.scalars.end()) dst += it->second;
            };
            add("false_miss_count", fm);
            add("false_miss_well_cond_count", fm_wc);
            add("false_hit_count", fh);
            add("false_hit_well_cond_count", fh_wc);
            add("non_finite_count", nf);
            auto it = d.scalars.find("first_root_fwd_max");
            if (it != d.scalars.end() && it->second > fmax) fmax = it->second;
        }
        out.scalars["false_miss_count"] = fm;
        out.scalars["false_miss_well_cond_count"] = fm_wc;
        out.scalars["false_hit_count"] = fh;
        out.scalars["false_hit_well_cond_count"] = fh_wc;
        out.scalars["first_root_fwd_max"] = fmax;
        out.scalars["non_finite_count"] = nf;
    }
};

// ---------------- 4. CertificationSoundnessEvaluator (Bini-Fiorentino Theorem 2.1) ----------------

class CertificationSoundnessEvaluator : public IEvaluator {
public:
    std::string name() const override { return "CertificationSoundnessEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool coeff_downcast) const override {
        // Disabled automatically under coeff downcast or oracle-free procedural shards
        return !ds.oracle_roots_dd.empty() && resp.has_certification && !coeff_downcast;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        std::size_t N = ds.num_polys();
        std::size_t false_certs = 0, rouche_fails = 0, total_roots = 0, cert_roots = 0, escalated = 0;
        std::vector<double> tightness;

        for (std::size_t i = 0; i < N; ++i) {
            std::size_t D = ds.records[i].degree;
            std::size_t r0 = ds.poly_root_index[i];
            std::size_t resp_r0 = resp.root_offsets[i];
            const auto* z = resp.poly_roots(i);
            const auto* ref = ds.oracle_roots_dd.data() + r0;

            std::vector<std::size_t> cert_idx;
            bool any_uncert = false;
            for (std::size_t r = 0; r < D; ++r) {
                ++total_roots;
                auto st = resp.root_status[resp_r0 + r];
                if (st == RootStatus::ISOLATED || st == RootStatus::CLUSTER) {
                    ++cert_roots;
                    cert_idx.push_back(r);
                } else {
                    any_uncert = true;
                }
            }
            if (any_uncert) ++escalated;
            if (cert_idx.empty()) continue;

            // Build bipartite inclusion graph per Bini-Fiorentino (2000) Theorem 2.1:
            // - ISOLATED disk r contains oracle root j iff |z_r - ref_j| <= r_r + r_oracle_j.
            // - CLUSTER component C of size k contains k roots in the UNION of its disks:
            //   every member u in C connects to every oracle root j inside ANY disk of C.
            int n_left = static_cast<int>(cert_idx.size());
            int n_right = static_cast<int>(D);
            std::vector<std::vector<int>> adj(cert_idx.size());
            std::map<int, std::vector<std::size_t>> cluster_members;

            for (std::size_t u = 0; u < cert_idx.size(); ++u) {
                std::size_t r = cert_idx[u];
                double rad = resp.radii[resp_r0 + r];
                if (!std::isfinite(rad) || rad < 0.0) {
                    ++false_certs;
                    failures.add(ds, i, name(), "Certified root has invalid/negative radius");
                    continue;
                }
                double best_dist = std::numeric_limits<double>::infinity();
                constexpr double kDd106QuantEps = 4.0 * 2.465190328815662e-32; // 4 * 2^-105 (DD106 oracle projection bound)
                for (std::size_t j = 0; j < D; ++j) {
                    double orad = ds.oracle_radii.empty() ? 0.0 : ds.oracle_radii[r0 + j];
                    double dd_quant_pad = kDd106QuantEps * dd_abs(ref[j]);
                    double dist = dd_dist(ref[j], z[r]);
                    if (dist < best_dist) best_dist = dist;
                    if (dist <= rad + orad + dd_quant_pad) {
                        adj[u].push_back(static_cast<int>(j));
                    }
                }
                if (resp.root_status[resp_r0 + r] == RootStatus::CLUSTER && resp.cluster_ids[resp_r0 + r] >= 0) {
                    cluster_members[resp.cluster_ids[resp_r0 + r]].push_back(u);
                } else {
                    if (adj[u].empty()) {
                        ++false_certs;
                        failures.add(ds, i, name(),
                                     "False certification: isolated disk radius=" + detail::fmt_sci(rad) +
                                     " < min dist=" + detail::fmt_sci(best_dist));
                    } else if (best_dist > 0.0) {
                        tightness.push_back(rad / best_dist);
                    }
                }
            }
            // Merge union adjacency for each CLUSTER connected component
            for (const auto& kv : cluster_members) {
                std::vector<int> union_targets;
                for (std::size_t u : kv.second) {
                    union_targets.insert(union_targets.end(), adj[u].begin(), adj[u].end());
                }
                std::sort(union_targets.begin(), union_targets.end());
                union_targets.erase(std::unique(union_targets.begin(), union_targets.end()), union_targets.end());
                if (union_targets.size() < kv.second.size()) {
                    ++false_certs;
                    failures.add(ds, i, name(),
                                 "Cluster union contains " + std::to_string(union_targets.size()) +
                                 " < " + std::to_string(kv.second.size()) + " oracle roots");
                }
                for (std::size_t u : kv.second) {
                    // Element-wise copy avoids a GCC 13 -Werror=stringop-overflow false positive
                    // inside std::vector<int>::operator= when inlined.
                    adj[u].clear();
                    adj[u].reserve(union_targets.size());
                    for (int t : union_targets) adj[u].push_back(t);
                }
            }
            int matched = detail::max_bipartite_matching(n_left, n_right, adj);
            if (matched < n_left) {
                ++rouche_fails;
                failures.add(ds, i, name(),
                             "Rouche bijection failure: matched " + std::to_string(matched) +
                             " / " + std::to_string(n_left) + " certified disks");
            }
        }
        std::sort(tightness.begin(), tightness.end());
        out.scalars["false_certifications"] = static_cast<double>(false_certs);
        out.scalars["rouche_bijection_failures"] = static_cast<double>(rouche_fails);
        out.scalars["certification_rate"] = total_roots > 0 ? static_cast<double>(cert_roots) / static_cast<double>(total_roots) : 1.0;
        out.scalars["radius_tightness_median"] = detail::quantile_sorted(tightness, 0.50);
        out.scalars["uncertified_poly_rate"] = N > 0 ? static_cast<double>(escalated) / static_cast<double>(N) : 0.0;
        out.scalars["escalation_rate"] = resp.has_dd_escalated
            ? (N > 0 ? static_cast<double>(resp.dd_escalated_polys) / static_cast<double>(N) : 0.0)
            : out.scalars["uncertified_poly_rate"];
        if (resp.has_dd_escalated) {
            out.scalars["dd_escalation_rate"] = N > 0 ? static_cast<double>(resp.dd_escalated_polys) / static_cast<double>(N) : 0.0;
        }
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double fc = 0.0, rf = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto it = d.scalars.find("false_certifications");
            if (it != d.scalars.end()) fc += it->second;
            auto it2 = d.scalars.find("rouche_bijection_failures");
            if (it2 != d.scalars.end()) rf += it2->second;
        }
        out.scalars["false_certifications"] = fc;
        out.scalars["rouche_bijection_failures"] = rf;
    }
};

// ---------------- 5. DiagnosticsCalibrationEvaluator ----------------

class DiagnosticsCalibrationEvaluator : public IEvaluator {
public:
    std::string name() const override { return "DiagnosticsCalibrationEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return !ds.oracle_roots_dd.empty() && resp.has_diagnostics;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector&) const override {
        std::size_t N = ds.num_polys();
        std::vector<double> kappa_errs;
        double eta_rel_max = 0.0;
        std::size_t bound_ok = 0, bound_tot = 0;
        bool has_kappa = !ds.oracle_kappa.empty();
        constexpr double eps_m = 2.220446049250313e-16;

        for (std::size_t i = 0; i < N; ++i) {
            std::size_t D = ds.records[i].degree;
            std::size_t r0 = ds.poly_root_index[i];
            std::size_t rr0 = resp.root_offsets[i];
            const auto* z = resp.poly_roots(i);
            const auto* ref = ds.oracle_roots_dd.data() + r0;
            auto matched = detail::exact_min_bottleneck_match(z, ref, D, false);

            for (std::size_t r = 0; r < D; ++r) {
                double reported_k = resp.cond[rr0 + r];
                double reported_b = resp.berr[rr0 + r];
                if (std::isfinite(reported_b)) {
                    std::size_t c0 = ds.poly_coeff_index[i];
                    double true_b = ds.header.is_complex_coeffs
                        ? detail::normwise_bwd_err(ds.coeffs_cmplx_f64.data() + c0, D, z[r])
                        : detail::normwise_bwd_err(ds.coeffs_real_f64.data() + c0, D, z[r]);
                    double rel = std::fabs(reported_b - true_b) / std::max(1e-16, true_b);
                    if (rel > eta_rel_max) eta_rel_max = rel;
                }
                int j = matched.second[r];
                if (j >= 0 && std::isfinite(reported_k)) {
                    if (has_kappa) {
                        double ok = std::max(1.0, ds.oracle_kappa[r0 + static_cast<std::size_t>(j)]);
                        kappa_errs.push_back(std::fabs(reported_k - ok) / ok);
                    }
                    double fe = dd_dist(ref[j], z[r]) / std::max(1.0, dd_abs(ref[j]));
                    double b_use = std::isfinite(reported_b) ? reported_b : eps_m;
                    ++bound_tot;
                    if (fe <= 100.0 * std::max(1.0, reported_k) * std::max(b_use, eps_m) + 1e-14) {
                        ++bound_ok;
                    }
                }
            }
        }
        std::sort(kappa_errs.begin(), kappa_errs.end());
        out.scalars["kappa_rel_err_median"] = detail::quantile_sorted(kappa_errs, 0.50);
        out.scalars["eta_rel_err_max"] = eta_rel_max;
        out.scalars["bound_consistency_rate"] = bound_tot > 0 ? static_cast<double>(bound_ok) / static_cast<double>(bound_tot) : 1.0;
    }

    void aggregate(const std::vector<DatasetMetrics>&, AggregateMetrics&) const override {}
};

// ---------------- 6. WarmStartEvaluator (auto when max T > 1) ----------------

class WarmStartEvaluator : public IEvaluator {
public:
    std::string name() const override { return "WarmStartEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse&, bool) const override {
        return ds.header.dataset_kind == DatasetKind::SEQUENCE || ds.header.uniform_steps > 1;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        double max_drift = 0.0;
        std::size_t miss_violations = 0;
        for (std::size_t m = 0; m < ds.num_lanes(); ++m) {
            std::size_t beg = ds.lane_offsets[m];
            std::size_t end = ds.lane_offsets[m + 1];
            if (end <= beg) continue;
            double b0 = detail::poly_bwd_err_max(ds, beg, resp.poly_roots(beg));
            for (std::size_t i = beg + 1; i < end; ++i) {
                double bt = detail::poly_bwd_err_max(ds, i, resp.poly_roots(i));
                double drift = bt - b0;
                if (drift > max_drift) max_drift = drift;
                if (resp.has_warm_hits && resp.warm_hit_mask[i] == 0 && bt > 1e-10) {
                    ++miss_violations;
                    failures.add(ds, i, name(), "Warm miss fallback had bwd_err=" + std::to_string(bt));
                }
            }
        }
        out.scalars["warm_hit_rate_pct"] = resp.warm_stats.hit_rate_pct();
        out.scalars["step_drift_max"] = max_drift;
        out.scalars["miss_safety_violations"] = static_cast<double>(miss_violations);
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double mv = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto it = d.scalars.find("miss_safety_violations");
            if (it != d.scalars.end()) mv += it->second;
        }
        out.scalars["miss_safety_violations"] = mv;
    }
};

// ---------------- 7. PerformanceEvaluator ----------------

class PerformanceEvaluator : public IEvaluator {
public:
    std::string name() const override { return "PerformanceEvaluator"; }
    bool supports(const LoadedDataset&, const SolverMetadata&, const MultiLaneResponse&, bool) const override {
        return true;
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse&,
                          const TimingStats& timing, DatasetMetrics& out, FailureCollector&) const override {
        out.timing = timing;
        out.scalars["ns_per_poly_median"] = timing.ns_per_poly_median;
        out.scalars["ns_per_poly_p50"] = timing.ns_per_poly_median;
        out.scalars["ns_per_poly_p90"] = timing.ns_per_poly_p90;
        out.scalars["ns_per_poly_p99"] = timing.ns_per_poly_p99;
        out.scalars["ns_per_poly_iqr"] = timing.ns_per_poly_iqr;
        out.scalars["ns_per_poly_min"] = timing.ns_per_poly_min;
        out.scalars["mpolys_per_sec"] = timing.mpolys_per_sec;
        out.scalars["timed_window_ms"] = timing.timed_window_ms;
        out.scalars["inner_iters"] = static_cast<double>(timing.inner_iters);
        out.scalars["working_set_bytes"] = static_cast<double>(timing.working_set_bytes);
        const double total_iters = static_cast<double>(std::max(1, timing.repeats)) *
                                   static_cast<double>(std::max(1, timing.inner_iters));
        out.scalars["soak_iterations"] = total_iters;
        out.scalars["soak_total_polys"] = total_iters * static_cast<double>(ds.num_polys());
        out.scalars["soak_elapsed_ms"] = timing.timed_window_ms;
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        std::vector<double> ns;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            if (d.timing.ns_per_poly_median > 0.0) ns.push_back(d.timing.ns_per_poly_median);
        }
        std::sort(ns.begin(), ns.end());
        out.scalars["ns_per_poly_median"] = detail::quantile_sorted(ns, 0.50);
    }
};

// ---------------- 8. ProceduralGraphicsSanityEvaluator (oracle-free FIRST_ROOT / REAL_INTERVAL) ----------------

class ProceduralGraphicsSanityEvaluator : public IEvaluator {
public:
    std::string name() const override { return "ProceduralGraphicsSanityEvaluator"; }
    bool supports(const LoadedDataset& ds, const SolverMetadata&, const MultiLaneResponse& resp, bool) const override {
        return ds.oracle_roots_dd.empty() && !ds.header.is_complex_coeffs &&
               (resp.has_first_root || resp.has_interval_roots ||
                resp.eval_mode == EvalMode::FIRST_ROOT || resp.eval_mode == EvalMode::REAL_INTERVAL);
    }

    void evaluate_dataset(const LoadedDataset& ds, const MultiLaneResponse& resp,
                          const TimingStats&, DatasetMetrics& out, FailureCollector& failures) const override {
        const std::size_t N = ds.num_polys();
        const double tmin = resp.interval_min;
        const double tmax = resp.interval_max;
        const double tol_bnd = 1e-6 * std::max(1.0, std::max(std::fabs(tmin), std::fabs(tmax)));
        std::size_t non_finite = 0, out_of_bounds = 0, hits = 0;
        std::vector<double> bwd_errs;
        bwd_errs.reserve(N);

        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t D = ds.records[i].degree;
            const std::size_t c0 = ds.poly_coeff_index[i];
            if (resp.has_first_root) {
                if (resp.hit_mask[i]) {
                    ++hits;
                    double t = resp.first_root[i];
                    if (!std::isfinite(t)) {
                        ++non_finite;
                        failures.add(ds, i, name(), "Non-finite procedural first_root");
                    } else if (t < tmin - tol_bnd || t > tmax + tol_bnd) {
                        ++out_of_bounds;
                        failures.add(ds, i, name(), "Out-of-bounds procedural first_root=" + std::to_string(t));
                    } else {
                        bwd_errs.push_back(detail::normwise_bwd_err(
                            ds.coeffs_real_f64.data() + c0, D, std::complex<double>(t, 0.0)));
                    }
                }
            } else if (resp.has_nreal) {
                int nr = resp.nreal[i];
                if (nr < 0 || static_cast<std::size_t>(nr) > D) {
                    ++non_finite;
                    failures.add(ds, i, name(), "Invalid nreal=" + std::to_string(nr));
                    continue;
                }
                if (nr > 0) ++hits;
                const auto* z = resp.poly_roots(i);
                for (int r = 0; r < nr; ++r) {
                    double x = z[r].real();
                    if (!std::isfinite(x)) {
                        ++non_finite;
                        failures.add(ds, i, name(), "Non-finite procedural interval root");
                    } else if (x < tmin - tol_bnd || x > tmax + tol_bnd) {
                        ++out_of_bounds;
                        failures.add(ds, i, name(), "Out-of-bounds procedural interval root=" + std::to_string(x));
                    } else {
                        bwd_errs.push_back(detail::normwise_bwd_err(
                            ds.coeffs_real_f64.data() + c0, D, std::complex<double>(x, 0.0)));
                    }
                }
            }
        }
        std::sort(bwd_errs.begin(), bwd_errs.end());
        out.scalars["non_finite_count"] = static_cast<double>(non_finite);
        out.scalars["out_of_bounds_count"] = static_cast<double>(out_of_bounds);
        out.scalars["procedural_hit_rate"] = N > 0 ? static_cast<double>(hits) / static_cast<double>(N) : 0.0;
        out.scalars["bwd_median"] = detail::quantile_sorted(bwd_errs, 0.50);
        out.scalars["bwd_p99"] = detail::quantile_sorted(bwd_errs, 0.99);
        out.scalars["bwd_p999"] = detail::quantile_sorted(bwd_errs, 0.999);
        out.scalars["bwd_max"] = bwd_errs.empty() ? 0.0 : bwd_errs.back();
    }

    void aggregate(const std::vector<DatasetMetrics>& per_dataset, AggregateMetrics& out) const override {
        double nf = 0.0, oob = 0.0, bm = 0.0;
        for (const auto& d : per_dataset) {
            if (d.skipped) continue;
            auto i1 = d.scalars.find("non_finite_count");
            if (i1 != d.scalars.end()) nf += i1->second;
            auto i2 = d.scalars.find("out_of_bounds_count");
            if (i2 != d.scalars.end()) oob += i2->second;
            auto i3 = d.scalars.find("bwd_max");
            if (i3 != d.scalars.end() && i3->second > bm) bm = i3->second;
        }
        out.scalars["non_finite_count"] = nf;
        out.scalars["out_of_bounds_count"] = oob;
        out.scalars["bwd_max"] = bm;
    }
};

} // namespace polybench
