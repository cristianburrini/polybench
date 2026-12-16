#pragma once
// SPDX-License-Identifier: MIT
// polybench: Execution orchestration, precision-tier checks, pre-timed view prep,
// timing loop, declarative GatePolicy, and automatic 1-case .pbench repro export.

#include "evaluators.hpp"
#include "generators.hpp"
#include "manifest.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace polybench {

struct GatePolicy {
    double max_bwd_err = -1.0;            // disabled if < 0
    double max_bwd_p999 = -1.0;
    double max_fwd_err = -1.0;
    double max_fwd_p999 = -1.0;
    double max_non_finite = 0.0;          // default: 0 non-finite roots allowed
    double max_false_certifications = 0.0;// default: 0 false certifications allowed
    double max_rouche_failures = 0.0;     // default: 0 Rouché bijection failures allowed
    double min_nreal_match_rate = -1.0;
    double min_warm_hit_rate_pct = -1.0;
    double max_false_misses = -1.0;
    double max_false_hits = -1.0;

    bool evaluate(const DatasetMetrics& m, std::string& reason_out) const {
        auto check_le = [&](const char* key, double lim) -> bool {
            if (lim < 0.0) return true;
            auto it = m.scalars.find(key);
            if (it == m.scalars.end()) return true;
            if (!std::isfinite(it->second) || it->second > lim) {
                reason_out = std::string(key) + "=" + std::to_string(it->second) + " > " + std::to_string(lim);
                return false;
            }
            return true;
        };
        auto check_ge = [&](const char* key, double lim) -> bool {
            if (lim < 0.0) return true;
            auto it = m.scalars.find(key);
            if (it == m.scalars.end()) return true;
            if (!std::isfinite(it->second) || it->second < lim) {
                reason_out = std::string(key) + "=" + std::to_string(it->second) + " < " + std::to_string(lim);
                return false;
            }
            return true;
        };

        if (!check_le("non_finite_count", max_non_finite)) return false;
        if (!check_le("false_certifications", max_false_certifications)) return false;
        if (!check_le("rouche_bijection_failures", max_rouche_failures)) return false;
        if (!check_le("bwd_max", max_bwd_err)) return false;
        if (!check_le("bwd_p999", max_bwd_p999)) return false;
        if (!m.coeff_downcast_mode) {
            if (!check_le("fwd_max", max_fwd_err)) return false;
            if (!check_le("fwd_p999", max_fwd_p999)) return false;
        }
        if (!check_ge("nreal_exact_match_rate", min_nreal_match_rate)) return false;
        if (!check_ge("warm_hit_rate_pct", min_warm_hit_rate_pct)) return false;
        if (!check_le("false_miss_well_cond_count", max_false_misses)) return false;
        if (!check_le("false_hit_well_cond_count", max_false_hits)) return false;
        return true;
    }
};

struct RunConfig {
    SamplingConfig sampling;
    EvalMode eval_mode = EvalMode::STANDARD;
    EvalOptions eval_options;
    bool allow_coeff_downcast = false;
    int bench_warmup = 1;
    int bench_repeats = 3;
    double min_bench_ms = 0.0; // Minimum total timed window in ms across repeats (0 = single call/repeat)
    std::string repro_dir; // if non-empty, export failing cases as 1-lane .pbench files
    GatePolicy default_gate;
};

struct SolverReport {
    SolverMetadata metadata;
    std::vector<DatasetMetrics> datasets;
    std::map<std::string, AggregateMetrics> by_tag;
    AggregateMetrics global;
    std::vector<FailureRecord> failures;
    bool passed = true;
};

struct BenchmarkReport {
    std::uint64_t seed = 0;
    std::string mode = "full";
    std::vector<SolverReport> solvers;
    bool all_passed() const {
        for (const auto& s : solvers) if (!s.passed) return false;
        return true;
    }
};

class Runner {
public:
    Runner() { add_default_evaluators(); }

    void clear_evaluators() { evaluators_.clear(); }

    void add_evaluator(std::shared_ptr<IEvaluator> ev) {
        evaluators_.push_back(std::move(ev));
    }

    void add_default_evaluators() {
        evaluators_.clear();
        evaluators_.push_back(std::make_shared<ForwardAccuracyEvaluator>());
        evaluators_.push_back(std::make_shared<BackwardStabilityEvaluator>());
        evaluators_.push_back(std::make_shared<RealRootEvaluator>());
        evaluators_.push_back(std::make_shared<IntervalRealRootEvaluator>());
        evaluators_.push_back(std::make_shared<FirstRootEvaluator>());
        evaluators_.push_back(std::make_shared<CertificationSoundnessEvaluator>());
        evaluators_.push_back(std::make_shared<DiagnosticsCalibrationEvaluator>());
        evaluators_.push_back(std::make_shared<WarmStartEvaluator>());
        evaluators_.push_back(std::make_shared<ProceduralGraphicsSanityEvaluator>());
        evaluators_.push_back(std::make_shared<PerformanceEvaluator>());
    }

    static std::uint64_t estimate_working_set_bytes(const LoadedDataset& ds,
                                                    const SolverMetadata& meta,
                                                    EvalMode eval_mode) {
        std::uint64_t elem_b = (meta.coeff_type == NumericType::FP32) ? 4u : 8u;
        std::uint64_t coeff_mult = ds.header.is_complex_coeffs ? 2u : 1u;
        std::uint64_t in_bytes = ds.header.total_coeffs * elem_b * coeff_mult;
        std::uint64_t out_bytes = 0;
        if (eval_mode == EvalMode::FIRST_ROOT) {
            out_bytes = static_cast<std::uint64_t>(ds.num_polys()) * (elem_b + 1u);
        } else if (eval_mode == EvalMode::REAL_ONLY || eval_mode == EvalMode::REAL_INTERVAL) {
            out_bytes = ds.header.total_roots * elem_b + static_cast<std::uint64_t>(ds.num_polys()) * 4u;
        } else {
            out_bytes = ds.header.total_roots * elem_b * 2u;
        }
        return in_bytes + out_bytes;
    }

    SolverReport run_solver(ISolverAdapter& adapter,
                            const std::vector<LoadedDataset>& datasets,
                            const RunConfig& cfg = {}) const {
        SolverReport rep;
        rep.metadata = adapter.metadata();
        FailureCollector fc;

        for (const auto& raw_ds : datasets) {
            LoadedDataset ds = apply_sampling(raw_ds, cfg.sampling);
            DatasetMetrics dm;
            dm.dataset_id = ds.meta.dataset_id;
            dm.tags = ds.meta.tags;
            dm.count = ds.num_polys();
            dm.lanes = ds.num_lanes();

            if (ds.num_polys() == 0) {
                dm.skipped = true;
                dm.skip_reason = "No matching cases after filtering";
                rep.datasets.push_back(std::move(dm));
                continue;
            }

            // Domain compatibility check
            if (ds.header.is_complex_coeffs && !(rep.metadata.caps & CAP_COMPLEX_COEFFS)) {
                dm.skipped = true;
                dm.skip_reason = "Solver does not support complex coefficients";
                rep.datasets.push_back(std::move(dm));
                continue;
            }

            // 3-Tier Precision Compatibility Check (coeff_exact_bits vs solver.precision_bits)
            // precision_bits == 0 means dynamic arbitrary-precision MP solver (handles all tiers)
            bool coeff_downcast = false;
            if (rep.metadata.precision_bits > 0) {
                bool needs_higher = (ds.header.coeff_exact_bits == 0) ||
                                    (static_cast<int>(ds.header.coeff_exact_bits) > rep.metadata.precision_bits);
                if (needs_higher) {
                    if (!cfg.allow_coeff_downcast) {
                        dm.skipped = true;
                        dm.skip_reason = "Precision mismatch: shard requires coeff_exact_bits=" +
                            std::to_string(ds.header.coeff_exact_bits) + " > solver precision_bits=" +
                            std::to_string(rep.metadata.precision_bits) + " (pass allow_coeff_downcast to run bwd-only)";
                        rep.datasets.push_back(std::move(dm));
                        continue;
                    }
                    coeff_downcast = true;
                }
            }
            dm.coeff_downcast_mode = coeff_downcast;

            // Pre-timed view preparation (NEVER billed to solver timer)
            MultiLaneRequest req = MultiLaneRequest::prepare_from_dataset(
                ds, rep.metadata.coeff_type, rep.metadata.preferred_layout,
                cfg.eval_mode, cfg.eval_options);
            MultiLaneResponse resp;
            resp.allocate_for(req);
            adapter.prepare(req);

            // Warmup runs
            SolveStatus st = SolveStatus::OK;
            for (int w = 0; w < cfg.bench_warmup; ++w) {
                st = adapter.solve(req, resp);
                if (st != SolveStatus::OK) break;
            }
            if (st != SolveStatus::OK) {
                dm.skipped = (st == SolveStatus::UNSUPPORTED);
                dm.passed = (st == SolveStatus::UNSUPPORTED);
                dm.skip_reason = (st == SolveStatus::UNSUPPORTED) ? "Adapter returned UNSUPPORTED" : "Adapter returned ERROR";
                if (!dm.passed) rep.passed = false;
                rep.datasets.push_back(std::move(dm));
                continue;
            }

            // Timed measurement loop strictly around adapter.solve(req, resp)
            int reps = std::max(1, cfg.bench_repeats);
            int inner_iters = 1;
            volatile double sink = 0.0;
            if (cfg.min_bench_ms > 0.0) {
                const double target_per_rep_ms = cfg.min_bench_ms / static_cast<double>(reps);
                const double cal_goal_ms = std::min(10.0, std::max(1.0, target_per_rep_ms * 0.25));
                int cal_iters = 1;
                double cal_ms = 0.0;
                while (cal_iters < 10000000) {
                    auto ct0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < cal_iters; ++it) {
                        st = adapter.solve(req, resp);
                        if (resp.has_first_root && !resp.first_root.empty()) sink += resp.first_root[0];
                        else if (!resp.roots.empty()) sink += resp.roots[0].real();
                    }
                    auto ct1 = std::chrono::steady_clock::now();
                    cal_ms = std::chrono::duration<double, std::milli>(ct1 - ct0).count();
                    if (cal_ms >= cal_goal_ms) break;
                    cal_iters *= 2;
                }
                if (cal_ms < target_per_rep_ms) {
                    double needed = std::ceil(static_cast<double>(cal_iters) * (target_per_rep_ms / std::max(cal_ms, 1e-4)));
                    inner_iters = static_cast<int>(std::min(needed, 20000000.0));
                    if (inner_iters < 1) inner_iters = 1;
                } else {
                    inner_iters = cal_iters;
                }
            }
            std::vector<double> ns_samples;
            ns_samples.reserve(static_cast<std::size_t>(reps));
            double total_window_ms = 0.0;
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < inner_iters; ++it) {
                    st = adapter.solve(req, resp);
                    if (resp.has_first_root && !resp.first_root.empty()) sink += resp.first_root[0];
                    else if (!resp.roots.empty()) sink += resp.roots[0].real();
                }
                auto t1 = std::chrono::steady_clock::now();
                double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
                total_window_ms += ns * 1e-6;
                ns_samples.push_back(ns / (static_cast<double>(ds.num_polys()) * static_cast<double>(inner_iters)));
            }
            (void)sink;
            std::sort(ns_samples.begin(), ns_samples.end());
            TimingStats ts;
            ts.repeats = reps;
            ts.inner_iters = inner_iters;
            ts.timed_window_ms = total_window_ms;
            ts.working_set_bytes = estimate_working_set_bytes(ds, rep.metadata, cfg.eval_mode);
            ts.ns_per_poly_min = ns_samples.front();
            ts.ns_per_poly_median = detail::quantile_sorted(ns_samples, 0.50);
            ts.ns_per_poly_p90 = detail::quantile_sorted(ns_samples, 0.90);
            ts.ns_per_poly_p99 = detail::quantile_sorted(ns_samples, 0.99);
            ts.ns_per_poly_iqr = detail::quantile_sorted(ns_samples, 0.75) - detail::quantile_sorted(ns_samples, 0.25);
            ts.mpolys_per_sec = ts.ns_per_poly_median > 0.0 ? (1000.0 / ts.ns_per_poly_median) : 0.0;

            std::size_t fails_before = fc.items.size();
            for (const auto& ev : evaluators_) {
                if (ev->supports(ds, rep.metadata, resp, coeff_downcast)) {
                    ev->evaluate_dataset(ds, resp, ts, dm, fc);
                }
            }

            std::string gate_reason;
            if (!cfg.default_gate.evaluate(dm, gate_reason)) {
                dm.passed = false;
                rep.passed = false;
                if (fc.items.size() == fails_before && ds.num_polys() > 0) {
                    fc.add(ds, 0, "GatePolicy", gate_reason);
                }
            }

            // Auto-export 1-lane .pbench repro shards for any new failures in this dataset
            if (!cfg.repro_dir.empty()) {
                for (std::size_t fi = fails_before; fi < fc.items.size(); ++fi) {
                    std::string safe = fc.items[fi].case_id;
                    for (char& ch : safe) {
                        if (ch == '/' || ch == '\\' || ch == ':' || ch == ' ') ch = '_';
                    }
                    std::string rpath = cfg.repro_dir + "/repro_" + safe + ".pbench";
                    auto repro_ds = ds.subset_lanes({fc.items[fi].lane});
                    PbenchWriter::write_file(rpath, repro_ds);
                    fc.items[fi].repro_path = rpath;
                }
            }

            rep.datasets.push_back(std::move(dm));
        }

        // Global & by-tag aggregation
        for (const auto& ev : evaluators_) {
            ev->aggregate(rep.datasets, rep.global);
        }
        std::map<std::string, std::vector<DatasetMetrics>> tag_buckets;
        for (const auto& dm : rep.datasets) {
            if (dm.skipped) continue;
            for (const auto& tg : dm.tags) tag_buckets[tg].push_back(dm);
        }
        for (const auto& kv : tag_buckets) {
            AggregateMetrics agg;
            for (const auto& ev : evaluators_) ev->aggregate(kv.second, agg);
            rep.by_tag[kv.first] = std::move(agg);
        }
        rep.failures = std::move(fc.items);
        return rep;
    }

    BenchmarkReport compare(const std::vector<ISolverAdapter*>& adapters,
                            const std::vector<LoadedDataset>& datasets,
                            const RunConfig& cfg = {}) const {
        BenchmarkReport br;
        br.seed = cfg.sampling.seed;
        br.mode = (cfg.sampling.mode == SamplingMode::FULL) ? "full" : "sample";
        for (auto* a : adapters) {
            br.solvers.push_back(run_solver(*a, datasets, cfg));
        }
        return br;
    }

    // Bounded-RAM streaming execution: loads ONE shard (.pbench / .pbench.gz) at a time,
    // runs all adapters on it, collects metrics & failure repros, and releases memory before
    // moving to the next shard. Produces metrics bit-identical to compare().
    BenchmarkReport compare_streaming(const DatasetStore& store,
                                      const std::vector<ManifestDataset>& entries,
                                      const std::vector<ISolverAdapter*>& adapters,
                                      const RunConfig& cfg = {}) const {
        BenchmarkReport br;
        br.seed = cfg.sampling.seed;
        br.mode = (cfg.sampling.mode == SamplingMode::FULL) ? "full" : "sample";
        br.solvers.resize(adapters.size());
        for (std::size_t si = 0; si < adapters.size(); ++si) {
            br.solvers[si].metadata = adapters[si]->metadata();
            br.solvers[si].passed = true;
        }

        for (const auto& entry : entries) {
            LoadedDataset raw_ds = store.load_entry(entry);
            std::vector<LoadedDataset> single;
            single.push_back(std::move(raw_ds));
            for (std::size_t si = 0; si < adapters.size(); ++si) {
                SolverReport part = run_solver(*adapters[si], single, cfg);
                auto& dst = br.solvers[si];
                if (!part.passed) dst.passed = false;
                for (auto& dm : part.datasets) dst.datasets.push_back(std::move(dm));
                for (auto& f : part.failures) {
                    if (dst.failures.size() < 200) dst.failures.push_back(std::move(f));
                }
            }
        }

        // Recompute global & by_tag aggregates across all streamed shards
        for (auto& rep : br.solvers) {
            rep.global.scalars.clear();
            rep.by_tag.clear();
            for (const auto& ev : evaluators_) ev->aggregate(rep.datasets, rep.global);
            std::map<std::string, std::vector<DatasetMetrics>> tag_buckets;
            for (const auto& dm : rep.datasets) {
                if (dm.skipped) continue;
                for (const auto& tg : dm.tags) tag_buckets[tg].push_back(dm);
            }
            for (const auto& kv : tag_buckets) {
                AggregateMetrics agg;
                for (const auto& ev : evaluators_) ev->aggregate(kv.second, agg);
                rep.by_tag[kv.first] = std::move(agg);
            }
        }
        return br;
    }

    // Chunked procedural soak execution: generates bounded-RAM chunks of ProceduralSpec
    // across total_lanes (zero disk footprint), runs all adapters & evaluators per chunk,
    // and aggregates into one BenchmarkReport (auto-exporting any failing polynomial to repro_dir).
    BenchmarkReport run_procedural_soak(const std::vector<ISolverAdapter*>& adapters,
                                        const ProceduralSpec& spec,
                                        std::size_t chunk_lanes = 65536,
                                        const RunConfig& cfg = {}) const {
        BenchmarkReport br;
        br.seed = spec.seed;
        br.mode = "procedural_soak";
        br.solvers.resize(adapters.size());
        for (std::size_t si = 0; si < adapters.size(); ++si) {
            br.solvers[si].metadata = adapters[si]->metadata();
            br.solvers[si].passed = true;
        }

        const std::size_t step_lanes = std::max<std::size_t>(1, chunk_lanes);
        for (std::size_t off = 0; off < spec.count; off += step_lanes) {
            ProceduralSpec chunk = spec;
            chunk.lane_offset = spec.lane_offset + off;
            chunk.count = std::min(step_lanes, spec.count - off);
            std::vector<LoadedDataset> single;
            single.push_back(generate_procedural_dataset(chunk));
            if (spec.count > step_lanes) {
                single[0].meta.dataset_id += "_chunk" + std::to_string(off / step_lanes);
            }
            for (std::size_t si = 0; si < adapters.size(); ++si) {
                SolverReport part = run_solver(*adapters[si], single, cfg);
                auto& dst = br.solvers[si];
                if (!part.passed) dst.passed = false;
                for (auto& dm : part.datasets) dst.datasets.push_back(std::move(dm));
                for (auto& f : part.failures) {
                    if (dst.failures.size() < 200) dst.failures.push_back(std::move(f));
                }
            }
        }

        for (auto& rep : br.solvers) {
            rep.global.scalars.clear();
            rep.by_tag.clear();
            for (const auto& ev : evaluators_) ev->aggregate(rep.datasets, rep.global);
            std::map<std::string, std::vector<DatasetMetrics>> tag_buckets;
            for (const auto& dm : rep.datasets) {
                if (dm.skipped) continue;
                for (const auto& tg : dm.tags) tag_buckets[tg].push_back(dm);
            }
            for (const auto& kv : tag_buckets) {
                AggregateMetrics agg;
                for (const auto& ev : evaluators_) ev->aggregate(kv.second, agg);
                rep.by_tag[kv.first] = std::move(agg);
            }
        }
        return br;
    }

private:
    std::vector<std::shared_ptr<IEvaluator>> evaluators_;
};

} // namespace polybench
