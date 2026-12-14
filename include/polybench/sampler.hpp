#pragma once
// SPDX-License-Identifier: MIT
// polybench: Deterministic SplitMix64 lane-safe stratified sampler & case_id filtering.

#include "reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

namespace polybench {

enum class SamplingMode : std::uint8_t {
    FULL = 0,
    STRATIFIED = 1
};

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

struct SamplingConfig {
    SamplingMode mode = SamplingMode::FULL;
    std::uint64_t seed = 0x20261213ULL;
    double fraction = 0.0;        // if > 0, sample ceil(fraction * L) lanes
    std::size_t per_dataset = 0;  // if > 0, sample min(L, per_dataset) lanes (overrides default_sample_count)
    std::vector<std::string> case_id_filter; // optional exact case_id filter(s)
};

inline std::vector<std::size_t> select_lanes_for_dataset(const LoadedDataset& ds,
                                                         const SamplingConfig& cfg) {
    std::size_t L = ds.num_lanes();
    if (L == 0) return {};

    // Explicit --case filter takes priority (selects every lane containing a matching case_id)
    if (!cfg.case_id_filter.empty()) {
        std::unordered_set<std::string> wanted(cfg.case_id_filter.begin(), cfg.case_id_filter.end());
        std::vector<std::size_t> lanes;
        for (std::size_t m = 0; m < L; ++m) {
            bool matched = false;
            for (std::size_t i = ds.lane_offsets[m]; i < ds.lane_offsets[m + 1]; ++i) {
                if (wanted.count(ds.case_ids[i]) || wanted.count(ds.local_ids[i])) {
                    matched = true;
                    break;
                }
            }
            if (matched) lanes.push_back(m);
        }
        return lanes;
    }

    if (cfg.mode == SamplingMode::FULL || ds.meta.sampling_policy == "always_full") {
        std::vector<std::size_t> all(L);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }

    // Stratified without-replacement whole-lane sampling using SplitMix64(seed ^ fnv1a(dataset_id))
    std::size_t k = L;
    if (cfg.per_dataset > 0) {
        k = std::min(L, cfg.per_dataset);
    } else if (cfg.fraction > 0.0 && cfg.fraction < 1.0) {
        k = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(cfg.fraction * static_cast<double>(L))));
    } else if (ds.meta.default_sample_count > 0) {
        k = std::min(L, ds.meta.default_sample_count);
    }
    if (k >= L) {
        std::vector<std::size_t> all(L);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }

    std::uint64_t ds_hash = fnv1a_64_update(fnv1a_64_init(), ds.meta.dataset_id.data(), ds.meta.dataset_id.size());
    SplitMix64 rng(cfg.seed ^ ds_hash);

    // Partial Fisher-Yates for exact O(L) without-replacement selection, sorted for cache locality
    std::vector<std::size_t> pool(L);
    std::iota(pool.begin(), pool.end(), 0);
    for (std::size_t i = 0; i < k; ++i) {
        std::size_t j = i + static_cast<std::size_t>(rng.next() % (L - i));
        std::swap(pool[i], pool[j]);
    }
    pool.resize(k);
    std::sort(pool.begin(), pool.end());
    return pool;
}

inline LoadedDataset apply_sampling(const LoadedDataset& ds, const SamplingConfig& cfg) {
    auto lanes = select_lanes_for_dataset(ds, cfg);
    if (lanes.size() == ds.num_lanes() && cfg.case_id_filter.empty()) {
        return ds;
    }
    return ds.subset_lanes(lanes);
}

} // namespace polybench
