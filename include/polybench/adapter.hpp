#pragma once
// SPDX-License-Identifier: MIT
// polybench: Strict Inversion-of-Control Solver Contract (ONE unified multi-lane solve)
// plus two lean header-only CRTP scalar helpers (zero per-poly virtual dispatch).

#include "reader.hpp"

#include <complex>
#include <cstddef>
#include <string>

namespace polybench {

struct SolverMetadata {
    std::string name;
    std::string version;
    std::string isa = "scalar";
    int threads = 1;
    NumericType coeff_type = NumericType::FP64;
    int precision_bits = 53;            // 24, 53, 64, 106, 113, 212, or 0 = dynamic arbitrary MP
    CapabilityMask caps = CAP_NONE;
    LayoutPreference preferred_layout = LayoutPreference::SoA_Ascending;
};

class ISolverAdapter {
public:
    virtual ~ISolverAdapter() = default;
    virtual SolverMetadata metadata() const = 0;

    // Optional pre-timing hook (allocate scratch buffers / warm hint pools outside timer)
    virtual void prepare(const MultiLaneRequest& /*req*/) {}

    // ONE unified entry point across all solvers, precisions, and dataset kinds (T = 1 or T >= 2)
    virtual SolveStatus solve(const MultiLaneRequest& req, MultiLaneResponse& resp) = 0;
};

// Optional per-polynomial output struct passed to ScalarLaneAdapter::solve_one
struct ScalarPolyOut {
    std::complex<double>* roots = nullptr; // length degree
    int* nreal = nullptr;
    double* radii = nullptr;
    int* cluster_ids = nullptr;
    RootStatus* root_status = nullptr;
    double* cond = nullptr;
    double* berr = nullptr;
    int* effective_degree = nullptr;
    int* lane_status = nullptr;
    bool wrote_certification = false;
    bool wrote_diagnostics = false;
    bool wrote_nreal = false;
};

// Lean CRTP helper 1: adapts any single-polynomial solver to ISolverAdapter with zero per-poly virtual call.
// Derived must implement:
//   void solve_one(int deg, const CoeffT* coeffs, ScalarPolyOut& out, const MultiLaneRequest& req) const;
template <typename Derived, typename CoeffT>
class ScalarLaneAdapter : public ISolverAdapter {
public:
    SolveStatus solve(const MultiLaneRequest& req, MultiLaneResponse& resp) override {
        const auto& self = static_cast<const Derived&>(*this);
        bool any_cert = false, any_diag = false, any_nreal = false;
        for (std::size_t m = 0; m < req.num_lanes; ++m) {
            auto lv = req.lane<CoeffT>(m);
            for (std::size_t t = 0; t < lv.num_steps; ++t) {
                std::size_t idx = resp.poly_index(m, t);
                std::size_t r0 = resp.root_offsets[idx];
                ScalarPolyOut out;
                out.roots = resp.roots.data() + r0;
                out.nreal = &resp.nreal[idx];
                out.radii = resp.radii.data() + r0;
                out.cluster_ids = resp.cluster_ids.data() + r0;
                out.root_status = resp.root_status.data() + r0;
                out.cond = resp.cond.data() + r0;
                out.berr = resp.berr.data() + r0;
                out.effective_degree = &resp.effective_degree[idx];
                out.lane_status = &resp.lane_status[idx];
                self.solve_one(lv.step_degree(t), lv.step_coeffs(t), out, req);
                any_cert = any_cert || out.wrote_certification;
                any_diag = any_diag || out.wrote_diagnostics;
                any_nreal = any_nreal || out.wrote_nreal;
            }
        }
        resp.has_certification = resp.has_certification || any_cert;
        resp.has_diagnostics = resp.has_diagnostics || any_diag;
        resp.has_nreal = resp.has_nreal || any_nreal;
        return SolveStatus::OK;
    }
};

// Lean CRTP helper 2: adapts any single-polynomial warm-start continuation solver to ISolverAdapter.
// Derived must implement:
//   HintStateT init_hint(int first_deg, const MultiLaneRequest& req) const;
//   bool solve_step(int deg, const CoeffT* coeffs, HintStateT& hint,
//                   ScalarPolyOut& out, std::size_t step, const MultiLaneRequest& req) const;
// Return value of solve_step() is true when warm hint succeeded (hit) at step t >= 1.
template <typename Derived, typename CoeffT, typename HintStateT>
class ScalarWarmLaneAdapter : public ISolverAdapter {
public:
    SolveStatus solve(const MultiLaneRequest& req, MultiLaneResponse& resp) override {
        const auto& self = static_cast<const Derived&>(*this);
        bool any_cert = false, any_diag = false, any_nreal = false;
        resp.warm_stats = {};
        for (std::size_t m = 0; m < req.num_lanes; ++m) {
            auto lv = req.lane<CoeffT>(m);
            if (lv.num_steps == 0) continue;
            HintStateT hint = self.init_hint(lv.step_degree(0), req);
            for (std::size_t t = 0; t < lv.num_steps; ++t) {
                std::size_t idx = resp.poly_index(m, t);
                std::size_t r0 = resp.root_offsets[idx];
                ScalarPolyOut out;
                out.roots = resp.roots.data() + r0;
                out.nreal = &resp.nreal[idx];
                out.radii = resp.radii.data() + r0;
                out.cluster_ids = resp.cluster_ids.data() + r0;
                out.root_status = resp.root_status.data() + r0;
                out.cond = resp.cond.data() + r0;
                out.berr = resp.berr.data() + r0;
                out.effective_degree = &resp.effective_degree[idx];
                out.lane_status = &resp.lane_status[idx];
                bool hit = self.solve_step(lv.step_degree(t), lv.step_coeffs(t), hint, out, t, req);
                if (t >= 1) {
                    resp.has_warm_hits = true;
                    resp.warm_hit_mask[idx] = hit ? 1u : 0u;
                    resp.warm_stats.total_warm_attempts++;
                    if (hit) resp.warm_stats.warm_hits++;
                    else resp.warm_stats.warm_misses++;
                }
                any_cert = any_cert || out.wrote_certification;
                any_diag = any_diag || out.wrote_diagnostics;
                any_nreal = any_nreal || out.wrote_nreal;
            }
        }
        resp.has_certification = resp.has_certification || any_cert;
        resp.has_diagnostics = resp.has_diagnostics || any_diag;
        resp.has_nreal = resp.has_nreal || any_nreal;
        return SolveStatus::OK;
    }
};

} // namespace polybench
