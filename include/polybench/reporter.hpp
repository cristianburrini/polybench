#pragma once
// SPDX-License-Identifier: MIT
// polybench: Standardized JSON (report_schema_v1) and Markdown/Console Pareto reporter.

#include "runner.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace polybench {

class Reporter {
public:
    static JsonValue to_json(const BenchmarkReport& rep) {
        JsonValue root = JsonValue::object();
        root["schema_version"] = 1;
        root["seed"] = static_cast<std::uint64_t>(rep.seed);
        root["mode"] = rep.mode;

        JsonValue solvers_arr = JsonValue::array();
        for (const auto& sr : rep.solvers) {
            JsonValue sj = JsonValue::object();

            JsonValue mj = JsonValue::object();
            mj["name"] = sr.metadata.name;
            mj["version"] = sr.metadata.version;
            mj["isa"] = sr.metadata.isa;
            mj["threads"] = sr.metadata.threads;
            mj["coeff_type"] = numeric_type_name(sr.metadata.coeff_type);
            mj["precision_bits"] = sr.metadata.precision_bits;
            sj["metadata"] = std::move(mj);

            JsonValue ds_arr = JsonValue::array();
            for (const auto& dm : sr.datasets) {
                JsonValue dj = JsonValue::object();
                dj["dataset_id"] = dm.dataset_id;
                JsonValue tags = JsonValue::array();
                for (const auto& t : dm.tags) tags.push_back(t);
                dj["tags"] = std::move(tags);
                dj["count"] = static_cast<std::uint64_t>(dm.count);
                dj["lanes"] = static_cast<std::uint64_t>(dm.lanes);
                dj["skipped"] = dm.skipped;
                if (!dm.skip_reason.empty()) dj["skip_reason"] = dm.skip_reason;
                dj["coeff_downcast_mode"] = dm.coeff_downcast_mode;
                dj["passed"] = dm.passed;
                JsonValue metrics = JsonValue::object();
                for (const auto& kv : dm.scalars) metrics[kv.first] = kv.second;
                dj["metrics"] = std::move(metrics);
                ds_arr.push_back(std::move(dj));
            }
            sj["datasets"] = std::move(ds_arr);

            JsonValue bt = JsonValue::object();
            for (const auto& kv : sr.by_tag) {
                JsonValue a = JsonValue::object();
                for (const auto& skv : kv.second.scalars) a[skv.first] = skv.second;
                bt[kv.first] = std::move(a);
            }
            sj["by_tag"] = std::move(bt);

            JsonValue glob = JsonValue::object();
            for (const auto& kv : sr.global.scalars) glob[kv.first] = kv.second;
            sj["global"] = std::move(glob);

            JsonValue fails = JsonValue::array();
            for (const auto& f : sr.failures) {
                JsonValue fj = JsonValue::object();
                fj["case_id"] = f.case_id;
                fj["coeff_hash"] = f.coeff_hash;
                fj["lane"] = static_cast<std::uint64_t>(f.lane);
                fj["step"] = static_cast<std::uint64_t>(f.step);
                fj["evaluator"] = f.evaluator;
                fj["reason"] = f.reason;
                if (!f.repro_path.empty()) fj["repro_path"] = f.repro_path;
                fails.push_back(std::move(fj));
            }
            sj["failures"] = std::move(fails);
            sj["passed"] = sr.passed;
            solvers_arr.push_back(std::move(sj));
        }
        root["solvers"] = std::move(solvers_arr);
        return root;
    }

    static std::string to_markdown(const BenchmarkReport& rep) {
        std::ostringstream oss;
        oss << "## `polybench` Evaluation Report (`mode=" << rep.mode
            << "`, `seed=0x" << format_hex64(rep.seed) << "`)\n\n";
        for (const auto& sr : rep.solvers) {
            oss << "### Solver: `" << sr.metadata.name << "` ("
                << numeric_type_name(sr.metadata.coeff_type) << ", "
                << sr.metadata.precision_bits << "-bit, ISA=`" << sr.metadata.isa
                << "`, status=" << (sr.passed ? "PASS" : "FAIL") << ")\n\n";
            oss << "| Dataset | Count | ns/poly (med) | bwd_p999 | bwd_max | fwd_p999 | fwd_max | Status |\n";
            oss << "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |\n";
            for (const auto& dm : sr.datasets) {
                if (dm.skipped) {
                    oss << "| `" << dm.dataset_id << "` | " << dm.count
                        << " | — | — | — | — | — | SKIP (" << dm.skip_reason << ") |\n";
                    continue;
                }
                auto fmt = [&](const char* k) -> std::string {
                    auto it = dm.scalars.find(k);
                    if (it == dm.scalars.end()) return "—";
                    std::ostringstream f;
                    f << std::scientific << std::setprecision(2) << it->second;
                    return f.str();
                };
                std::ostringstream ns;
                ns << std::fixed << std::setprecision(1) << dm.timing.ns_per_poly_median;
                oss << "| `" << dm.dataset_id << "` | " << dm.count
                    << " | " << ns.str()
                    << " | " << fmt("bwd_p999")
                    << " | " << fmt("bwd_max")
                    << " | " << fmt("fwd_p999")
                    << " | " << fmt("fwd_max")
                    << " | " << (dm.passed ? "PASS" : "FAIL") << " |\n";
            }
            if (!sr.failures.empty()) {
                oss << "\n**Failures (" << sr.failures.size() << "):**\n";
                std::size_t lim = std::min<std::size_t>(sr.failures.size(), 20);
                for (std::size_t i = 0; i < lim; ++i) {
                    const auto& f = sr.failures[i];
                    oss << "- `" << f.case_id << "` (`hash=" << f.coeff_hash << "`) ["
                        << f.evaluator << "]: " << f.reason;
                    if (!f.repro_path.empty()) oss << " -> `" << f.repro_path << "`";
                    oss << "\n";
                }
            }
            oss << "\n";
        }
        return oss.str();
    }

    static void write_json_file(const std::string& path, const BenchmarkReport& rep) {
        std::ofstream ofs(path);
        if (!ofs) throw std::runtime_error("Cannot open report JSON for writing: " + path);
        ofs << to_json(rep).dump(2) << "\n";
    }

    static void write_markdown_file(const std::string& path, const BenchmarkReport& rep) {
        std::ofstream ofs(path);
        if (!ofs) throw std::runtime_error("Cannot open report Markdown for writing: " + path);
        ofs << to_markdown(rep);
    }
};

} // namespace polybench
