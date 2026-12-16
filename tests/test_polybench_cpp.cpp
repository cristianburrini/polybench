// SPDX-License-Identifier: MIT
// Comprehensive C++17 self-test suite for polybench core library.

#include <polybench/polybench.hpp>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace polybench;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << "\n";           \
            ++g_fail;                                                                              \
        } else {                                                                                   \
            ++g_pass;                                                                              \
        }                                                                                          \
    } while (0)

// Helper: build a synthetic FP64 dataset in memory with exact known roots
static LoadedDataset make_synthetic_dataset(const std::string& id,
                                            DatasetKind kind,
                                            std::size_t lanes,
                                            std::size_t steps,
                                            std::uint16_t exact_bits = 53,
                                            bool named = true) {
    LoadedDataset ds;
    ds.meta.dataset_id = id;
    ds.meta.summary = "Synthetic quadratic test dataset";
    ds.meta.math_family = "quadratic_synthetic";
    ds.meta.tags = {"quadratic", "unit_test"};
    ds.meta.sampling_policy = "stratified";
    ds.meta.default_sample_count = 3;
    ds.meta.raw_json = JsonValue::object();
    ds.meta.raw_json["dataset_id"] = id;
    ds.meta.raw_json["summary"] = ds.meta.summary;
    ds.meta.raw_json["sampling_policy"] = "stratified";

    std::size_t N = lanes * steps;
    ds.header.dataset_kind = kind;
    ds.header.coeff_encoding = (exact_bits <= 24) ? NumericType::FP32 : NumericType::FP64;
    ds.header.root_encoding = NumericType::DD106;
    ds.header.is_complex_coeffs = false;
    ds.header.coeff_exact_bits = exact_bits;
    ds.header.oracle_bits = 256;
    ds.header.flags = FLAG_UNIFORM_STEPS | FLAG_HAS_EXACT_NREAL | FLAG_HAS_ORACLE_RADII | FLAG_HAS_KAPPA;
    if (named) ds.header.flags |= FLAG_HAS_CASE_NAMES;
    ds.header.num_polys = static_cast<std::uint32_t>(N);
    ds.header.num_lanes = static_cast<std::uint32_t>(lanes);
    ds.header.uniform_steps = static_cast<std::uint32_t>(steps);
    ds.header.degree_min = 2;
    ds.header.degree_max = 2;
    ds.header.total_coeffs = 3 * N;
    ds.header.total_roots = 2 * N;

    ds.lane_offsets.push_back(0);
    ds.poly_coeff_index.push_back(0);
    ds.poly_root_index.push_back(0);

    for (std::size_t m = 0; m < lanes; ++m) {
        for (std::size_t t = 0; t < steps; ++t) {
            // (x - r1)(x - r2) = x^2 - (r1+r2)x + r1*r2 with exact dyadic roots
            double r1 = 1.0 + 0.25 * static_cast<double>(m) + 0.0625 * static_cast<double>(t);
            double r2 = -2.0 - 0.125 * static_cast<double>(m);
            double c0 = r1 * r2;
            double c1 = -(r1 + r2);
            double c2 = 1.0;

            PolyRecord rec;
            rec.degree = 2;
            rec.exact_nreal = 2;
            rec.coeff_byte_offset = ds.raw_coeffs.size();
            rec.root_byte_offset = ds.raw_roots.size();

            std::vector<std::uint8_t> cb;
            if (exact_bits <= 24) {
                cb.resize(12);
                put_f32_le(cb.data() + 0, static_cast<float>(c0));
                put_f32_le(cb.data() + 4, static_cast<float>(c1));
                put_f32_le(cb.data() + 8, static_cast<float>(c2));
                ds.coeffs_real_f32.push_back(static_cast<float>(c0));
                ds.coeffs_real_f32.push_back(static_cast<float>(c1));
                ds.coeffs_real_f32.push_back(static_cast<float>(c2));
            } else {
                cb.resize(24);
                put_f64_le(cb.data() + 0, c0);
                put_f64_le(cb.data() + 8, c1);
                put_f64_le(cb.data() + 16, c2);
                ds.coeffs_real_f32.push_back(static_cast<float>(c0));
                ds.coeffs_real_f32.push_back(static_cast<float>(c1));
                ds.coeffs_real_f32.push_back(static_cast<float>(c2));
            }
            rec.coeff_hash = compute_coeff_hash(2, false, ds.header.coeff_encoding, cb.data(), cb.size());
            ds.raw_coeffs.insert(ds.raw_coeffs.end(), cb.begin(), cb.end());
            ds.coeffs_real_f64.push_back(c0);
            ds.coeffs_real_f64.push_back(c1);
            ds.coeffs_real_f64.push_back(c2);
            ds.poly_coeff_index.push_back(ds.coeffs_real_f64.size());

            std::uint8_t rb[64]{};
            put_f64_le(rb + 0, r1);
            put_f64_le(rb + 32, r2);
            ds.raw_roots.insert(ds.raw_roots.end(), rb, rb + 64);
            ds.oracle_roots_dd.push_back({r1, 0.0, 0.0, 0.0});
            ds.oracle_roots_dd.push_back({r2, 0.0, 0.0, 0.0});
            ds.oracle_radii.push_back(1e-60);
            ds.oracle_radii.push_back(1e-60);
            ds.oracle_kappa.push_back(2.0);
            ds.oracle_kappa.push_back(2.0);
            ds.poly_root_index.push_back(ds.oracle_roots_dd.size());

            std::string lid = named ? ("case_m" + std::to_string(m) + "_t" + std::to_string(t))
                                    : (std::to_string(ds.records.size()));
            ds.local_ids.push_back(lid);
            ds.case_ids.push_back(id + "/" + lid);
            ds.records.push_back(rec);
        }
        ds.lane_offsets.push_back(static_cast<std::uint32_t>(ds.records.size()));
    }
    return ds;
}

// 1. Exact quadratic solver via ScalarLaneAdapter (zero per-poly virtual call!)
class ExactQuadraticScalarAdapter : public ScalarLaneAdapter<ExactQuadraticScalarAdapter, double> {
public:
    bool inject_false_cert = false;
    bool inject_bad_root_on_first = false;
    int precision_bits_override = 53;

    SolverMetadata metadata() const override {
        SolverMetadata m;
        m.name = "exact-quad-scalar";
        m.version = "1.0";
        m.coeff_type = (precision_bits_override <= 24) ? NumericType::FP32 : NumericType::FP64;
        m.precision_bits = precision_bits_override;
        m.caps = CAP_CERTIFIED | CAP_DIAGNOSED | CAP_REAL_ONLY;
        m.preferred_layout = LayoutPreference::AoS_Ascending;
        return m;
    }

    void solve_one(int deg, const double* c, ScalarPolyOut& out, const MultiLaneRequest&) const {
        (void)deg;
        assert(deg == 2);
        double b = c[1] / c[2], cc = c[0] / c[2];
        double disc_val = b * b - 4.0 * cc;
        if (disc_val >= 0.0) {
            double disc = std::sqrt(disc_val);
            double r1 = 0.5 * (-b + disc);
            double r2 = 0.5 * (-b - disc);
            if (inject_bad_root_on_first && std::fabs(r1 - 1.0) < 1e-9) {
                r1 += 1e-2; // Deliberate failure for repro export test
            }
            out.roots[0] = {r1, 0.0};
            out.roots[1] = {r2, 0.0};
            *out.nreal = 2;
        } else {
            double im = 0.5 * std::sqrt(-disc_val);
            out.roots[0] = {-0.5 * b, im};
            out.roots[1] = {-0.5 * b, -im};
            *out.nreal = 0;
        }
        out.wrote_nreal = true;

        // Provide certification disks (either valid or deliberately false)
        out.radii[0] = inject_false_cert ? 1e-30 : 1e-12;
        out.radii[1] = inject_false_cert ? 1e-30 : 1e-12;
        if (inject_false_cert) out.roots[0] += std::complex<double>(1e-5, 0.0);
        out.cluster_ids[0] = 0;
        out.cluster_ids[1] = 1;
        out.root_status[0] = RootStatus::ISOLATED;
        out.root_status[1] = RootStatus::ISOLATED;
        out.wrote_certification = true;

        out.cond[0] = 2.0;
        out.cond[1] = 2.0;
        out.berr[0] = 1e-16;
        out.berr[1] = 1e-16;
        out.wrote_diagnostics = true;
    }
};

// 2. Native batched multi-lane adapter using req.flat_view<double>() and req.step_view<double>(t)
class NativeBatchedQuadAdapter : public ISolverAdapter {
public:
    SolverMetadata metadata() const override {
        SolverMetadata m;
        m.name = "native-batched-quad";
        m.version = "1.0";
        m.isa = "simd-mock";
        m.coeff_type = NumericType::FP64;
        m.precision_bits = 53;
        m.caps = CAP_WARM_STATE;
        m.preferred_layout = LayoutPreference::SoA_Ascending;
        return m;
    }

    SolveStatus solve(const MultiLaneRequest& req, MultiLaneResponse& resp) override {
        if (req.uniform_steps > 1) {
            std::vector<double> re(2 * req.num_lanes), im(2 * req.num_lanes, 0.0);
            std::vector<std::uint8_t> hits(req.num_lanes, 1u);
            for (std::size_t t = 0; t < req.uniform_steps; ++t) {
                auto v = req.step_view<double>(t);
                const double* c0 = v.row(0);
                const double* c1 = v.row(1);
                const double* c2 = v.row(2);
                for (std::size_t m = 0; m < v.count; ++m) {
                    double b = c1[m] / c2[m], cc = c0[m] / c2[m];
                    double d = std::sqrt(std::max(0.0, b * b - 4.0 * cc));
                    re[0 * v.count + m] = 0.5 * (-b + d);
                    re[1 * v.count + m] = 0.5 * (-b - d);
                }
                resp.set_step_roots_soa(t, re.data(), im.data(), hits.data());
            }
            return SolveStatus::OK;
        }
        auto v = req.flat_view<double>();
        std::vector<double> re(2 * v.count), im(2 * v.count, 0.0);
        const double* c0 = v.row(0);
        const double* c1 = v.row(1);
        const double* c2 = v.row(2);
        for (std::size_t j = 0; j < v.count; ++j) {
            double b = c1[j] / c2[j], cc = c0[j] / c2[j];
            double d = std::sqrt(std::max(0.0, b * b - 4.0 * cc));
            re[0 * v.count + j] = 0.5 * (-b + d);
            re[1 * v.count + j] = 0.5 * (-b - d);
        }
        resp.set_flat_roots_soa(re.data(), im.data());
        return SolveStatus::OK;
    }
};

// 3. Warm-start scalar helper test
class WarmQuadScalarAdapter : public ScalarWarmLaneAdapter<WarmQuadScalarAdapter, double, double> {
public:
    SolverMetadata metadata() const override {
        SolverMetadata m;
        m.name = "warm-quad-scalar";
        m.version = "1.0";
        m.caps = CAP_WARM_STATE;
        m.preferred_layout = LayoutPreference::AoS_Ascending;
        return m;
    }
    double init_hint(int, const MultiLaneRequest&) const { return 0.0; }
    bool solve_step(int, const double* c, double& hint, ScalarPolyOut& out, std::size_t step, const MultiLaneRequest&) const {
        double b = c[1] / c[2], cc = c[0] / c[2];
        double d = std::sqrt(std::max(0.0, b * b - 4.0 * cc));
        double r1 = 0.5 * (-b + d), r2 = 0.5 * (-b - d);
        bool hit = (step >= 1 && std::fabs(r1 - hint) < 0.25);
        hint = r1;
        out.roots[0] = {r1, 0.0};
        out.roots[1] = {r2, 0.0};
        return hit;
    }
};

static void test_sha256_and_crc32() {
    const std::uint8_t msg[] = {'a', 'b', 'c'};
    std::string h = Sha256::hash_bytes(msg, 3);
    CHECK(h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::uint32_t c = crc32_ieee(reinterpret_cast<const std::uint8_t*>("123456789"), 9);
    CHECK(c == 0xCBF43926u);
}

static void test_binary_roundtrip_and_corruption() {
    auto ds = make_synthetic_dataset("quad_seq", DatasetKind::SEQUENCE, 4, 5, 53, true);
    auto bytes = PbenchWriter::serialize(ds);
    auto loaded = PbenchReader::load_bytes(bytes.data(), bytes.size());

    CHECK(loaded.num_polys() == 20);
    CHECK(loaded.num_lanes() == 4);
    CHECK(loaded.header.uniform_steps == 5);
    CHECK(loaded.case_ids[0] == "quad_seq/case_m0_t0");
    CHECK(loaded.case_ids[19] == "quad_seq/case_m3_t4");
    CHECK(loaded.records[0].coeff_hash == ds.records[0].coeff_hash);

    // Corrupt a header byte -> CRC-32 must reject
    bytes[25] ^= 0xFFu;
    bool threw = false;
    try {
        (void)PbenchReader::load_bytes(bytes.data(), bytes.size());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

static void test_precision_tiers_and_evaluators() {
    auto ds_f64 = make_synthetic_dataset("quad_tier_b", DatasetKind::INDEPENDENT, 10, 1, 53, true);
    auto ds_f32 = make_synthetic_dataset("quad_tier_a", DatasetKind::INDEPENDENT, 10, 1, 24, true);

    Runner runner;
    ExactQuadraticScalarAdapter good;
    RunConfig cfg;
    cfg.default_gate.max_bwd_err = 1e-12;
    cfg.default_gate.max_fwd_err = 1e-12;
    cfg.default_gate.min_nreal_match_rate = 1.0;

    auto rep = runner.run_solver(good, {ds_f32, ds_f64}, cfg);
    CHECK(rep.passed);
    CHECK(rep.datasets.size() == 2);
    CHECK(!rep.datasets[0].skipped && !rep.datasets[1].skipped);
    CHECK(rep.datasets[1].scalars.at("false_certifications") == 0.0);
    CHECK(rep.datasets[1].scalars.at("rouche_bijection_failures") == 0.0);
    CHECK(rep.datasets[1].scalars.at("bwd_max") < 1e-14);
    CHECK(rep.datasets[1].scalars.at("fwd_max") < 1e-14);

    // FP32 solver on Tier B (53-bit) must be SKIPPED by default
    ExactQuadraticScalarAdapter fp32_solver;
    fp32_solver.precision_bits_override = 24;
    auto rep_skip = runner.run_solver(fp32_solver, {ds_f64}, cfg);
    CHECK(rep_skip.datasets[0].skipped);

    // With allow_coeff_downcast=true, runs backward stability and disables Rouché certification gate
    RunConfig cfg_dc = cfg;
    cfg_dc.allow_coeff_downcast = true;
    auto rep_dc = runner.run_solver(fp32_solver, {ds_f64}, cfg_dc);
    CHECK(!rep_dc.datasets[0].skipped);
    CHECK(rep_dc.datasets[0].coeff_downcast_mode);
    CHECK(rep_dc.datasets[0].scalars.count("false_certifications") == 0);

    // Injected false certification MUST be caught by CertificationSoundnessEvaluator
    ExactQuadraticScalarAdapter liar;
    liar.inject_false_cert = true;
    auto rep_liar = runner.run_solver(liar, {ds_f64}, cfg);
    CHECK(!rep_liar.passed);
    CHECK(rep_liar.datasets[0].scalars.at("false_certifications") > 0.0);
    CHECK(rep_liar.datasets[0].scalars.at("rouche_bijection_failures") > 0.0);
}

static void test_batched_warm_and_repro_export() {
    auto ds_seq = make_synthetic_dataset("warm_quad", DatasetKind::SEQUENCE, 8, 5, 53, true);
    Runner runner;
    NativeBatchedQuadAdapter batched;
    WarmQuadScalarAdapter warm_scalar;
    RunConfig cfg;
    cfg.default_gate.max_bwd_err = 1e-12;
    cfg.default_gate.min_warm_hit_rate_pct = 99.0;

    auto br = runner.compare({&batched, &warm_scalar}, {ds_seq}, cfg);
    CHECK(br.all_passed());
    CHECK(br.solvers[0].datasets[0].scalars.at("warm_hit_rate_pct") == 100.0);
    CHECK(br.solvers[1].datasets[0].scalars.at("warm_hit_rate_pct") == 100.0);

    // Stratified sampling must preserve whole lanes (4 lanes * 5 steps = 20 polys)
    RunConfig cfg_samp;
    cfg_samp.sampling.mode = SamplingMode::STRATIFIED;
    cfg_samp.sampling.per_dataset = 4;
    cfg_samp.sampling.seed = 0x12345678ULL;
    auto r_samp = runner.run_solver(batched, {ds_seq}, cfg_samp);
    CHECK(r_samp.datasets[0].lanes == 4);
    CHECK(r_samp.datasets[0].count == 20);

    // Repro auto-export preserves exact case_id & coeff_hash
    auto tmp_dir = std::filesystem::temp_directory_path() / "polybench_cpp_repro_test";
    std::filesystem::create_directories(tmp_dir);
    ExactQuadraticScalarAdapter buggy;
    buggy.inject_bad_root_on_first = true;
    RunConfig cfg_repro;
    cfg_repro.default_gate.max_fwd_err = 1e-8;
    cfg_repro.repro_dir = tmp_dir.string();
    auto ds_ind = make_synthetic_dataset("repro_src", DatasetKind::INDEPENDENT, 5, 1, 53, true);
    auto r_bug = runner.run_solver(buggy, {ds_ind}, cfg_repro);
    CHECK(!r_bug.passed);
    CHECK(!r_bug.failures.empty());
    CHECK(r_bug.failures[0].case_id == "repro_src/case_m0_t0");
    CHECK(!r_bug.failures[0].repro_path.empty());

    auto repro_loaded = PbenchReader::load_file(r_bug.failures[0].repro_path);
    CHECK(repro_loaded.num_polys() == 1);
    CHECK(repro_loaded.case_ids[0] == "repro_src/case_m0_t0");
    CHECK(repro_loaded.records[0].coeff_hash == ds_ind.records[0].coeff_hash);

    // Verify JSON & Markdown reporter
    std::string j = Reporter::to_json(br).dump(2);
    CHECK(j.find("\"schema_version\": 1") != std::string::npos);
    std::string md = Reporter::to_markdown(br);
    CHECK(md.find("native-batched-quad") != std::string::npos);

    std::filesystem::remove_all(tmp_dir);
}

static void test_hexfloat_mp_parser() {
    DDReal pi_dd = parse_hexfloat_to_dd("0x1.921fb54442d18469898cc51701b8p+1");
    CHECK(std::fabs(pi_dd.hi - 3.141592653589793115998) < 1e-15);
    CHECK(std::fabs(pi_dd.lo - 1.2246467991473532e-16) < 1e-29);
}

class ExactIntervalQuadAdapter : public ISolverAdapter {
public:
    bool first_only = false;
    SolverMetadata metadata() const override {
        SolverMetadata m;
        m.name = first_only ? "exact-first-quad" : "exact-interval-quad";
        m.version = "1.0";
        m.caps = CAP_REAL_ONLY | CAP_INTERVAL | CAP_FIRST_ROOT;
        m.preferred_layout = LayoutPreference::AoS_Ascending;
        return m;
    }
    SolveStatus solve(const MultiLaneRequest& req, MultiLaneResponse& resp) override {
        double tmin = req.options.interval_min;
        double tmax = req.options.interval_max;
        for (std::size_t m = 0; m < req.num_lanes; ++m) {
            auto lv = req.lane<double>(m);
            for (std::size_t t = 0; t < lv.num_steps; ++t) {
                std::size_t idx = resp.poly_index(m, t);
                const double* c = lv.step_coeffs(t);
                double b = c[1] / c[2], cc = c[0] / c[2];
                double disc = b * b - 4.0 * cc;
                std::vector<double> r;
                if (disc >= 0.0) {
                    double sd = std::sqrt(disc);
                    double r1 = 0.5 * (-b - sd), r2 = 0.5 * (-b + sd);
                    if (r1 >= tmin && r1 <= tmax) r.push_back(r1);
                    if (r2 >= tmin && r2 <= tmax) r.push_back(r2);
                }
                if (first_only) {
                    resp.has_first_root = true;
                    if (!r.empty()) {
                        resp.hit_mask[idx] = 1u;
                        resp.first_root[idx] = r.front();
                    } else {
                        resp.hit_mask[idx] = 0u;
                        resp.first_root[idx] = std::numeric_limits<double>::quiet_NaN();
                    }
                } else {
                    resp.has_nreal = true;
                    resp.has_interval_roots = true;
                    resp.nreal[idx] = static_cast<int>(r.size());
                    auto* dst = resp.poly_roots(idx);
                    for (std::size_t k = 0; k < r.size(); ++k) dst[k] = {r[k], 0.0};
                }
            }
        }
        return SolveStatus::OK;
    }
};

static void test_interval_and_first_root_evaluators() {
    // Build a small synthetic dataset with mix of roots inside [0, 1] and outside [0, 1]
    LoadedDataset ds;
    ds.header.dataset_kind = DatasetKind::INDEPENDENT;
    ds.header.coeff_encoding = NumericType::FP64;
    ds.header.root_encoding = NumericType::DD106;
    ds.header.coeff_exact_bits = 53;
    ds.header.oracle_bits = 256;
    ds.header.flags = FLAG_UNIFORM_STEPS | FLAG_HAS_EXACT_NREAL | FLAG_HAS_CASE_NAMES;
    ds.header.uniform_steps = 1;
    ds.header.degree_min = 2;
    ds.header.degree_max = 2;
    ds.meta.dataset_id = "gfx_test_quad";
    ds.meta.tags = {"graphics", "ray_tracing"};
    ds.lane_offsets.push_back(0);
    ds.poly_root_index.push_back(0);
    ds.poly_coeff_index.push_back(0);

    // 4 cases: 2 roots in [0,1], 1 root in [0,1], 0 roots in [0,1] (outside), 0 roots (complex)
    std::vector<std::array<double, 3>> polys = {
        {0.2 * 0.7, -(0.2 + 0.7), 1.0},   // roots 0.2, 0.7 -> 2 hits, first=0.2
        {-0.5 * 0.4, -(-0.5 + 0.4), 1.0}, // roots -0.5, 0.4 -> 1 hit, first=0.4
        {2.0 * 3.0, -(2.0 + 3.0), 1.0},   // roots 2, 3 -> miss
        {1.25, -1.0, 1.0},                // roots 0.5 +/- i -> miss
    };
    std::vector<std::array<std::complex<double>, 2>> refs = {
        {std::complex<double>(0.2, 0.0), std::complex<double>(0.7, 0.0)},
        {std::complex<double>(-0.5, 0.0), std::complex<double>(0.4, 0.0)},
        {std::complex<double>(2.0, 0.0), std::complex<double>(3.0, 0.0)},
        {std::complex<double>(0.5, 1.0), std::complex<double>(0.5, -1.0)},
    };
    std::vector<int> nreals = {2, 2, 2, 0};

    for (std::size_t i = 0; i < polys.size(); ++i) {
        PolyRecord rec;
        rec.degree = 2;
        rec.exact_nreal = nreals[i];
        rec.coeff_byte_offset = ds.raw_coeffs.size();
        for (double c : polys[i]) {
            ds.coeffs_real_f64.push_back(c);
            ds.coeffs_real_f32.push_back(static_cast<float>(c));
            std::uint8_t b[8];
            put_f64_le(b, c);
            ds.raw_coeffs.insert(ds.raw_coeffs.end(), b, b + 8);
        }
        rec.coeff_hash = compute_coeff_hash(2, false, NumericType::FP64,
            ds.raw_coeffs.data() + static_cast<std::size_t>(rec.coeff_byte_offset), 24);
        rec.root_byte_offset = ds.raw_roots.size();
        for (auto z : refs[i]) {
            ds.oracle_roots_dd.push_back({z.real(), 0.0, z.imag(), 0.0});
        }
        ds.records.push_back(rec);
        ds.local_ids.push_back("q" + std::to_string(i));
        ds.case_ids.push_back("gfx_test_quad/q" + std::to_string(i));
        ds.poly_coeff_index.push_back(ds.coeffs_real_f64.size());
        ds.poly_root_index.push_back(ds.oracle_roots_dd.size());
        ds.lane_offsets.push_back(static_cast<std::uint32_t>(i + 1));
    }
    ds.header.num_polys = static_cast<std::uint32_t>(polys.size());
    ds.header.num_lanes = static_cast<std::uint32_t>(polys.size());
    ds.header.total_coeffs = ds.coeffs_real_f64.size();
    ds.header.total_roots = ds.oracle_roots_dd.size();

    Runner runner;
    ExactIntervalQuadAdapter iv_solver;
    RunConfig cfg_iv;
    cfg_iv.eval_mode = EvalMode::REAL_INTERVAL;
    cfg_iv.eval_options.interval_min = 0.0;
    cfg_iv.eval_options.interval_max = 1.0;
    auto rep_iv = runner.run_solver(iv_solver, {ds}, cfg_iv);
    CHECK(rep_iv.passed);
    CHECK(rep_iv.datasets[0].scalars.at("interval_nreal_exact_match_rate") == 1.0);
    CHECK(rep_iv.datasets[0].scalars.at("interval_fwd_max") < 1e-14);
    CHECK(rep_iv.datasets[0].scalars.count("fwd_max") == 0); // full-complex evaluator skipped

    ExactIntervalQuadAdapter fr_solver;
    fr_solver.first_only = true;
    RunConfig cfg_fr;
    cfg_fr.eval_mode = EvalMode::FIRST_ROOT;
    cfg_fr.default_gate.max_false_misses = 0.0;
    cfg_fr.default_gate.max_false_hits = 0.0;
    auto rep_fr = runner.run_solver(fr_solver, {ds}, cfg_fr);
    CHECK(rep_fr.passed);
    CHECK(std::fabs(rep_fr.datasets[0].scalars.at("hit_rate") - 0.5) < 1e-12);
    CHECK(rep_fr.datasets[0].scalars.at("false_miss_count") == 0.0);
    CHECK(rep_fr.datasets[0].scalars.at("false_hit_count") == 0.0);
    CHECK(rep_fr.datasets[0].scalars.at("first_root_fwd_max") < 1e-14);
}

static void test_gzip_decompressor_and_corruption() {
    // Valid stored-block gzip of "PBENCH_GZIP_TEST!" (17 bytes, CRC32 computed dynamically)
    const std::string payload = "PBENCH_GZIP_TEST!";
    std::vector<std::uint8_t> gz = {
        0x1Fu, 0x8Bu, 0x08u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x03u, // gzip header
        0x01u,                                                                 // BFINAL=1, BTYPE=00 (stored)
        static_cast<std::uint8_t>(payload.size()), 0x00u,                      // LEN
        static_cast<std::uint8_t>(~payload.size()), 0xFFu                      // NLEN
    };
    for (char ch : payload) gz.push_back(static_cast<std::uint8_t>(ch));
    std::uint32_t crc = crc32_ieee(reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size());
    std::uint8_t tr[8];
    put_u32_le(tr, crc);
    put_u32_le(tr + 4, static_cast<std::uint32_t>(payload.size()));
    gz.insert(gz.end(), tr, tr + 8);

    CHECK(is_gzip_bytes(gz.data(), gz.size()));
    auto out = gzip_decompress(gz.data(), gz.size());
    CHECK(std::string(out.begin(), out.end()) == payload);

    // Corrupt CRC byte -> must throw
    gz.back() ^= 0x01u;
    bool threw = false;
    try { (void)gzip_decompress(gz.data(), gz.size()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

static void test_streaming_and_procedural_soak_and_exclude_tags() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "polybench_cpp_v19_test";
    std::filesystem::create_directories(tmp_dir);

    auto ds1 = make_synthetic_dataset("quad_pr", DatasetKind::INDEPENDENT, 6, 1, 53, true);
    auto ds2 = make_synthetic_dataset("quad_soak", DatasetKind::INDEPENDENT, 6, 1, 53, true);
    std::string p1 = (tmp_dir / "quad_pr.pbench").string();
    std::string p2 = (tmp_dir / "quad_soak.pbench").string();
    PbenchWriter::write_file(p1, ds1);
    PbenchWriter::write_file(p2, ds2);

    std::string mpath = (tmp_dir / "manifest.json").string();
    {
        std::ofstream ofs(mpath);
        ofs << "{\n"
            << "  \"manifest_version\": 1,\n"
            << "  \"name\": \"test-v19\",\n"
            << "  \"datasets\": [\n"
            << "    {\"id\":\"quad_pr\",\"file\":\"quad_pr.pbench\",\"url\":\"\",\"sha256\":\"" << Sha256::hash_file(p1)
            << "\",\"summary\":\"pr\",\"math_family\":\"quad\",\"failure_modes_targeted\":[],\"domain_tags\":[],"
            << "\"tags\":[\"quad\",\"real\"],\"recommended_for\":[\"pr_gate\"],\"kind\":\"independent\","
            << "\"degree_range\":[2,2],\"coeff_domain\":\"real\",\"coeff_exact_bits\":53,\"oracle_bits\":256,"
            << "\"sampling_policy\":\"always_full\",\"default_sample_count\":0},\n"
            << "    {\"id\":\"quad_soak\",\"file\":\"quad_soak.pbench\",\"url\":\"\",\"sha256\":\"" << Sha256::hash_file(p2)
            << "\",\"summary\":\"soak\",\"math_family\":\"quad\",\"failure_modes_targeted\":[],\"domain_tags\":[],"
            << "\"tags\":[\"quad\",\"real\",\"soak\"],\"recommended_for\":[\"soak\"],\"kind\":\"independent\","
            << "\"degree_range\":[2,2],\"coeff_domain\":\"real\",\"coeff_exact_bits\":53,\"oracle_bits\":256,"
            << "\"sampling_policy\":\"always_full\",\"default_sample_count\":0}\n"
            << "  ]\n}\n";
    }

    DatasetStore store(tmp_dir.string());
    store.add_manifest_file(mpath);

    // Filter with exclude_tags & recommended_for
    CatalogQuery q;
    q.recommended_for = "pr_gate";
    q.exclude_tags = {"soak"};
    auto matched = store.query(q);
    CHECK(matched.size() == 1 && matched[0].id == "quad_pr");

    // Streaming comparison parity vs in-memory compare
    Runner runner;
    ExactQuadraticScalarAdapter solver;
    RunConfig cfg;
    cfg.default_gate.max_bwd_err = 1e-12;
    cfg.default_gate.max_fwd_err = 1e-12;
    auto br_stream = runner.compare_streaming(store, store.query({}), {&solver}, cfg);
    CHECK(br_stream.all_passed());
    CHECK(br_stream.solvers[0].datasets.size() == 2);
    CHECK(br_stream.solvers[0].datasets[0].scalars.at("working_set_bytes") > 0.0);
    CHECK(br_stream.solvers[0].datasets[0].scalars.at("soak_total_polys") >= 6.0);

    // Procedural soak generators across recipes (deterministic SplitMix64)
    auto recipes = list_procedural_recipes();
    CHECK(recipes.size() >= 10);
    for (const auto& r : recipes) {
        ProceduralSpec sp;
        sp.recipe = r;
        sp.count = 8;
        sp.degree = 2;
        sp.steps = 3;
        sp.seed = 0x20261216ULL;
        auto g1 = generate_procedural_dataset(sp);
        auto g2 = generate_procedural_dataset(sp);
        CHECK(g1.num_polys() == g2.num_polys());
        CHECK(g1.records[0].coeff_hash == g2.records[0].coeff_hash);
        CHECK(g1.header.oracle_bits == 0);
    }

    // Run chunked procedural soak with ExactQuadraticScalarAdapter on degree-2 poly_gaussian_dense
    ProceduralSpec qsp;
    qsp.recipe = "poly_gaussian_dense";
    qsp.count = 20;
    qsp.degree = 2;
    qsp.seed = 0x9999ULL;
    RunConfig scfg;
    scfg.default_gate.max_bwd_err = 1e-11;
    auto br_proc = runner.run_procedural_soak({&solver}, qsp, 8, scfg);
    CHECK(br_proc.all_passed());
    CHECK(br_proc.solvers[0].datasets.size() == 3); // 8 + 8 + 4 chunks
    // BackwardStabilityEvaluator MUST run on oracle-free procedural datasets!
    CHECK(br_proc.solvers[0].datasets[0].scalars.count("bwd_max") == 1);
    CHECK(br_proc.solvers[0].datasets[0].scalars.at("bwd_max") < 1e-11);
    CHECK(br_proc.solvers[0].datasets[0].scalars.count("vieta_max") == 1);

    std::filesystem::remove_all(tmp_dir);
}

static void test_real_root_evaluator_fp64_bifurcation() {
    LoadedDataset ds;
    ds.header.dataset_kind = DatasetKind::INDEPENDENT;
    ds.header.coeff_encoding = NumericType::FP64;
    ds.header.root_encoding = NumericType::DD106;
    ds.header.coeff_exact_bits = 53;
    ds.header.oracle_bits = 256;
    ds.header.flags = FLAG_UNIFORM_STEPS | FLAG_HAS_EXACT_NREAL | FLAG_HAS_KAPPA | FLAG_HAS_CASE_NAMES;
    ds.header.uniform_steps = 1;
    ds.header.degree_min = 2;
    ds.header.degree_max = 2;
    ds.meta.dataset_id = "bifurc_cpp";
    ds.lane_offsets.push_back(0);
    ds.poly_root_index.push_back(0);
    ds.poly_coeff_index.push_back(0);

    // Poly 0: near-real conjugate pair (im = 1.94e-10, kappa = 7.17e7 -> kappa * eps = 1.59e-8 >> |im|)
    // Poly 1: well-conditioned conjugate pair (im = 1e-2, kappa = 5.0 -> kappa * eps = 1.1e-15 << |im|)
    const double ims[2] = {1.94e-10, 1.0e-2};
    const double kps[2] = {7.17e7, 5.0};
    for (int i = 0; i < 2; ++i) {
        PolyRecord rec;
        rec.degree = 2;
        rec.exact_nreal = 0;
        rec.coeff_byte_offset = ds.raw_coeffs.size();
        double cs[3] = {1.0, -2.0, 1.0};
        for (double c : cs) {
            ds.coeffs_real_f64.push_back(c);
            ds.coeffs_real_f32.push_back(static_cast<float>(c));
            std::uint8_t b[8];
            put_f64_le(b, c);
            ds.raw_coeffs.insert(ds.raw_coeffs.end(), b, b + 8);
        }
        rec.coeff_hash = compute_coeff_hash(2, false, NumericType::FP64,
            ds.raw_coeffs.data() + static_cast<std::size_t>(rec.coeff_byte_offset), 24);
        rec.root_byte_offset = ds.raw_roots.size();
        ds.oracle_roots_dd.push_back({1.0, 0.0, ims[i], 0.0});
        ds.oracle_roots_dd.push_back({1.0, 0.0, -ims[i], 0.0});
        ds.oracle_kappa.push_back(kps[i]);
        ds.oracle_kappa.push_back(kps[i]);
        ds.records.push_back(rec);
        ds.local_ids.push_back("b" + std::to_string(i));
        ds.case_ids.push_back("bifurc_cpp/b" + std::to_string(i));
        ds.poly_coeff_index.push_back(ds.coeffs_real_f64.size());
        ds.poly_root_index.push_back(ds.oracle_roots_dd.size());
        ds.lane_offsets.push_back(static_cast<std::uint32_t>(i + 1));
    }
    ds.header.num_polys = 2;
    ds.header.num_lanes = 2;
    ds.header.total_coeffs = ds.coeffs_real_f64.size();
    ds.header.total_roots = ds.oracle_roots_dd.size();

    MultiLaneRequest req;
    req.degree = 2;
    req.num_lanes = 2;
    req.uniform_steps = 1;
    req.num_polys = 2;
    req.degrees = {2, 2};
    req.lane_offsets = ds.lane_offsets;
    req.root_offsets = {0, 2, 4};
    req.mode = EvalMode::REAL_ONLY;

    MultiLaneResponse resp;
    resp.allocate_for(req);
    resp.has_nreal = true;
    resp.nreal = {2, 2};

    RealRootEvaluator ev;
    DatasetMetrics out;
    out.dataset_id = ds.meta.dataset_id;
    FailureCollector fails;
    ev.evaluate_dataset(ds, resp, TimingStats{}, out, fails);
    CHECK(out.scalars.at("nreal_mismatch_count") == 2.0);
    CHECK(out.scalars.at("nreal_well_cond_mismatches") == 1.0);
    CHECK(fails.items.size() == 1 && fails.items[0].poly_index == 1);
}

static void test_cert_soundness_dd106_quantization_for_qd212() {
    LoadedDataset ds;
    ds.header.dataset_kind = DatasetKind::INDEPENDENT;
    ds.header.coeff_encoding = NumericType::FP64;
    ds.header.root_encoding = NumericType::DD106;
    ds.header.coeff_exact_bits = 53;
    ds.header.oracle_bits = 256;
    ds.header.flags = FLAG_UNIFORM_STEPS | FLAG_HAS_ORACLE_RADII | FLAG_HAS_CASE_NAMES;
    ds.header.uniform_steps = 1;
    ds.header.degree_min = 2;
    ds.header.degree_max = 2;
    ds.meta.dataset_id = "qd_exact_dyadic_cpp";
    ds.lane_offsets = {0, 1};
    ds.poly_coeff_index = {0, 3};
    ds.poly_root_index = {0, 2};

    PolyRecord rec;
    rec.degree = 2;
    rec.exact_nreal = 0;
    ds.records.push_back(rec);
    ds.local_ids.push_back("c0");
    ds.case_ids.push_back("qd_exact_dyadic_cpp/c0");
    ds.coeffs_real_f64 = {0.0625, 0.0, 1.0};

    // Stored DD106 root = 0.25 - 2^-108 (closest DD106 below 0.25)
    const double im_hi = std::strtod("0x1.fffffffffffffp-3", nullptr);
    const double im_lo = std::strtod("0x1.fffffffffffffp-56", nullptr);
    ds.oracle_roots_dd = {{0.0, 0.0, im_hi, im_lo}, {0.0, 0.0, -im_hi, -im_lo}};
    ds.oracle_radii = {1e-118, 1e-118};
    ds.header.num_polys = 1;
    ds.header.num_lanes = 1;
    ds.header.total_coeffs = 3;
    ds.header.total_roots = 2;

    MultiLaneRequest req;
    req.degree = 2;
    req.num_lanes = 1;
    req.uniform_steps = 1;
    req.num_polys = 1;
    req.degrees = {2};
    req.lane_offsets = ds.lane_offsets;
    req.root_offsets = {0, 2};

    MultiLaneResponse resp;
    resp.allocate_for(req);
    resp.has_certification = true;
    resp.roots = {{0.0, 0.25}, {0.0, -0.25}};
    resp.radii = {3.5e-62, 3.5e-62};
    resp.cluster_ids = {0, 1};
    resp.root_status = {RootStatus::ISOLATED, RootStatus::ISOLATED};

    CertificationSoundnessEvaluator ev;
    DatasetMetrics out;
    out.dataset_id = ds.meta.dataset_id;
    FailureCollector fails;
    ev.evaluate_dataset(ds, resp, TimingStats{}, out, fails);
    CHECK(out.scalars.at("false_certifications") == 0.0);
    CHECK(out.scalars.at("rouche_bijection_failures") == 0.0);

    // Genuinely unsound disk (off by 1e-20 with radius 3.5e-62) must still fail
    resp.roots[0] = {1e-20, 0.25};
    DatasetMetrics out2;
    out2.dataset_id = ds.meta.dataset_id;
    FailureCollector fails2;
    ev.evaluate_dataset(ds, resp, TimingStats{}, out2, fails2);
    CHECK(out2.scalars.at("false_certifications") == 1.0);
}

int main(int argc, char** argv) {
    // Optional cross-language interop CLI mode: test_polybench_cpp --verify-file <path>
    if (argc == 3 && std::string(argv[1]) == "--verify-file") {
        auto ds = PbenchReader::load_file(argv[2]);
        std::cout << "LOADED id=" << ds.meta.dataset_id
                  << " polys=" << ds.num_polys()
                  << " lanes=" << ds.num_lanes()
                  << " case0=" << ds.case_ids[0]
                  << " hash0=" << format_hex64(ds.records[0].coeff_hash) << "\n";
        return 0;
    }

    test_sha256_and_crc32();
    test_binary_roundtrip_and_corruption();
    test_precision_tiers_and_evaluators();
    test_batched_warm_and_repro_export();
    test_hexfloat_mp_parser();
    test_interval_and_first_root_evaluators();
    test_gzip_decompressor_and_corruption();
    test_streaming_and_procedural_soak_and_exclude_tags();
    test_real_root_evaluator_fp64_bifurcation();
    test_cert_soundness_dd106_quantization_for_qd212();

    std::cout << "polybench C++17 tests: " << g_pass << " passed, " << g_fail << " failed.\n";
    return g_fail == 0 ? 0 : 1;
}
