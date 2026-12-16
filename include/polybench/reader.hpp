#pragma once
// SPDX-License-Identifier: MIT
// polybench: Zero-dependency .pbench v1 reader/writer + pre-timed MultiLaneRequest/Response views.

#include "format.hpp"
#include "gzip.hpp"
#include "json_lite.hpp"

#include <complex>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace polybench {

struct DatasetMeta {
    std::string dataset_id;
    std::string summary;
    std::string math_family;
    std::vector<std::string> failure_modes_targeted;
    std::vector<std::string> domain_tags;
    std::vector<std::string> tags;
    std::vector<std::string> recommended_for;
    std::string producer;
    std::string license = "MIT";
    std::string sampling_policy = "always_full";
    std::size_t default_sample_count = 0;
    JsonValue raw_json = JsonValue::object();

    static DatasetMeta from_json(const JsonValue& j) {
        DatasetMeta m;
        m.raw_json = j;
        m.dataset_id = j.at("dataset_id").as_string_or(j.at("id").as_string_or("unnamed"));
        m.summary = j.at("summary").as_string_or("");
        m.math_family = j.at("math_family").as_string_or("");
        m.failure_modes_targeted = j.at("failure_modes_targeted").as_string_list();
        m.domain_tags = j.at("domain_tags").as_string_list();
        m.tags = j.at("tags").as_string_list();
        m.recommended_for = j.at("recommended_for").as_string_list();
        m.producer = j.at("producer").as_string_or("");
        m.license = j.at("license").as_string_or("MIT");
        m.sampling_policy = j.at("sampling_policy").as_string_or("always_full");
        m.default_sample_count = static_cast<std::size_t>(j.at("default_sample_count").as_int(0));
        return m;
    }
};

struct LoadedDataset {
    PbenchHeader header;
    DatasetMeta meta;
    std::vector<PolyRecord> records;
    std::vector<std::string> local_ids;
    std::vector<std::string> case_ids;        // "<dataset_id>/<local_id>"
    std::vector<std::uint32_t> lane_offsets;  // length L + 1
    std::vector<double> step_deltas;          // length N (if HAS_STEP_DELTAS)

    // Raw binary sections (preserved losslessly for exact hashing & 1-case repro export)
    std::vector<std::uint8_t> raw_coeffs;
    std::vector<std::uint8_t> raw_roots;

    // Parsed high-precision oracle ground truth (always populated in DD106 for fast zero-dep eval)
    std::vector<DDComplex> oracle_roots_dd;   // length total_roots
    std::vector<std::size_t> poly_root_index; // length N + 1 (element index into oracle_roots_dd)
    std::vector<double> oracle_radii;         // length total_roots (optional)
    std::vector<std::int32_t> oracle_clusters;// length total_roots (optional)
    std::vector<double> oracle_kappa;         // length total_roots (optional)
    std::vector<DDComplex> planted_roots_dd;  // length total_roots (optional)

    // Exact MP strings when coeff_encoding is MP_DYADIC / MP_RATIONAL
    std::vector<std::string> mp_coeffs_str;   // length total_coeffs
    std::vector<std::size_t> poly_coeff_index;// length N + 1
    std::vector<std::string> mp_roots_str;    // length total_roots (when root_encoding == MP_DYADIC)

    // Convenient double/complex<double> coefficients (ascending c_0..c_D) for fast backward error
    std::vector<double> coeffs_real_f64;
    std::vector<std::complex<double>> coeffs_cmplx_f64;
    std::vector<float> coeffs_real_f32;
    std::vector<std::complex<float>> coeffs_cmplx_f32;

    std::size_t num_polys() const { return records.size(); }
    std::size_t num_lanes() const { return lane_offsets.empty() ? 0 : lane_offsets.size() - 1; }
    bool is_uniform_degree() const { return header.degree_min == header.degree_max; }
    bool is_uniform_steps() const { return (header.flags & FLAG_UNIFORM_STEPS) != 0 && header.uniform_steps >= 1; }

    std::pair<std::size_t, std::size_t> lane_step_of(std::size_t poly_idx) const {
        auto it = std::upper_bound(lane_offsets.begin(), lane_offsets.end(), static_cast<std::uint32_t>(poly_idx));
        std::size_t lane = (it == lane_offsets.begin()) ? 0 : static_cast<std::size_t>((it - lane_offsets.begin()) - 1);
        std::size_t step = poly_idx - lane_offsets[lane];
        return {lane, step};
    }

    // Extract a subset of whole lanes (used by stratified sampler and 1-case repro exporter)
    LoadedDataset subset_lanes(const std::vector<std::size_t>& selected_lanes,
                               const std::string& override_dataset_id = "") const {
        LoadedDataset sub;
        sub.header = header;
        sub.meta = meta;
        if (!override_dataset_id.empty()) {
            sub.meta.dataset_id = override_dataset_id;
            sub.meta.raw_json["dataset_id"] = override_dataset_id;
        }
        sub.lane_offsets.push_back(0);
        sub.poly_root_index.push_back(0);
        sub.poly_coeff_index.push_back(0);

        bool all_same_steps = true;
        std::size_t first_steps = 0;
        std::uint32_t dmin = std::numeric_limits<std::uint32_t>::max();
        std::uint32_t dmax = 0;

        for (std::size_t idx = 0; idx < selected_lanes.size(); ++idx) {
            std::size_t m = selected_lanes[idx];
            std::size_t beg = lane_offsets[m];
            std::size_t end = lane_offsets[m + 1];
            std::size_t steps = end - beg;
            if (idx == 0) first_steps = steps;
            else if (steps != first_steps) all_same_steps = false;

            for (std::size_t i = beg; i < end; ++i) {
                PolyRecord rec = records[i];
                std::size_t deg = rec.degree;
                dmin = std::min(dmin, rec.degree);
                dmax = std::max(dmax, rec.degree);

                // Copy raw coeff slice
                std::size_t c_start = static_cast<std::size_t>(rec.coeff_byte_offset);
                std::size_t c_end = (i + 1 < records.size())
                    ? static_cast<std::size_t>(records[i + 1].coeff_byte_offset)
                    : raw_coeffs.size();
                rec.coeff_byte_offset = sub.raw_coeffs.size();
                sub.raw_coeffs.insert(sub.raw_coeffs.end(),
                                      raw_coeffs.begin() + static_cast<std::ptrdiff_t>(c_start),
                                      raw_coeffs.begin() + static_cast<std::ptrdiff_t>(c_end));

                // Copy raw root slice
                std::size_t r_start = static_cast<std::size_t>(rec.root_byte_offset);
                std::size_t r_end = (i + 1 < records.size())
                    ? static_cast<std::size_t>(records[i + 1].root_byte_offset)
                    : raw_roots.size();
                rec.root_byte_offset = sub.raw_roots.size();
                sub.raw_roots.insert(sub.raw_roots.end(),
                                     raw_roots.begin() + static_cast<std::ptrdiff_t>(r_start),
                                     raw_roots.begin() + static_cast<std::ptrdiff_t>(r_end));

                sub.records.push_back(rec);
                sub.local_ids.push_back(local_ids[i]);
                sub.case_ids.push_back(case_ids[i]); // Preserve original case_id for traceability!
                if (!step_deltas.empty()) sub.step_deltas.push_back(step_deltas[i]);

                std::size_t r0 = poly_root_index[i], r1 = poly_root_index[i + 1];
                sub.oracle_roots_dd.insert(sub.oracle_roots_dd.end(),
                                           oracle_roots_dd.begin() + static_cast<std::ptrdiff_t>(r0),
                                           oracle_roots_dd.begin() + static_cast<std::ptrdiff_t>(r1));
                if (!oracle_radii.empty()) {
                    sub.oracle_radii.insert(sub.oracle_radii.end(),
                                            oracle_radii.begin() + static_cast<std::ptrdiff_t>(r0),
                                            oracle_radii.begin() + static_cast<std::ptrdiff_t>(r1));
                }
                if (!oracle_clusters.empty()) {
                    sub.oracle_clusters.insert(sub.oracle_clusters.end(),
                                               oracle_clusters.begin() + static_cast<std::ptrdiff_t>(r0),
                                               oracle_clusters.begin() + static_cast<std::ptrdiff_t>(r1));
                }
                if (!oracle_kappa.empty()) {
                    sub.oracle_kappa.insert(sub.oracle_kappa.end(),
                                            oracle_kappa.begin() + static_cast<std::ptrdiff_t>(r0),
                                            oracle_kappa.begin() + static_cast<std::ptrdiff_t>(r1));
                }
                if (!planted_roots_dd.empty()) {
                    sub.planted_roots_dd.insert(sub.planted_roots_dd.end(),
                                                planted_roots_dd.begin() + static_cast<std::ptrdiff_t>(r0),
                                                planted_roots_dd.begin() + static_cast<std::ptrdiff_t>(r1));
                }
                if (!mp_roots_str.empty()) {
                    sub.mp_roots_str.insert(sub.mp_roots_str.end(),
                                            mp_roots_str.begin() + static_cast<std::ptrdiff_t>(r0),
                                            mp_roots_str.begin() + static_cast<std::ptrdiff_t>(r1));
                }
                sub.poly_root_index.push_back(sub.oracle_roots_dd.size());

                std::size_t ci0 = poly_coeff_index[i], ci1 = poly_coeff_index[i + 1];
                if (!mp_coeffs_str.empty()) {
                    sub.mp_coeffs_str.insert(sub.mp_coeffs_str.end(),
                                             mp_coeffs_str.begin() + static_cast<std::ptrdiff_t>(ci0),
                                             mp_coeffs_str.begin() + static_cast<std::ptrdiff_t>(ci1));
                }
                if (!coeffs_real_f64.empty()) {
                    sub.coeffs_real_f64.insert(sub.coeffs_real_f64.end(),
                                               coeffs_real_f64.begin() + static_cast<std::ptrdiff_t>(ci0),
                                               coeffs_real_f64.begin() + static_cast<std::ptrdiff_t>(ci1));
                }
                if (!coeffs_cmplx_f64.empty()) {
                    sub.coeffs_cmplx_f64.insert(sub.coeffs_cmplx_f64.end(),
                                                coeffs_cmplx_f64.begin() + static_cast<std::ptrdiff_t>(ci0),
                                                coeffs_cmplx_f64.begin() + static_cast<std::ptrdiff_t>(ci1));
                }
                if (!coeffs_real_f32.empty()) {
                    sub.coeffs_real_f32.insert(sub.coeffs_real_f32.end(),
                                               coeffs_real_f32.begin() + static_cast<std::ptrdiff_t>(ci0),
                                               coeffs_real_f32.begin() + static_cast<std::ptrdiff_t>(ci1));
                }
                if (!coeffs_cmplx_f32.empty()) {
                    sub.coeffs_cmplx_f32.insert(sub.coeffs_cmplx_f32.end(),
                                                coeffs_cmplx_f32.begin() + static_cast<std::ptrdiff_t>(ci0),
                                                coeffs_cmplx_f32.begin() + static_cast<std::ptrdiff_t>(ci1));
                }
                sub.poly_coeff_index.push_back(sub.poly_coeff_index.back() + deg + 1);
            }
            sub.lane_offsets.push_back(static_cast<std::uint32_t>(sub.records.size()));
        }

        sub.header.num_polys = static_cast<std::uint32_t>(sub.records.size());
        sub.header.num_lanes = static_cast<std::uint32_t>(selected_lanes.size());
        sub.header.uniform_steps = (all_same_steps && first_steps >= 1) ? static_cast<std::uint32_t>(first_steps) : 0u;
        if (sub.header.uniform_steps >= 1) sub.header.flags |= FLAG_UNIFORM_STEPS;
        else sub.header.flags &= ~FLAG_UNIFORM_STEPS;
        sub.header.flags |= FLAG_HAS_CASE_NAMES; // Preserve exact local/case names in subset
        sub.header.degree_min = sub.records.empty() ? 0u : dmin;
        sub.header.degree_max = sub.records.empty() ? 0u : dmax;
        sub.header.total_coeffs = sub.poly_coeff_index.back();
        sub.header.total_roots = sub.poly_root_index.back();
        return sub;
    }
};

// ---------------- .pbench v1 Reader ----------------
class PbenchReader {
public:
    static LoadedDataset load_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Cannot open .pbench file: " + path);
        std::streamsize sz = ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
        if (sz > 0 && !ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
            throw std::runtime_error("Failed reading .pbench file: " + path);
        }
        return load_bytes(bytes.data(), bytes.size());
    }

    static LoadedDataset load_bytes(const std::uint8_t* data, std::size_t len) {
        std::vector<std::uint8_t> inflated;
        if (is_gzip_bytes(data, len)) {
            inflated = gzip_decompress(data, len);
            data = inflated.data();
            len = inflated.size();
        }
        LoadedDataset ds;
        ds.header = PbenchHeader::deserialize(data, len);

        struct Sec { std::uint64_t off; std::uint64_t sz; };
        std::unordered_map<std::uint32_t, Sec> secs;
        std::size_t tbl_off = static_cast<std::size_t>(ds.header.section_table_offset);
        std::size_t tbl_end = tbl_off + static_cast<std::size_t>(ds.header.num_sections) * PBENCH_SECTION_ENTRY_BYTES;
        if (tbl_end > len) throw std::runtime_error("Truncated section directory");
        for (std::uint32_t i = 0; i < ds.header.num_sections; ++i) {
            const std::uint8_t* e = data + tbl_off + static_cast<std::size_t>(i) * PBENCH_SECTION_ENTRY_BYTES;
            std::uint32_t id = get_u32_le(e);
            std::uint64_t off = get_u64_le(e + 8);
            std::uint64_t sz = get_u64_le(e + 16);
            if (off + sz > len) throw std::runtime_error("Section exceeds file bounds");
            secs[id] = {off, sz};
        }

        // 1. Metadata JSON
        if (secs.count(SEC_METADATA_JSON)) {
            auto s = secs[SEC_METADATA_JSON];
            std::string json_str(reinterpret_cast<const char*>(data + s.off), static_cast<std::size_t>(s.sz));
            ds.meta = DatasetMeta::from_json(JsonValue::parse(json_str));
        }

        // 2. Poly Index
        if (!secs.count(SEC_POLY_INDEX)) throw std::runtime_error("Missing SEC_POLY_INDEX");
        {
            auto s = secs[SEC_POLY_INDEX];
            if (s.sz != static_cast<std::uint64_t>(ds.header.num_polys) * PBENCH_POLY_RECORD_BYTES) {
                throw std::runtime_error("SEC_POLY_INDEX size mismatch");
            }
            ds.records.resize(ds.header.num_polys);
            for (std::uint32_t i = 0; i < ds.header.num_polys; ++i) {
                const std::uint8_t* r = data + s.off + static_cast<std::size_t>(i) * PBENCH_POLY_RECORD_BYTES;
                PolyRecord rec;
                rec.degree = get_u32_le(r + 0);
                rec.exact_nreal = get_i32_le(r + 4);
                rec.coeff_byte_offset = get_u64_le(r + 8);
                rec.root_byte_offset = get_u64_le(r + 16);
                rec.coeff_hash = get_u64_le(r + 24);
                rec.case_name_offset = get_u32_le(r + 32);
                rec.case_name_len = get_u32_le(r + 36);
                ds.records[i] = rec;
            }
        }

        // 4. Lane Offsets
        if (secs.count(SEC_LANE_OFFSETS)) {
            auto s = secs[SEC_LANE_OFFSETS];
            std::size_t cnt = static_cast<std::size_t>(s.sz / 4);
            ds.lane_offsets.resize(cnt);
            for (std::size_t i = 0; i < cnt; ++i) {
                ds.lane_offsets[i] = get_u32_le(data + s.off + i * 4);
            }
        } else {
            // Default: INDEPENDENT (L = N, 1 step per lane)
            ds.lane_offsets.resize(ds.header.num_polys + 1);
            for (std::uint32_t i = 0; i <= ds.header.num_polys; ++i) ds.lane_offsets[i] = i;
        }

        // 3. String Table & canonical case_ids
        const char* str_tbl = nullptr;
        std::size_t str_tbl_sz = 0;
        if (secs.count(SEC_STRING_TABLE)) {
            str_tbl = reinterpret_cast<const char*>(data + secs[SEC_STRING_TABLE].off);
            str_tbl_sz = static_cast<std::size_t>(secs[SEC_STRING_TABLE].sz);
        }
        ds.local_ids.resize(ds.header.num_polys);
        ds.case_ids.resize(ds.header.num_polys);
        for (std::size_t i = 0; i < ds.header.num_polys; ++i) {
            const auto& rec = ds.records[i];
            std::string lid;
            if (rec.case_name_len > 0 && str_tbl != nullptr &&
                rec.case_name_offset + rec.case_name_len <= str_tbl_sz) {
                lid.assign(str_tbl + rec.case_name_offset, rec.case_name_len);
            } else if (ds.header.dataset_kind == DatasetKind::SEQUENCE) {
                auto ls = ds.lane_step_of(i);
                char buf[64];
                std::snprintf(buf, sizeof(buf), "seq%04zu_step%02zu", ls.first, ls.second);
                lid = buf;
            } else {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%06zu", i);
                lid = buf;
            }
            ds.local_ids[i] = lid;
            // If lid already contains '/' (e.g., promoted repro preserving original case_id), keep it
            if (lid.find('/') != std::string::npos) {
                ds.case_ids[i] = lid;
            } else {
                ds.case_ids[i] = ds.meta.dataset_id + "/" + lid;
            }
        }

        // 5. Step Deltas
        if (secs.count(SEC_STEP_DELTAS)) {
            auto s = secs[SEC_STEP_DELTAS];
            std::size_t cnt = static_cast<std::size_t>(s.sz / 8);
            ds.step_deltas.resize(cnt);
            for (std::size_t i = 0; i < cnt; ++i) ds.step_deltas[i] = get_f64_le(data + s.off + i * 8);
        }

        // 6. Coefficients
        if (!secs.count(SEC_COEFFS)) throw std::runtime_error("Missing SEC_COEFFS");
        {
            auto s = secs[SEC_COEFFS];
            ds.raw_coeffs.assign(data + s.off, data + s.off + s.sz);
            ds.poly_coeff_index.reserve(ds.header.num_polys + 1);
            ds.poly_coeff_index.push_back(0);
            bool cpx = ds.header.is_complex_coeffs;
            if (!cpx) {
                ds.coeffs_real_f64.reserve(static_cast<std::size_t>(ds.header.total_coeffs));
                ds.coeffs_real_f32.reserve(static_cast<std::size_t>(ds.header.total_coeffs));
            } else {
                ds.coeffs_cmplx_f64.reserve(static_cast<std::size_t>(ds.header.total_coeffs));
                ds.coeffs_cmplx_f32.reserve(static_cast<std::size_t>(ds.header.total_coeffs));
            }
            for (std::size_t i = 0; i < ds.header.num_polys; ++i) {
                std::size_t nc = ds.records[i].degree + 1;
                std::size_t off = static_cast<std::size_t>(ds.records[i].coeff_byte_offset);
                for (std::size_t k = 0; k < nc; ++k) {
                    if (ds.header.coeff_encoding == NumericType::FP32) {
                        if (!cpx) {
                            float v = get_f32_le(ds.raw_coeffs.data() + off);
                            off += 4;
                            ds.coeffs_real_f32.push_back(v);
                            ds.coeffs_real_f64.push_back(static_cast<double>(v));
                        } else {
                            float re = get_f32_le(ds.raw_coeffs.data() + off);
                            float im = get_f32_le(ds.raw_coeffs.data() + off + 4);
                            off += 8;
                            ds.coeffs_cmplx_f32.emplace_back(re, im);
                            ds.coeffs_cmplx_f64.emplace_back(static_cast<double>(re), static_cast<double>(im));
                        }
                    } else if (ds.header.coeff_encoding == NumericType::FP64) {
                        if (!cpx) {
                            double v = get_f64_le(ds.raw_coeffs.data() + off);
                            off += 8;
                            ds.coeffs_real_f64.push_back(v);
                            ds.coeffs_real_f32.push_back(static_cast<float>(v));
                        } else {
                            double re = get_f64_le(ds.raw_coeffs.data() + off);
                            double im = get_f64_le(ds.raw_coeffs.data() + off + 8);
                            off += 16;
                            ds.coeffs_cmplx_f64.emplace_back(re, im);
                            ds.coeffs_cmplx_f32.emplace_back(static_cast<float>(re), static_cast<float>(im));
                        }
                    } else if (ds.header.coeff_encoding == NumericType::DD106) {
                        if (!cpx) {
                            double hi = get_f64_le(ds.raw_coeffs.data() + off);
                            double lo = get_f64_le(ds.raw_coeffs.data() + off + 8);
                            off += 16;
                            ds.coeffs_real_f64.push_back(hi + lo);
                            ds.coeffs_real_f32.push_back(static_cast<float>(hi + lo));
                        } else {
                            double rh = get_f64_le(ds.raw_coeffs.data() + off);
                            double rl = get_f64_le(ds.raw_coeffs.data() + off + 8);
                            double ih = get_f64_le(ds.raw_coeffs.data() + off + 16);
                            double il = get_f64_le(ds.raw_coeffs.data() + off + 24);
                            off += 32;
                            ds.coeffs_cmplx_f64.emplace_back(rh + rl, ih + il);
                            ds.coeffs_cmplx_f32.emplace_back(static_cast<float>(rh + rl), static_cast<float>(ih + il));
                        }
                    } else if (ds.header.coeff_encoding == NumericType::QD212) {
                        if (!cpx) {
                            double hi = get_f64_le(ds.raw_coeffs.data() + off);
                            double lo = get_f64_le(ds.raw_coeffs.data() + off + 8);
                            off += 32;
                            ds.coeffs_real_f64.push_back(hi + lo);
                            ds.coeffs_real_f32.push_back(static_cast<float>(hi + lo));
                        } else {
                            double rh = get_f64_le(ds.raw_coeffs.data() + off);
                            double rl = get_f64_le(ds.raw_coeffs.data() + off + 8);
                            double ih = get_f64_le(ds.raw_coeffs.data() + off + 32);
                            double il = get_f64_le(ds.raw_coeffs.data() + off + 40);
                            off += 64;
                            ds.coeffs_cmplx_f64.emplace_back(rh + rl, ih + il);
                            ds.coeffs_cmplx_f32.emplace_back(static_cast<float>(rh + rl), static_cast<float>(ih + il));
                        }
                    } else {
                        // MP_DYADIC or MP_RATIONAL: length-prefixed UTF-8 string
                        std::uint32_t slen = get_u32_le(ds.raw_coeffs.data() + off);
                        off += 4;
                        std::string cs(reinterpret_cast<const char*>(ds.raw_coeffs.data() + off), slen);
                        off += slen;
                        ds.mp_coeffs_str.push_back(cs);
                        DDComplex v = parse_mp_complex_to_dd(cs);
                        if (!cpx) {
                            ds.coeffs_real_f64.push_back(v.re());
                            ds.coeffs_real_f32.push_back(static_cast<float>(v.re()));
                        } else {
                            ds.coeffs_cmplx_f64.push_back(v.to_complex());
                            ds.coeffs_cmplx_f32.emplace_back(static_cast<float>(v.re()), static_cast<float>(v.im()));
                        }
                    }
                }
                ds.poly_coeff_index.push_back(ds.poly_coeff_index.back() + nc);
            }
        }

        // 7. Oracle Roots
        if (!secs.count(SEC_ROOTS)) throw std::runtime_error("Missing SEC_ROOTS");
        {
            auto s = secs[SEC_ROOTS];
            ds.raw_roots.assign(data + s.off, data + s.off + s.sz);
            ds.poly_root_index.reserve(ds.header.num_polys + 1);
            ds.poly_root_index.push_back(0);
            ds.oracle_roots_dd.reserve(static_cast<std::size_t>(ds.header.total_roots));
            for (std::size_t i = 0; i < ds.header.num_polys; ++i) {
                std::size_t deg = ds.records[i].degree;
                std::size_t off = static_cast<std::size_t>(ds.records[i].root_byte_offset);
                for (std::size_t r = 0; r < deg; ++r) {
                    if (ds.header.root_encoding == NumericType::DD106) {
                        DDComplex z;
                        z.re_hi = get_f64_le(ds.raw_roots.data() + off);
                        z.re_lo = get_f64_le(ds.raw_roots.data() + off + 8);
                        z.im_hi = get_f64_le(ds.raw_roots.data() + off + 16);
                        z.im_lo = get_f64_le(ds.raw_roots.data() + off + 24);
                        off += 32;
                        ds.oracle_roots_dd.push_back(z);
                    } else if (ds.header.root_encoding == NumericType::QD212) {
                        DDComplex z;
                        z.re_hi = get_f64_le(ds.raw_roots.data() + off);
                        z.re_lo = get_f64_le(ds.raw_roots.data() + off + 8);
                        z.im_hi = get_f64_le(ds.raw_roots.data() + off + 32);
                        z.im_lo = get_f64_le(ds.raw_roots.data() + off + 40);
                        off += 64;
                        ds.oracle_roots_dd.push_back(z);
                    } else {
                        std::uint32_t slen = get_u32_le(ds.raw_roots.data() + off);
                        off += 4;
                        std::string rs(reinterpret_cast<const char*>(ds.raw_roots.data() + off), slen);
                        off += slen;
                        ds.mp_roots_str.push_back(rs);
                        ds.oracle_roots_dd.push_back(parse_mp_complex_to_dd(rs));
                    }
                }
                ds.poly_root_index.push_back(ds.oracle_roots_dd.size());
            }
        }

        // 8-11. Optional Oracle Metadata
        if (secs.count(SEC_ORACLE_RADII)) {
            auto s = secs[SEC_ORACLE_RADII];
            std::size_t cnt = static_cast<std::size_t>(s.sz / 8);
            ds.oracle_radii.resize(cnt);
            for (std::size_t i = 0; i < cnt; ++i) ds.oracle_radii[i] = get_f64_le(data + s.off + i * 8);
        }
        if (secs.count(SEC_ORACLE_CLUSTERS)) {
            auto s = secs[SEC_ORACLE_CLUSTERS];
            std::size_t cnt = static_cast<std::size_t>(s.sz / 4);
            ds.oracle_clusters.resize(cnt);
            for (std::size_t i = 0; i < cnt; ++i) ds.oracle_clusters[i] = get_i32_le(data + s.off + i * 4);
        }
        if (secs.count(SEC_ORACLE_KAPPA)) {
            auto s = secs[SEC_ORACLE_KAPPA];
            std::size_t cnt = static_cast<std::size_t>(s.sz / 8);
            ds.oracle_kappa.resize(cnt);
            for (std::size_t i = 0; i < cnt; ++i) ds.oracle_kappa[i] = get_f64_le(data + s.off + i * 8);
        }
        if (secs.count(SEC_PLANTED_ROOTS)) {
            auto s = secs[SEC_PLANTED_ROOTS];
            std::size_t cnt = static_cast<std::size_t>(s.sz / 32);
            ds.planted_roots_dd.resize(cnt);
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::uint8_t* p = data + s.off + i * 32;
                ds.planted_roots_dd[i] = {
                    get_f64_le(p), get_f64_le(p + 8), get_f64_le(p + 16), get_f64_le(p + 24)
                };
            }
        }

        return ds;
    }
};

// ---------------- .pbench v1 Writer ----------------
class PbenchWriter {
public:
    static std::vector<std::uint8_t> serialize(const LoadedDataset& ds) {
        struct RawSection {
            std::uint32_t id;
            std::vector<std::uint8_t> payload;
        };
        std::vector<RawSection> secs;

        // 1. Metadata JSON
        {
            JsonValue mj = ds.meta.raw_json.is_object() ? ds.meta.raw_json : JsonValue::object();
            if (!ds.meta.dataset_id.empty()) mj["dataset_id"] = ds.meta.dataset_id;
            std::string s = mj.dump();
            secs.push_back({SEC_METADATA_JSON, std::vector<std::uint8_t>(s.begin(), s.end())});
        }

        // Prepare string table if any names present
        std::vector<std::uint8_t> str_table;
        bool write_names = (ds.header.flags & FLAG_HAS_CASE_NAMES) != 0;
        std::vector<PolyRecord> recs = ds.records;
        if (write_names) {
            for (std::size_t i = 0; i < recs.size(); ++i) {
                const std::string& nm = (i < ds.case_ids.size() && ds.case_ids[i].find('/') != std::string::npos &&
                                         ds.case_ids[i].rfind(ds.meta.dataset_id + "/", 0) != 0)
                    ? ds.case_ids[i]
                    : (i < ds.local_ids.size() ? ds.local_ids[i] : std::string());
                recs[i].case_name_offset = static_cast<std::uint32_t>(str_table.size());
                recs[i].case_name_len = static_cast<std::uint32_t>(nm.size());
                str_table.insert(str_table.end(), nm.begin(), nm.end());
            }
        }

        // 2. Poly Index
        {
            std::vector<std::uint8_t> idx(recs.size() * PBENCH_POLY_RECORD_BYTES);
            for (std::size_t i = 0; i < recs.size(); ++i) {
                std::uint8_t* p = idx.data() + i * PBENCH_POLY_RECORD_BYTES;
                put_u32_le(p + 0, recs[i].degree);
                put_i32_le(p + 4, recs[i].exact_nreal);
                put_u64_le(p + 8, recs[i].coeff_byte_offset);
                put_u64_le(p + 16, recs[i].root_byte_offset);
                put_u64_le(p + 24, recs[i].coeff_hash);
                put_u32_le(p + 32, recs[i].case_name_offset);
                put_u32_le(p + 36, recs[i].case_name_len);
            }
            secs.push_back({SEC_POLY_INDEX, std::move(idx)});
        }

        if (!str_table.empty()) {
            secs.push_back({SEC_STRING_TABLE, std::move(str_table)});
        }
        if (!ds.lane_offsets.empty() && ds.header.dataset_kind == DatasetKind::SEQUENCE) {
            std::vector<std::uint8_t> lo(ds.lane_offsets.size() * 4);
            for (std::size_t i = 0; i < ds.lane_offsets.size(); ++i) {
                put_u32_le(lo.data() + i * 4, ds.lane_offsets[i]);
            }
            secs.push_back({SEC_LANE_OFFSETS, std::move(lo)});
        }
        if (!ds.step_deltas.empty()) {
            std::vector<std::uint8_t> sd(ds.step_deltas.size() * 8);
            for (std::size_t i = 0; i < ds.step_deltas.size(); ++i) {
                put_f64_le(sd.data() + i * 8, ds.step_deltas[i]);
            }
            secs.push_back({SEC_STEP_DELTAS, std::move(sd)});
        }

        secs.push_back({SEC_COEFFS, ds.raw_coeffs});
        secs.push_back({SEC_ROOTS, ds.raw_roots});

        if (!ds.oracle_radii.empty()) {
            std::vector<std::uint8_t> b(ds.oracle_radii.size() * 8);
            for (std::size_t i = 0; i < ds.oracle_radii.size(); ++i) put_f64_le(b.data() + i * 8, ds.oracle_radii[i]);
            secs.push_back({SEC_ORACLE_RADII, std::move(b)});
        }
        if (!ds.oracle_clusters.empty()) {
            std::vector<std::uint8_t> b(ds.oracle_clusters.size() * 4);
            for (std::size_t i = 0; i < ds.oracle_clusters.size(); ++i) put_i32_le(b.data() + i * 4, ds.oracle_clusters[i]);
            secs.push_back({SEC_ORACLE_CLUSTERS, std::move(b)});
        }
        if (!ds.oracle_kappa.empty()) {
            std::vector<std::uint8_t> b(ds.oracle_kappa.size() * 8);
            for (std::size_t i = 0; i < ds.oracle_kappa.size(); ++i) put_f64_le(b.data() + i * 8, ds.oracle_kappa[i]);
            secs.push_back({SEC_ORACLE_KAPPA, std::move(b)});
        }
        if (!ds.planted_roots_dd.empty()) {
            std::vector<std::uint8_t> b(ds.planted_roots_dd.size() * 32);
            for (std::size_t i = 0; i < ds.planted_roots_dd.size(); ++i) {
                std::uint8_t* p = b.data() + i * 32;
                put_f64_le(p, ds.planted_roots_dd[i].re_hi);
                put_f64_le(p + 8, ds.planted_roots_dd[i].re_lo);
                put_f64_le(p + 16, ds.planted_roots_dd[i].im_hi);
                put_f64_le(p + 24, ds.planted_roots_dd[i].im_lo);
            }
            secs.push_back({SEC_PLANTED_ROOTS, std::move(b)});
        }

        PbenchHeader h = ds.header;
        h.num_sections = static_cast<std::uint32_t>(secs.size());
        h.section_table_offset = PBENCH_HEADER_BYTES;
        if (!ds.oracle_radii.empty()) h.flags |= FLAG_HAS_ORACLE_RADII;
        if (!ds.oracle_clusters.empty()) h.flags |= FLAG_HAS_CLUSTERS;
        if (!ds.oracle_kappa.empty()) h.flags |= FLAG_HAS_KAPPA;
        if (!ds.step_deltas.empty()) h.flags |= FLAG_HAS_STEP_DELTAS;
        if (!ds.planted_roots_dd.empty()) h.flags |= FLAG_HAS_PLANTED;

        std::size_t data_off = PBENCH_HEADER_BYTES + secs.size() * PBENCH_SECTION_ENTRY_BYTES;
        std::size_t total_size = data_off;
        for (const auto& s : secs) total_size += s.payload.size();

        std::vector<std::uint8_t> out;
        out.reserve(total_size);
        auto hdr_bytes = h.serialize();
        out.insert(out.end(), hdr_bytes.begin(), hdr_bytes.end());

        std::uint64_t cur_off = data_off;
        for (const auto& s : secs) {
            std::uint8_t ent[PBENCH_SECTION_ENTRY_BYTES]{};
            put_u32_le(ent + 0, s.id);
            put_u32_le(ent + 4, 0u);
            put_u64_le(ent + 8, cur_off);
            put_u64_le(ent + 16, s.payload.size());
            out.insert(out.end(), ent, ent + PBENCH_SECTION_ENTRY_BYTES);
            cur_off += s.payload.size();
        }
        for (const auto& s : secs) {
            out.insert(out.end(), s.payload.begin(), s.payload.end());
        }
        return out;
    }

    static void write_file(const std::string& path, const LoadedDataset& ds) {
        auto bytes = serialize(ds);
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs) throw std::runtime_error("Cannot open .pbench for writing: " + path);
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
};

// ---------------- Pre-Timed Multi-Lane Request & Response Views ----------------

struct EvalOptions {
    double rel_tol = 1e-12;
    double abs_tol = 0.0;
    int target_digits = 25;
    int polish_level = 1;
    double interval_min = 0.0;
    double interval_max = 1.0;
};

template <typename T>
struct SoABatchView {
    int degree = 0;
    std::size_t count = 0;
    const T* data = nullptr; // row-major (degree + 1) x count; coeff k of poly j is data[k * count + j]
    const T* row(int k) const { return data + static_cast<std::size_t>(k) * count; }
};

template <typename T>
struct LaneView {
    std::size_t lane_idx = 0;
    std::size_t num_steps = 0;
    const std::uint32_t* degrees = nullptr;     // length num_steps
    const std::size_t* coeff_offsets = nullptr; // length num_steps (into coeffs_aos)
    const T* coeffs_aos = nullptr;              // contiguous AoS coeffs for this lane
    const T* step_coeffs(std::size_t t) const { return coeffs_aos + coeff_offsets[t]; }
    int step_degree(std::size_t t) const { return static_cast<int>(degrees[t]); }
};

struct MultiLaneRequest {
    int degree = -1;                  // uniform degree if >= 0, else -1
    std::size_t num_lanes = 0;        // L
    std::size_t uniform_steps = 0;    // T >= 1 if uniform, else 0
    std::size_t num_polys = 0;        // N
    bool is_complex = false;
    bool ascending = true;
    NumericType coeff_type = NumericType::FP64;
    EvalMode mode = EvalMode::STANDARD;
    EvalOptions options;

    // Backing pre-materialized buffers (built outside timing loop!)
    std::vector<double> flat_soa_f64;
    std::vector<std::complex<double>> flat_soa_cf64;
    std::vector<float> flat_soa_f32;
    std::vector<std::complex<float>> flat_soa_cf32;

    // Step-major SoA for uniform_steps >= 1: step t occupies [t*(D+1)*L .. (t+1)*(D+1)*L)
    std::vector<double> step_soa_f64;
    std::vector<std::complex<double>> step_soa_cf64;
    std::vector<float> step_soa_f32;
    std::vector<std::complex<float>> step_soa_cf32;

    // AoS per-poly backing (supports variable degree, ragged lanes, and ScalarLaneAdapter)
    std::vector<double> aos_f64;
    std::vector<std::complex<double>> aos_cf64;
    std::vector<float> aos_f32;
    std::vector<std::complex<float>> aos_cf32;
    std::vector<std::string> aos_mp_str;

    std::vector<std::uint32_t> lane_offsets; // length L + 1
    std::vector<std::uint32_t> degrees;      // length N
    std::vector<std::size_t> coeff_offsets;  // length N (into aos_*)
    std::vector<std::size_t> root_offsets;   // length N (into response flat arrays)

    template <typename T>
    SoABatchView<T> flat_view() const;

    template <typename T>
    SoABatchView<T> step_view(std::size_t t) const;

    template <typename T>
    LaneView<T> lane(std::size_t m) const;

    static MultiLaneRequest prepare_from_dataset(const LoadedDataset& ds,
                                                 NumericType target_type,
                                                 LayoutPreference layout,
                                                 EvalMode mode,
                                                 EvalOptions opts = {}) {
        MultiLaneRequest req;
        req.degree = ds.is_uniform_degree() ? static_cast<int>(ds.header.degree_min) : -1;
        req.num_lanes = ds.num_lanes();
        req.uniform_steps = ds.is_uniform_steps() ? ds.header.uniform_steps : 0;
        req.num_polys = ds.num_polys();
        req.is_complex = ds.header.is_complex_coeffs;
        req.ascending = (layout == LayoutPreference::SoA_Ascending || layout == LayoutPreference::AoS_Ascending);
        req.coeff_type = target_type;
        req.mode = mode;
        req.options = opts;
        req.lane_offsets = ds.lane_offsets;
        req.degrees.resize(req.num_polys);
        req.coeff_offsets.resize(req.num_polys);
        req.root_offsets.resize(req.num_polys);

        std::size_t c_acc = 0, r_acc = 0;
        for (std::size_t i = 0; i < req.num_polys; ++i) {
            req.degrees[i] = ds.records[i].degree;
            req.coeff_offsets[i] = c_acc;
            req.root_offsets[i] = r_acc;
            c_acc += ds.records[i].degree + 1;
            r_acc += ds.records[i].degree;
        }

        // Populate AoS buffers (always available for lane(m) & scalar adapters)
        auto fill_aos = [&](auto& dst, const auto& src) {
            dst.resize(c_acc);
            for (std::size_t i = 0; i < req.num_polys; ++i) {
                std::size_t nc = req.degrees[i] + 1;
                std::size_t s0 = ds.poly_coeff_index[i];
                std::size_t d0 = req.coeff_offsets[i];
                for (std::size_t k = 0; k < nc; ++k) {
                    std::size_t sk = req.ascending ? k : (nc - 1 - k);
                    dst[d0 + k] = src[s0 + sk];
                }
            }
        };

        if (!req.is_complex) {
            fill_aos(req.aos_f64, ds.coeffs_real_f64);
            fill_aos(req.aos_f32, ds.coeffs_real_f32);
        } else {
            fill_aos(req.aos_cf64, ds.coeffs_cmplx_f64);
            fill_aos(req.aos_cf32, ds.coeffs_cmplx_f32);
        }
        if (!ds.mp_coeffs_str.empty()) {
            fill_aos(req.aos_mp_str, ds.mp_coeffs_str);
        }

        // Populate flat SoA and step-major SoA when degree is uniform
        if (req.degree >= 0 && req.num_polys > 0) {
            std::size_t nc = static_cast<std::size_t>(req.degree) + 1;
            auto fill_soa = [&](auto& flat_dst, auto& step_dst, const auto& aos_src) {
                flat_dst.resize(nc * req.num_polys);
                for (std::size_t i = 0; i < req.num_polys; ++i) {
                    std::size_t d0 = req.coeff_offsets[i];
                    for (std::size_t k = 0; k < nc; ++k) {
                        flat_dst[k * req.num_polys + i] = aos_src[d0 + k];
                    }
                }
                if (req.uniform_steps >= 1) {
                    std::size_t L = req.num_lanes;
                    std::size_t T = req.uniform_steps;
                    step_dst.resize(T * nc * L);
                    for (std::size_t m = 0; m < L; ++m) {
                        std::size_t base = req.lane_offsets[m];
                        for (std::size_t t = 0; t < T; ++t) {
                            std::size_t i = base + t;
                            std::size_t d0 = req.coeff_offsets[i];
                            for (std::size_t k = 0; k < nc; ++k) {
                                step_dst[(t * nc + k) * L + m] = aos_src[d0 + k];
                            }
                        }
                    }
                }
            };
            if (!req.is_complex) {
                fill_soa(req.flat_soa_f64, req.step_soa_f64, req.aos_f64);
                fill_soa(req.flat_soa_f32, req.step_soa_f32, req.aos_f32);
            } else {
                fill_soa(req.flat_soa_cf64, req.step_soa_cf64, req.aos_cf64);
                fill_soa(req.flat_soa_cf32, req.step_soa_cf32, req.aos_cf32);
            }
        }
        return req;
    }
};

template <> inline SoABatchView<double> MultiLaneRequest::flat_view<double>() const {
    return {degree, num_polys, flat_soa_f64.data()};
}
template <> inline SoABatchView<std::complex<double>> MultiLaneRequest::flat_view<std::complex<double>>() const {
    return {degree, num_polys, flat_soa_cf64.data()};
}
template <> inline SoABatchView<float> MultiLaneRequest::flat_view<float>() const {
    return {degree, num_polys, flat_soa_f32.data()};
}
template <> inline SoABatchView<std::complex<float>> MultiLaneRequest::flat_view<std::complex<float>>() const {
    return {degree, num_polys, flat_soa_cf32.data()};
}

template <> inline SoABatchView<double> MultiLaneRequest::step_view<double>(std::size_t t) const {
    std::size_t stride = (static_cast<std::size_t>(degree) + 1) * num_lanes;
    return {degree, num_lanes, step_soa_f64.data() + t * stride};
}
template <> inline SoABatchView<std::complex<double>> MultiLaneRequest::step_view<std::complex<double>>(std::size_t t) const {
    std::size_t stride = (static_cast<std::size_t>(degree) + 1) * num_lanes;
    return {degree, num_lanes, step_soa_cf64.data() + t * stride};
}
template <> inline SoABatchView<float> MultiLaneRequest::step_view<float>(std::size_t t) const {
    std::size_t stride = (static_cast<std::size_t>(degree) + 1) * num_lanes;
    return {degree, num_lanes, step_soa_f32.data() + t * stride};
}
template <> inline SoABatchView<std::complex<float>> MultiLaneRequest::step_view<std::complex<float>>(std::size_t t) const {
    std::size_t stride = (static_cast<std::size_t>(degree) + 1) * num_lanes;
    return {degree, num_lanes, step_soa_cf32.data() + t * stride};
}

template <> inline LaneView<double> MultiLaneRequest::lane<double>(std::size_t m) const {
    std::size_t b = lane_offsets[m], e = lane_offsets[m + 1];
    return {m, e - b, degrees.data() + b, coeff_offsets.data() + b, aos_f64.data()};
}
template <> inline LaneView<std::complex<double>> MultiLaneRequest::lane<std::complex<double>>(std::size_t m) const {
    std::size_t b = lane_offsets[m], e = lane_offsets[m + 1];
    return {m, e - b, degrees.data() + b, coeff_offsets.data() + b, aos_cf64.data()};
}
template <> inline LaneView<float> MultiLaneRequest::lane<float>(std::size_t m) const {
    std::size_t b = lane_offsets[m], e = lane_offsets[m + 1];
    return {m, e - b, degrees.data() + b, coeff_offsets.data() + b, aos_f32.data()};
}
template <> inline LaneView<std::complex<float>> MultiLaneRequest::lane<std::complex<float>>(std::size_t m) const {
    std::size_t b = lane_offsets[m], e = lane_offsets[m + 1];
    return {m, e - b, degrees.data() + b, coeff_offsets.data() + b, aos_cf32.data()};
}
template <> inline LaneView<std::string> MultiLaneRequest::lane<std::string>(std::size_t m) const {
    std::size_t b = lane_offsets[m], e = lane_offsets[m + 1];
    return {m, e - b, degrees.data() + b, coeff_offsets.data() + b, aos_mp_str.data()};
}

struct WarmStats {
    std::size_t total_warm_attempts = 0; // count of steps with t >= 1
    std::size_t warm_hits = 0;
    std::size_t warm_misses = 0;
    double hit_rate_pct() const {
        return total_warm_attempts > 0
            ? (100.0 * static_cast<double>(warm_hits) / static_cast<double>(total_warm_attempts))
            : 0.0;
    }
};

struct MultiLaneResponse {
    std::size_t num_polys = 0;
    std::size_t num_lanes = 0;
    std::size_t uniform_steps = 0;
    int uniform_degree = -1;
    std::vector<std::uint32_t> lane_offsets;
    std::vector<std::size_t> root_offsets;
    std::vector<std::uint32_t> degrees;

    // Primary output: AoS complex<double> roots per poly (total_roots)
    std::vector<std::complex<double>> roots;

    // Optional capability channels
    std::vector<int> nreal;                // size num_polys (-1 if unset)
    std::vector<double> radii;             // size total_roots (NaN if unset)
    std::vector<int> cluster_ids;          // size total_roots (-1 if unset)
    std::vector<RootStatus> root_status;   // size total_roots
    std::vector<double> cond;              // size total_roots (NaN if unset)
    std::vector<double> berr;              // size total_roots (NaN if unset)
    std::vector<int> effective_degree;     // size num_polys (-1 if unset)
    std::vector<int> lane_status;          // size num_polys (0 = ok)
    std::vector<std::uint8_t> warm_hit_mask;// size num_polys (0 = cold/miss, 1 = warm hit)
    std::vector<double> first_root;        // size num_polys (NaN if unset / miss)
    std::vector<std::uint8_t> hit_mask;    // size num_polys (0 = miss, 1 = hit in [interval_min, interval_max])
    double interval_min = 0.0;
    double interval_max = 1.0;
    EvalMode eval_mode = EvalMode::STANDARD;
    bool has_certification = false;
    bool has_diagnostics = false;
    bool has_nreal = false;
    bool has_warm_hits = false;
    bool has_dd_escalated = false;
    bool has_interval_roots = false;
    bool has_first_root = false;
    std::size_t dd_escalated_polys = 0;
    WarmStats warm_stats;

    void allocate_for(const MultiLaneRequest& req) {
        num_polys = req.num_polys;
        num_lanes = req.num_lanes;
        uniform_steps = req.uniform_steps;
        uniform_degree = req.degree;
        lane_offsets = req.lane_offsets;
        root_offsets = req.root_offsets;
        degrees = req.degrees;
        std::size_t total_r = 0;
        for (auto d : degrees) total_r += d;

        roots.assign(total_r, {0.0, 0.0});
        nreal.assign(num_polys, -1);
        radii.assign(total_r, std::numeric_limits<double>::quiet_NaN());
        cluster_ids.assign(total_r, -1);
        root_status.assign(total_r, RootStatus::UNCERTIFIED);
        cond.assign(total_r, std::numeric_limits<double>::quiet_NaN());
        berr.assign(total_r, std::numeric_limits<double>::quiet_NaN());
        effective_degree.assign(num_polys, -1);
        lane_status.assign(num_polys, 0);
        warm_hit_mask.assign(num_polys, 0u);
        first_root.assign(num_polys, std::numeric_limits<double>::quiet_NaN());
        hit_mask.assign(num_polys, 0u);
        interval_min = req.options.interval_min;
        interval_max = req.options.interval_max;
        eval_mode = req.mode;
        has_certification = false;
        has_diagnostics = false;
        has_nreal = false;
        has_warm_hits = false;
        has_dd_escalated = false;
        has_interval_roots = false;
        has_first_root = false;
        dd_escalated_polys = 0;
        warm_stats = {};
    }

    std::size_t poly_index(std::size_t m, std::size_t t) const {
        return lane_offsets[m] + t;
    }

    std::complex<double>* poly_roots(std::size_t poly_idx) {
        return roots.data() + root_offsets[poly_idx];
    }
    const std::complex<double>* poly_roots(std::size_t poly_idx) const {
        return roots.data() + root_offsets[poly_idx];
    }

    // Write SoA batch roots (r * N + j) directly into flat response
    void set_flat_roots_soa(const double* re_soa, const double* im_soa) {
        std::size_t D = static_cast<std::size_t>(uniform_degree);
        for (std::size_t j = 0; j < num_polys; ++j) {
            auto* dst = poly_roots(j);
            for (std::size_t r = 0; r < D; ++r) {
                dst[r] = {re_soa[r * num_polys + j], im_soa[r * num_polys + j]};
            }
        }
    }

    // Write SoA step roots (r * L + m) for step t across all L lanes
    void set_step_roots_soa(std::size_t t, const double* re_soa, const double* im_soa,
                            const std::uint8_t* hits = nullptr) {
        std::size_t D = static_cast<std::size_t>(uniform_degree);
        for (std::size_t m = 0; m < num_lanes; ++m) {
            std::size_t idx = poly_index(m, t);
            auto* dst = poly_roots(idx);
            for (std::size_t r = 0; r < D; ++r) {
                dst[r] = {re_soa[r * num_lanes + m], im_soa[r * num_lanes + m]};
            }
            if (hits != nullptr) {
                has_warm_hits = true;
                warm_hit_mask[idx] = hits[m] ? 1u : 0u;
                if (t >= 1) {
                    warm_stats.total_warm_attempts++;
                    if (hits[m]) warm_stats.warm_hits++;
                    else warm_stats.warm_misses++;
                }
            }
        }
    }
};

} // namespace polybench
