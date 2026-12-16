#pragma once
// SPDX-License-Identifier: MIT
// polybench: Federated manifest v1 parser, AI catalog filter, zero-dep SHA-256 verifier, and DatasetStore.

#include "json_lite.hpp"
#include "reader.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace polybench {

// Pure C++17 SHA-256 (FIPS 180-4, zero external dependencies)
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        bitlen_ = 0;
        buf_len_ = 0;
    }

    void update(const std::uint8_t* data, std::size_t len) {
        for (std::size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                transform(buf_);
                bitlen_ += 512;
                buf_len_ = 0;
            }
        }
    }

    std::string final_hex() {
        std::uint64_t total_bits = bitlen_ + static_cast<std::uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) buf_[buf_len_++] = 0;
            transform(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) buf_[buf_len_++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf_[buf_len_++] = static_cast<std::uint8_t>((total_bits >> (8 * i)) & 0xFFu);
        }
        transform(buf_);

        static const char* hex = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<std::size_t>(i * 8 + j)] = hex[(h_[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }

    static std::string hash_bytes(const std::uint8_t* data, std::size_t len) {
        Sha256 s;
        s.update(data, len);
        return s.final_hex();
    }

    static std::string hash_file(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open file for SHA-256: " + path);
        Sha256 s;
        std::array<std::uint8_t, 16384> chunk{};
        while (ifs) {
            ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
            std::streamsize n = ifs.gcount();
            if (n > 0) s.update(chunk.data(), static_cast<std::size_t>(n));
        }
        return s.final_hex();
    }

private:
    static std::uint32_t rotr(std::uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

    void transform(const std::uint8_t block[64]) {
        static constexpr std::uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<std::uint32_t>(block[i * 4]) << 24) |
                   (static_cast<std::uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<std::uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<std::uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a=h_[0], b=h_[1], c=h_[2], d=h_[3], e=h_[4], f=h_[5], g=h_[6], h=h_[7];
        for (int i = 0; i < 64; ++i) {
            std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            std::uint32_t ch = (e & f) ^ ((~e) & g);
            std::uint32_t t1 = h + S1 + ch + K[i] + w[i];
            std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            std::uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0]+=a; h_[1]+=b; h_[2]+=c; h_[3]+=d; h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=h;
    }

    std::uint32_t h_[8]{};
    std::uint64_t bitlen_ = 0;
    std::uint8_t buf_[64]{};
    std::size_t buf_len_ = 0;
};

struct ManifestDataset {
    std::string id;
    std::string file;
    std::string url;
    std::string sha256;
    std::string compression = "none";
    std::uint64_t compressed_size_bytes = 0;
    std::uint64_t size_bytes = 0;
    std::string uncompressed_sha256;
    std::string summary;
    std::string math_family;
    std::vector<std::string> failure_modes_targeted;
    std::vector<std::string> domain_tags;
    std::vector<std::string> tags;
    std::vector<std::string> recommended_for;
    std::string kind = "independent";
    int degree_min = 0;
    int degree_max = 0;
    std::string coeff_domain = "real";
    int coeff_exact_bits = 53;
    int oracle_bits = 256;
    std::size_t num_polys = 0;
    std::size_t num_lanes = 0;
    std::string sampling_policy = "always_full";
    std::size_t default_sample_count = 0;
    std::string manifest_base_dir;
    JsonValue default_gates = JsonValue::object();
    JsonValue certification = JsonValue();

    bool is_certified() const {
        return certification.is_object() &&
               certification.at("status").as_string_or("") == "certified" &&
               !certification.at("cert_hash").as_string_or("").empty();
    }

    static ManifestDataset from_json(const JsonValue& j, const std::string& base_dir) {
        ManifestDataset d;
        d.manifest_base_dir = base_dir;
        d.id = j.at("id").as_string();
        d.file = j.at("file").as_string();
        d.url = j.at("url").as_string();
        d.sha256 = j.at("sha256").as_string();
        std::string default_comp = (d.file.size() >= 3 && d.file.substr(d.file.size() - 3) == ".gz") ? "gzip" : "none";
        d.compression = j.at("compression").as_string_or(default_comp);
        d.compressed_size_bytes = static_cast<std::uint64_t>(j.at("compressed_size_bytes").as_int(0));
        if (j.has("cost_hint") && j.at("cost_hint").is_object()) {
            d.size_bytes = static_cast<std::uint64_t>(j.at("cost_hint").at("size_bytes").as_int(0));
            if (d.compressed_size_bytes == 0) {
                d.compressed_size_bytes = static_cast<std::uint64_t>(
                    j.at("cost_hint").at("compressed_size_bytes").as_int(0));
            }
        }
        d.uncompressed_sha256 = j.at("uncompressed_sha256").as_string_or("");
        d.summary = j.at("summary").as_string();
        d.math_family = j.at("math_family").as_string();
        d.failure_modes_targeted = j.at("failure_modes_targeted").as_string_list();
        d.domain_tags = j.at("domain_tags").as_string_list();
        d.tags = j.at("tags").as_string_list();
        d.recommended_for = j.at("recommended_for").as_string_list();
        d.kind = j.at("kind").as_string_or("independent");
        if (j.at("degree_range").is_array() && j.at("degree_range").as_array().size() == 2) {
            d.degree_min = static_cast<int>(j.at("degree_range").as_array()[0].as_int());
            d.degree_max = static_cast<int>(j.at("degree_range").as_array()[1].as_int());
        }
        d.coeff_domain = j.at("coeff_domain").as_string_or("real");
        d.coeff_exact_bits = static_cast<int>(j.at("coeff_exact_bits").as_int(53));
        d.oracle_bits = static_cast<int>(j.at("oracle_bits").as_int(256));
        d.num_polys = static_cast<std::size_t>(j.at("num_polys").as_int(0));
        d.num_lanes = static_cast<std::size_t>(j.at("num_lanes").as_int(0));
        d.sampling_policy = j.at("sampling_policy").as_string_or("always_full");
        d.default_sample_count = static_cast<std::size_t>(j.at("default_sample_count").as_int(0));
        if (j.has("default_gates")) d.default_gates = j.at("default_gates");
        if (j.has("certification")) d.certification = j.at("certification");
        return d;
    }
};

struct CatalogQuery {
    std::vector<std::string> ids;
    std::vector<std::string> tags;
    std::vector<std::string> exclude_tags;
    std::string math_family;
    std::string failure_mode;
    std::string coeff_domain;
    std::string kind;
    std::string recommended_for;
    int max_coeff_bits = -1; // if >= 0, keep entries with coeff_exact_bits > 0 && <= max_coeff_bits
};

class DatasetStore {
public:
    explicit DatasetStore(std::string cache_dir = "") : cache_dir_(std::move(cache_dir)) {}

    void add_manifest_file(const std::string& manifest_path) {
        std::ifstream ifs(manifest_path);
        if (!ifs) throw std::runtime_error("Cannot open manifest: " + manifest_path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        JsonValue root = JsonValue::parse(oss.str());

        std::string base_dir;
        auto slash = manifest_path.find_last_of("/\\");
        if (slash != std::string::npos) base_dir = manifest_path.substr(0, slash);

        for (const auto& item : root.at("datasets").as_array()) {
            entries_.push_back(ManifestDataset::from_json(item, base_dir));
        }
    }

    std::vector<ManifestDataset> query(const CatalogQuery& q) const {
        auto contains = [](const std::vector<std::string>& vec, const std::string& val) {
            return std::find(vec.begin(), vec.end(), val) != vec.end();
        };
        std::vector<ManifestDataset> out;
        for (const auto& e : entries_) {
            if (!q.ids.empty() && !contains(q.ids, e.id)) continue;
            if (!q.tags.empty()) {
                bool any_tag = false;
                for (const auto& t : q.tags) {
                    if (contains(e.tags, t)) { any_tag = true; break; }
                }
                if (!any_tag) continue;
            }
            if (!q.exclude_tags.empty()) {
                bool excluded = false;
                for (const auto& t : q.exclude_tags) {
                    if (contains(e.tags, t)) { excluded = true; break; }
                }
                if (excluded) continue;
            }
            if (!q.math_family.empty() && e.math_family != q.math_family) continue;
            if (!q.failure_mode.empty() && !contains(e.failure_modes_targeted, q.failure_mode)) continue;
            if (!q.coeff_domain.empty() && e.coeff_domain != q.coeff_domain) continue;
            if (!q.kind.empty() && e.kind != q.kind) continue;
            if (!q.recommended_for.empty() && !contains(e.recommended_for, q.recommended_for)) continue;
            if (q.max_coeff_bits >= 0 && (e.coeff_exact_bits == 0 || e.coeff_exact_bits > q.max_coeff_bits)) continue;
            out.push_back(e);
        }
        return out;
    }

    LoadedDataset load_entry(const ManifestDataset& entry) const {
        bool is_decompressed_cache = false;
        std::string local_path = resolve_local_path(entry, is_decompressed_cache);
        const std::string& expected_sha = is_decompressed_cache ? entry.uncompressed_sha256 : entry.sha256;
        if (!expected_sha.empty() && expected_sha[0] != '<') {
            std::string actual = Sha256::hash_file(local_path);
            if (actual != expected_sha) {
                throw std::runtime_error("SHA-256 mismatch for " + entry.id +
                                         ": expected " + expected_sha + ", got " + actual);
            }
        }
        LoadedDataset ds = PbenchReader::load_file(local_path);
        // Merge manifest defaults if shard header lacked sampling policy
        if (!entry.sampling_policy.empty()) ds.meta.sampling_policy = entry.sampling_policy;
        if (entry.default_sample_count > 0 && ds.meta.default_sample_count == 0) {
            ds.meta.default_sample_count = entry.default_sample_count;
        }
        if (ds.meta.tags.empty()) ds.meta.tags = entry.tags;
        return ds;
    }

private:
    static bool file_exists(const std::string& p) {
        std::ifstream f(p, std::ios::binary);
        return f.good();
    }

    static std::string strip_gz_suffix(const std::string& name) {
        if (name.size() >= 3 && name.substr(name.size() - 3) == ".gz") {
            return name.substr(0, name.size() - 3);
        }
        return "";
    }

    std::string resolve_local_path(const ManifestDataset& e, bool& out_decompressed) const {
        out_decompressed = false;
        auto try_name = [&](const std::string& fname, bool decomp) -> std::string {
            if (fname.empty()) return "";
            if (!cache_dir_.empty()) {
                std::string cand = cache_dir_ + "/" + fname;
                if (file_exists(cand)) { out_decompressed = decomp; return cand; }
            }
            if (!e.manifest_base_dir.empty()) {
                std::string cand = e.manifest_base_dir + "/" + fname;
                if (file_exists(cand)) { out_decompressed = decomp; return cand; }
            }
            if (file_exists(fname)) { out_decompressed = decomp; return fname; }
            return "";
        };
        std::string found = try_name(e.file, false);
        if (!found.empty()) return found;
        std::string raw_name = strip_gz_suffix(e.file);
        if (!raw_name.empty()) {
            found = try_name(raw_name, true);
            if (!found.empty()) return found;
        }
        throw std::runtime_error("Dataset shard not found locally or in cache: " + e.file +
                                 " (run `polybench fetch` or populate cache dir from " + e.url + ")");
    }

    std::string cache_dir_;
    std::vector<ManifestDataset> entries_;
};

} // namespace polybench
