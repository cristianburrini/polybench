#pragma once
// SPDX-License-Identifier: MIT
// polybench: Binary interchange format v1, numeric types, CRC-32, FNV-1a coeff_hash,
// and zero-dependency arbitrary-precision string <-> DD106 conversion helpers.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace polybench {

static constexpr char PBENCH_MAGIC[8] = {'P', 'B', 'E', 'N', 'C', 'H', '0', '1'};
static constexpr std::uint32_t PBENCH_FORMAT_VERSION = 1;
static constexpr std::size_t PBENCH_HEADER_BYTES = 128;
static constexpr std::size_t PBENCH_SECTION_ENTRY_BYTES = 24;
static constexpr std::size_t PBENCH_POLY_RECORD_BYTES = 40;

enum class DatasetKind : std::uint8_t {
    INDEPENDENT = 0,
    SEQUENCE = 1
};

enum class NumericType : std::uint8_t {
    FP32 = 0,
    FP64 = 1,
    DD106 = 2,
    QD212 = 3,
    MP_DYADIC = 4,
    MP_RATIONAL = 5,
    FP80 = 6,
    FP128 = 7
};

inline const char* numeric_type_name(NumericType t) {
    switch (t) {
        case NumericType::FP32: return "FP32";
        case NumericType::FP64: return "FP64";
        case NumericType::DD106: return "DD106";
        case NumericType::QD212: return "QD212";
        case NumericType::MP_DYADIC: return "MP_DYADIC";
        case NumericType::MP_RATIONAL: return "MP_RATIONAL";
        case NumericType::FP80: return "FP80";
        case NumericType::FP128: return "FP128";
    }
    return "UNKNOWN";
}

inline NumericType parse_numeric_type(const std::string& s) {
    if (s == "FP32") return NumericType::FP32;
    if (s == "FP64") return NumericType::FP64;
    if (s == "DD106") return NumericType::DD106;
    if (s == "QD212") return NumericType::QD212;
    if (s == "MP_DYADIC") return NumericType::MP_DYADIC;
    if (s == "MP_RATIONAL") return NumericType::MP_RATIONAL;
    if (s == "FP80") return NumericType::FP80;
    if (s == "FP128") return NumericType::FP128;
    throw std::invalid_argument("Unknown NumericType: " + s);
}

enum HeaderFlags : std::uint32_t {
    FLAG_NONE             = 0u,
    FLAG_UNIFORM_STEPS    = 1u << 0,
    FLAG_HAS_CASE_NAMES   = 1u << 1,
    FLAG_HAS_ORACLE_RADII = 1u << 2,
    FLAG_HAS_CLUSTERS     = 1u << 3,
    FLAG_HAS_KAPPA        = 1u << 4,
    FLAG_HAS_EXACT_NREAL  = 1u << 5,
    FLAG_HAS_STEP_DELTAS  = 1u << 6,
    FLAG_HAS_PLANTED      = 1u << 7
};

enum SectionId : std::uint32_t {
    SEC_METADATA_JSON   = 1,
    SEC_POLY_INDEX      = 2,
    SEC_STRING_TABLE    = 3,
    SEC_LANE_OFFSETS    = 4,
    SEC_STEP_DELTAS     = 5,
    SEC_COEFFS          = 6,
    SEC_ROOTS           = 7,
    SEC_ORACLE_RADII    = 8,
    SEC_ORACLE_CLUSTERS = 9,
    SEC_ORACLE_KAPPA    = 10,
    SEC_PLANTED_ROOTS   = 11
};

using CapabilityMask = std::uint32_t;
enum CapabilityBits : CapabilityMask {
    CAP_NONE           = 0u,
    CAP_COMPLEX_COEFFS = 1u << 0,
    CAP_REAL_ONLY      = 1u << 1,
    CAP_WARM_STATE     = 1u << 2,
    CAP_CERTIFIED      = 1u << 3,
    CAP_DIAGNOSED      = 1u << 4,
    CAP_INTERVAL       = 1u << 5,
    CAP_FIRST_ROOT     = 1u << 6
};

enum class EvalMode : std::uint8_t {
    STANDARD      = 0,
    REAL_ONLY     = 1,
    CERTIFIED     = 2,
    DIAGNOSED     = 3,
    REAL_INTERVAL = 4,
    FIRST_ROOT    = 5
};

enum class LayoutPreference : std::uint8_t {
    SoA_Ascending  = 0,
    SoA_Descending = 1,
    AoS_Ascending  = 2,
    AoS_Descending = 3
};

enum class SolveStatus : std::uint8_t {
    OK = 0,
    UNSUPPORTED = 1,
    ERROR = 2
};

enum class RootStatus : std::uint8_t {
    UNCERTIFIED = 0,
    ISOLATED    = 1,
    CLUSTER     = 2
};

struct DDReal {
    double hi = 0.0;
    double lo = 0.0;
    double to_double() const { return hi + lo; }
};

struct DDComplex {
    double re_hi = 0.0;
    double re_lo = 0.0;
    double im_hi = 0.0;
    double im_lo = 0.0;
    std::complex<double> to_complex() const { return {re_hi + re_lo, im_hi + im_lo}; }
    double re() const { return re_hi + re_lo; }
    double im() const { return im_hi + im_lo; }
};

struct QDComplex {
    double re[4] = {0.0, 0.0, 0.0, 0.0};
    double im[4] = {0.0, 0.0, 0.0, 0.0};
    DDComplex to_dd() const { return {re[0], re[1], im[0], im[1]}; }
    std::complex<double> to_complex() const { return {re[0] + re[1], im[0] + im[1]}; }
};

// Error-free two-sum and dd subtraction for accurate high-precision forward error
inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    double v = s - a;
    e = (a - (s - v)) + (b - v);
}

inline double dd_dist(const DDComplex& a, const std::complex<double>& b) {
    // Compute |a - b| preserving precision when a.hi == b.real()/imag()
    double dr_s, dr_e;
    two_sum(a.re_hi, -b.real(), dr_s, dr_e);
    double dr = dr_s + (dr_e + a.re_lo);
    double di_s, di_e;
    two_sum(a.im_hi, -b.imag(), di_s, di_e);
    double di = di_s + (di_e + a.im_lo);
    return std::hypot(dr, di);
}

inline double dd_abs(const DDComplex& a) {
    return std::hypot(a.re_hi + a.re_lo, a.im_hi + a.im_lo);
}

// IEEE 802.3 CRC-32 (polynomial 0xEDB88320, 256-entry lookup table for fast large-shard verification)
inline std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t len) {
    static const std::array<std::uint32_t, 256> table = []() {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ static_cast<std::uint32_t>(data[i])) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

// Canonical 64-bit FNV-1a hash
inline std::uint64_t fnv1a_64_init() { return 14695981039346656037ULL; }
inline std::uint64_t fnv1a_64_update(std::uint64_t h, const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::uint64_t compute_coeff_hash(std::uint32_t degree,
                                        bool is_complex,
                                        NumericType encoding,
                                        const std::uint8_t* raw_bytes,
                                        std::size_t raw_len) {
    std::uint8_t prefix[6];
    prefix[0] = static_cast<std::uint8_t>(degree & 0xFFu);
    prefix[1] = static_cast<std::uint8_t>((degree >> 8) & 0xFFu);
    prefix[2] = static_cast<std::uint8_t>((degree >> 16) & 0xFFu);
    prefix[3] = static_cast<std::uint8_t>((degree >> 24) & 0xFFu);
    prefix[4] = is_complex ? 1u : 0u;
    prefix[5] = static_cast<std::uint8_t>(encoding);
    std::uint64_t h = fnv1a_64_init();
    h = fnv1a_64_update(h, prefix, sizeof(prefix));
    h = fnv1a_64_update(h, raw_bytes, raw_len);
    return h;
}

inline std::string format_hex64(std::uint64_t v) {
    static const char* hex = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 15; i >= 0; --i) {
        out[static_cast<std::size_t>(i)] = hex[v & 0xFu];
        v >>= 4;
    }
    return out;
}

// Little-endian serialization primitives
inline void put_u16_le(std::uint8_t* dst, std::uint16_t v) {
    dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
    dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}
inline void put_u32_le(std::uint8_t* dst, std::uint32_t v) {
    dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
    dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}
inline void put_i32_le(std::uint8_t* dst, std::int32_t v) {
    put_u32_le(dst, static_cast<std::uint32_t>(v));
}
inline void put_u64_le(std::uint8_t* dst, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
}
inline void put_f32_le(std::uint8_t* dst, float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32_le(dst, u);
}
inline void put_f64_le(std::uint8_t* dst, double v) {
    std::uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    put_u64_le(dst, u);
}

inline std::uint16_t get_u16_le(const std::uint8_t* src) {
    return static_cast<std::uint16_t>(src[0]) |
           (static_cast<std::uint16_t>(src[1]) << 8);
}
inline std::uint32_t get_u32_le(const std::uint8_t* src) {
    return static_cast<std::uint32_t>(src[0]) |
           (static_cast<std::uint32_t>(src[1]) << 8) |
           (static_cast<std::uint32_t>(src[2]) << 16) |
           (static_cast<std::uint32_t>(src[3]) << 24);
}
inline std::int32_t get_i32_le(const std::uint8_t* src) {
    return static_cast<std::int32_t>(get_u32_le(src));
}
inline std::uint64_t get_u64_le(const std::uint8_t* src) {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (static_cast<std::uint64_t>(src[i]) << (8 * i));
    return v;
}
inline float get_f32_le(const std::uint8_t* src) {
    std::uint32_t u = get_u32_le(src);
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}
inline double get_f64_le(const std::uint8_t* src) {
    std::uint64_t u = get_u64_le(src);
    double v = 0.0;
    std::memcpy(&v, &u, 8);
    return v;
}

// Parse C99 hex-float (e.g., "-0x1.921fb54442d18469898cc51701b8p+1") into DDReal
inline DDReal parse_hexfloat_to_dd(const std::string& s) {
    std::size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
        neg = (s[i] == '-');
        ++i;
    }
    if (i + 1 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
        i += 2;
    } else {
        // Fallback: decimal or rational p/q
        auto slash = s.find('/', i);
        if (slash != std::string::npos) {
            double num = std::strtod(s.substr(0, slash).c_str(), nullptr);
            double den = std::strtod(s.substr(slash + 1).c_str(), nullptr);
            return {den != 0.0 ? num / den : 0.0, 0.0};
        }
        return {std::strtod(s.c_str(), nullptr), 0.0};
    }

    // Collect hex digits before 'p'/'P'
    std::vector<int> nibbles;
    int int_nibbles = 0;
    bool seen_dot = false;
    while (i < s.size() && s[i] != 'p' && s[i] != 'P') {
        char c = s[i++];
        if (c == '.') {
            seen_dot = true;
            continue;
        }
        int d = -1;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
        else break;
        nibbles.push_back(d);
        if (!seen_dot) ++int_nibbles;
    }
    int exp2 = 0;
    if (i < s.size() && (s[i] == 'p' || s[i] == 'P')) {
        exp2 = std::atoi(s.c_str() + i + 1);
    }

    // Accumulate up to 32 hex nibbles (128 bits) cleanly into hi + lo
    // First strip leading zero nibbles
    std::size_t first_nz = 0;
    while (first_nz < nibbles.size() && nibbles[first_nz] == 0) ++first_nz;
    if (first_nz == nibbles.size()) return {0.0, 0.0};

    // Value = sum_{k >= first_nz} nibbles[k] * 2^(exp2 + 4 * (int_nibbles - 1 - k))
    double hi = 0.0, lo = 0.0;
    std::size_t limit = std::min(nibbles.size(), first_nz + 30);
    for (std::size_t k = first_nz; k < limit; ++k) {
        if (nibbles[k] == 0) continue;
        int bit_exp = exp2 + 4 * (int_nibbles - 1 - static_cast<int>(k));
        double term = std::ldexp(static_cast<double>(nibbles[k]), bit_exp);
        double s1, e1;
        two_sum(hi, term, s1, e1);
        hi = s1;
        lo += e1;
    }
    // Renormalize (hi, lo)
    double s_final, e_final;
    two_sum(hi, lo, s_final, e_final);
    if (neg) {
        s_final = -s_final;
        e_final = -e_final;
    }
    return {s_final, e_final};
}

inline DDComplex parse_mp_complex_to_dd(const std::string& s) {
    auto comma = s.find(',');
    if (comma == std::string::npos) {
        DDReal r = parse_hexfloat_to_dd(s);
        return {r.hi, r.lo, 0.0, 0.0};
    }
    DDReal r = parse_hexfloat_to_dd(s.substr(0, comma));
    DDReal im = parse_hexfloat_to_dd(s.substr(comma + 1));
    return {r.hi, r.lo, im.hi, im.lo};
}

struct PbenchHeader {
    std::uint32_t format_version = PBENCH_FORMAT_VERSION;
    DatasetKind dataset_kind = DatasetKind::INDEPENDENT;
    NumericType coeff_encoding = NumericType::FP64;
    NumericType root_encoding = NumericType::DD106;
    bool is_complex_coeffs = false;
    std::uint16_t coeff_exact_bits = 53;
    std::uint16_t oracle_bits = 256;
    std::uint32_t flags = FLAG_UNIFORM_STEPS;
    std::uint32_t num_polys = 0;
    std::uint32_t num_lanes = 0;
    std::uint32_t uniform_steps = 1;
    std::uint32_t degree_min = 0;
    std::uint32_t degree_max = 0;
    std::uint32_t num_sections = 0;
    std::uint64_t total_coeffs = 0;
    std::uint64_t total_roots = 0;
    std::uint64_t section_table_offset = PBENCH_HEADER_BYTES;
    std::uint32_t header_crc32 = 0;

    std::array<std::uint8_t, PBENCH_HEADER_BYTES> serialize() const {
        std::array<std::uint8_t, PBENCH_HEADER_BYTES> buf{};
        std::memcpy(buf.data(), PBENCH_MAGIC, 8);
        put_u32_le(buf.data() + 8, format_version);
        buf[12] = static_cast<std::uint8_t>(dataset_kind);
        buf[13] = static_cast<std::uint8_t>(coeff_encoding);
        buf[14] = static_cast<std::uint8_t>(root_encoding);
        buf[15] = is_complex_coeffs ? 1u : 0u;
        put_u16_le(buf.data() + 16, coeff_exact_bits);
        put_u16_le(buf.data() + 18, oracle_bits);
        put_u32_le(buf.data() + 20, flags);
        put_u32_le(buf.data() + 24, num_polys);
        put_u32_le(buf.data() + 28, num_lanes);
        put_u32_le(buf.data() + 32, uniform_steps);
        put_u32_le(buf.data() + 36, degree_min);
        put_u32_le(buf.data() + 40, degree_max);
        put_u32_le(buf.data() + 44, num_sections);
        put_u64_le(buf.data() + 48, total_coeffs);
        put_u64_le(buf.data() + 56, total_roots);
        put_u64_le(buf.data() + 64, section_table_offset);
        std::uint32_t crc = crc32_ieee(buf.data(), 124);
        put_u32_le(buf.data() + 124, crc);
        return buf;
    }

    static PbenchHeader deserialize(const std::uint8_t* buf, std::size_t len) {
        if (len < PBENCH_HEADER_BYTES) {
            throw std::runtime_error("Truncated .pbench header");
        }
        if (std::memcmp(buf, PBENCH_MAGIC, 8) != 0) {
            throw std::runtime_error("Invalid .pbench magic");
        }
        std::uint32_t expected_crc = get_u32_le(buf + 124);
        std::uint32_t actual_crc = crc32_ieee(buf, 124);
        if (expected_crc != actual_crc) {
            throw std::runtime_error("Corrupted .pbench header (CRC-32 mismatch)");
        }
        PbenchHeader h;
        h.format_version = get_u32_le(buf + 8);
        if (h.format_version != PBENCH_FORMAT_VERSION) {
            throw std::runtime_error("Unsupported .pbench format_version");
        }
        h.dataset_kind = static_cast<DatasetKind>(buf[12]);
        h.coeff_encoding = static_cast<NumericType>(buf[13]);
        h.root_encoding = static_cast<NumericType>(buf[14]);
        h.is_complex_coeffs = (buf[15] != 0);
        h.coeff_exact_bits = get_u16_le(buf + 16);
        h.oracle_bits = get_u16_le(buf + 18);
        h.flags = get_u32_le(buf + 20);
        h.num_polys = get_u32_le(buf + 24);
        h.num_lanes = get_u32_le(buf + 28);
        h.uniform_steps = get_u32_le(buf + 32);
        h.degree_min = get_u32_le(buf + 36);
        h.degree_max = get_u32_le(buf + 40);
        h.num_sections = get_u32_le(buf + 44);
        h.total_coeffs = get_u64_le(buf + 48);
        h.total_roots = get_u64_le(buf + 56);
        h.section_table_offset = get_u64_le(buf + 64);
        h.header_crc32 = expected_crc;
        return h;
    }
};

struct PolyRecord {
    std::uint32_t degree = 0;
    std::int32_t exact_nreal = -1;
    std::uint64_t coeff_byte_offset = 0;
    std::uint64_t root_byte_offset = 0;
    std::uint64_t coeff_hash = 0;
    std::uint32_t case_name_offset = 0;
    std::uint32_t case_name_len = 0;
};

} // namespace polybench
