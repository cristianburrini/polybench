#pragma once
// SPDX-License-Identifier: MIT
// polybench: Zero-dependency header-only RFC 1951 (DEFLATE) / RFC 1952 (gzip)
// decompressor for transparent .pbench.gz loading in pure C++17.

#include "format.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace polybench {

inline bool is_gzip_bytes(const std::uint8_t* data, std::size_t len) noexcept {
    return data != nullptr && len >= 18 && data[0] == 0x1Fu && data[1] == 0x8Bu;
}

namespace detail {

class GzipBitReader {
public:
    GzipBitReader(const std::uint8_t* data, std::size_t len, std::size_t pos)
        : data_(data), len_(len), pos_(pos) {}

    void refill() {
        while (nbits_ <= 56 && pos_ < len_) {
            bitbuf_ |= static_cast<std::uint64_t>(data_[pos_++]) << nbits_;
            nbits_ += 8;
        }
    }

    std::uint32_t peek_bits(int n) {
        if (nbits_ < n) refill();
        if (nbits_ < n) throw std::runtime_error("gzip: unexpected end of deflate stream");
        return static_cast<std::uint32_t>(bitbuf_ & ((std::uint64_t{1} << n) - 1u));
    }

    void drop_bits(int n) {
        bitbuf_ >>= n;
        nbits_ -= n;
    }

    std::uint32_t read_bits(int n) {
        if (n == 0) return 0;
        std::uint32_t v = peek_bits(n);
        drop_bits(n);
        return v;
    }

    void align_to_byte() {
        int rem = nbits_ & 7;
        if (rem > 0) drop_bits(rem);
    }

    std::size_t byte_pos() const {
        return pos_ - static_cast<std::size_t>(nbits_ / 8);
    }

    std::uint8_t read_aligned_u8() {
        align_to_byte();
        return static_cast<std::uint8_t>(read_bits(8));
    }

    std::uint16_t read_aligned_u16() {
        std::uint16_t lo = read_aligned_u8();
        std::uint16_t hi = read_aligned_u8();
        return static_cast<std::uint16_t>(lo | (hi << 8));
    }

    void read_aligned_bytes(std::vector<std::uint8_t>& out, std::size_t count) {
        align_to_byte();
        std::size_t cur = byte_pos();
        if (cur + count > len_) throw std::runtime_error("gzip: truncated stored block");
        out.insert(out.end(), data_ + cur, data_ + cur + count);
        pos_ = cur + count;
        bitbuf_ = 0;
        nbits_ = 0;
    }

    int avail_bits() {
        if (nbits_ < 16) refill();
        return nbits_;
    }

    std::uint32_t peek_up_to(int n) {
        if (nbits_ < n) refill();
        return static_cast<std::uint32_t>(bitbuf_ & ((std::uint64_t{1} << n) - 1u));
    }

private:
    const std::uint8_t* data_;
    std::size_t len_;
    std::size_t pos_;
    std::uint64_t bitbuf_ = 0;
    int nbits_ = 0;
};

struct HuffmanTree {
    static constexpr int MAX_BITS = 15;
    static constexpr int FAST_BITS = 9;
    static constexpr int FAST_SIZE = 1 << FAST_BITS;

    // Fast lookup table: entry = (len << 12) | symbol; 0 means slow path or invalid
    std::array<std::uint16_t, FAST_SIZE> fast{};
    std::array<int, MAX_BITS + 1> count{};
    std::array<int, MAX_BITS + 1> first_code{};
    std::array<int, MAX_BITS + 1> first_sym{};
    std::vector<std::uint16_t> symbols;
    int max_len = 0;

    static std::uint32_t reverse_bits(std::uint32_t v, int bits) {
        std::uint32_t r = 0;
        for (int i = 0; i < bits; ++i) {
            r = (r << 1) | (v & 1u);
            v >>= 1;
        }
        return r;
    }

    void build(const std::uint8_t* lengths, std::size_t num_syms) {
        fast.fill(0);
        count.fill(0);
        first_code.fill(0);
        first_sym.fill(0);
        max_len = 0;

        for (std::size_t i = 0; i < num_syms; ++i) {
            if (lengths[i] > MAX_BITS) throw std::runtime_error("gzip: Huffman code length > 15");
            if (lengths[i] > 0) {
                count[lengths[i]]++;
                if (lengths[i] > max_len) max_len = lengths[i];
            }
        }
        if (max_len == 0) {
            symbols.clear();
            return;
        }

        // Verify tree is not over-subscribed
        int left = 1;
        for (int b = 1; b <= MAX_BITS; ++b) {
            left <<= 1;
            left -= count[b];
            if (left < 0) throw std::runtime_error("gzip: over-subscribed Huffman tree");
        }

        std::array<int, MAX_BITS + 1> next_offset{};
        int code = 0;
        int total = 0;
        for (int b = 1; b <= MAX_BITS; ++b) {
            code = (code + count[b - 1]) << 1;
            first_code[b] = code;
            first_sym[b] = total;
            next_offset[b] = total;
            total += count[b];
        }
        symbols.assign(static_cast<std::size_t>(total), 0);

        std::array<int, MAX_BITS + 1> cur_code = first_code;
        for (std::size_t sym = 0; sym < num_syms; ++sym) {
            int len = lengths[sym];
            if (len == 0) continue;
            int idx = next_offset[len]++;
            symbols[static_cast<std::size_t>(idx)] = static_cast<std::uint16_t>(sym);
            int c = cur_code[len]++;
            if (len <= FAST_BITS) {
                std::uint32_t rev = reverse_bits(static_cast<std::uint32_t>(c), len);
                std::uint16_t entry = static_cast<std::uint16_t>((len << 12) | (static_cast<int>(sym) & 0x0FFFu));
                std::uint32_t step = 1u << len;
                for (std::uint32_t slot = rev; slot < FAST_SIZE; slot += step) {
                    fast[slot] = entry;
                }
            }
        }
    }

    int decode(GzipBitReader& br) const {
        if (max_len == 0) throw std::runtime_error("gzip: empty Huffman tree");
        int avail = br.avail_bits();
        std::uint32_t peek = br.peek_up_to(FAST_BITS);
        std::uint16_t entry = fast[peek];
        if (entry != 0) {
            int len = entry >> 12;
            if (len <= avail) {
                br.drop_bits(len);
                return static_cast<int>(entry & 0x0FFFu);
            }
        }
        int code = 0;
        for (int len = 1; len <= max_len; ++len) {
            code = (code << 1) | static_cast<int>(br.read_bits(1));
            int c = count[len];
            if (c > 0 && code - first_code[len] < c) {
                return static_cast<int>(symbols[static_cast<std::size_t>(first_sym[len] + (code - first_code[len]))]);
            }
        }
        throw std::runtime_error("gzip: invalid Huffman code in deflate stream");
    }
};

inline void inflate_deflate_member(GzipBitReader& br, std::vector<std::uint8_t>& out, std::size_t member_start) {
    static constexpr std::uint16_t LEN_BASE[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr std::uint8_t LEN_EXTRA[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr std::uint16_t DIST_BASE[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static constexpr std::uint8_t DIST_EXTRA[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr std::uint8_t CL_ORDER[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    HuffmanTree lit_tree, dist_tree, cl_tree;
    bool bfinal = false;
    while (!bfinal) {
        bfinal = (br.read_bits(1) != 0);
        std::uint32_t btype = br.read_bits(2);
        if (btype == 0) {
            std::uint16_t len = br.read_aligned_u16();
            std::uint16_t nlen = br.read_aligned_u16();
            if (static_cast<std::uint16_t>(len ^ 0xFFFFu) != nlen) {
                throw std::runtime_error("gzip: stored block LEN/NLEN mismatch");
            }
            br.read_aligned_bytes(out, len);
            continue;
        }
        if (btype == 3) {
            throw std::runtime_error("gzip: reserved deflate block type 3");
        }

        if (btype == 1) {
            std::array<std::uint8_t, 288> lit_lens{};
            for (std::size_t i = 0; i <= 143; ++i) lit_lens[i] = 8;
            for (std::size_t i = 144; i <= 255; ++i) lit_lens[i] = 9;
            for (std::size_t i = 256; i <= 279; ++i) lit_lens[i] = 7;
            for (std::size_t i = 280; i <= 287; ++i) lit_lens[i] = 8;
            std::array<std::uint8_t, 32> dist_lens{};
            dist_lens.fill(5);
            lit_tree.build(lit_lens.data(), lit_lens.size());
            dist_tree.build(dist_lens.data(), dist_lens.size());
        } else {
            std::size_t hlit = static_cast<std::size_t>(br.read_bits(5)) + 257;
            std::size_t hdist = static_cast<std::size_t>(br.read_bits(5)) + 1;
            std::size_t hclen = static_cast<std::size_t>(br.read_bits(4)) + 4;
            if (hlit > 286 || hdist > 30) {
                throw std::runtime_error("gzip: invalid dynamic Huffman header counts");
            }
            std::array<std::uint8_t, 19> cl_lens{};
            for (std::size_t i = 0; i < hclen; ++i) {
                cl_lens[CL_ORDER[i]] = static_cast<std::uint8_t>(br.read_bits(3));
            }
            cl_tree.build(cl_lens.data(), cl_lens.size());

            std::vector<std::uint8_t> lengths(hlit + hdist, 0);
            std::size_t idx = 0;
            while (idx < lengths.size()) {
                int sym = cl_tree.decode(br);
                if (sym < 16) {
                    lengths[idx++] = static_cast<std::uint8_t>(sym);
                } else if (sym == 16) {
                    if (idx == 0) throw std::runtime_error("gzip: repeat-previous at index 0");
                    std::size_t rep = static_cast<std::size_t>(br.read_bits(2)) + 3;
                    std::uint8_t prev = lengths[idx - 1];
                    if (idx + rep > lengths.size()) throw std::runtime_error("gzip: code length overflow (16)");
                    for (std::size_t r = 0; r < rep; ++r) lengths[idx++] = prev;
                } else if (sym == 17) {
                    std::size_t rep = static_cast<std::size_t>(br.read_bits(3)) + 3;
                    if (idx + rep > lengths.size()) throw std::runtime_error("gzip: code length overflow (17)");
                    for (std::size_t r = 0; r < rep; ++r) lengths[idx++] = 0;
                } else if (sym == 18) {
                    std::size_t rep = static_cast<std::size_t>(br.read_bits(7)) + 11;
                    if (idx + rep > lengths.size()) throw std::runtime_error("gzip: code length overflow (18)");
                    for (std::size_t r = 0; r < rep; ++r) lengths[idx++] = 0;
                } else {
                    throw std::runtime_error("gzip: invalid code-length symbol");
                }
            }
            lit_tree.build(lengths.data(), hlit);
            dist_tree.build(lengths.data() + hlit, hdist);
        }

        // Decode literal / length-distance stream
        for (;;) {
            int sym = lit_tree.decode(br);
            if (sym < 256) {
                out.push_back(static_cast<std::uint8_t>(sym));
            } else if (sym == 256) {
                break;
            } else {
                int lidx = sym - 257;
                if (lidx < 0 || lidx >= 29) throw std::runtime_error("gzip: invalid length symbol");
                std::size_t length = static_cast<std::size_t>(LEN_BASE[lidx]) +
                                     static_cast<std::size_t>(br.read_bits(LEN_EXTRA[lidx]));
                int didx = dist_tree.decode(br);
                if (didx < 0 || didx >= 30) throw std::runtime_error("gzip: invalid distance symbol");
                std::size_t dist = static_cast<std::size_t>(DIST_BASE[didx]) +
                                   static_cast<std::size_t>(br.read_bits(DIST_EXTRA[didx]));
                std::size_t member_written = out.size() - member_start;
                if (dist == 0 || dist > member_written) {
                    throw std::runtime_error("gzip: LZ77 distance exceeds sliding window");
                }
                std::size_t src = out.size() - dist;
                std::size_t dst_start = out.size();
                out.resize(dst_start + length);
                for (std::size_t k = 0; k < length; ++k) {
                    out[dst_start + k] = out[src + k];
                }
            }
        }
    }
}

} // namespace detail

inline std::vector<std::uint8_t> gzip_decompress(const std::uint8_t* data, std::size_t len) {
    if (!is_gzip_bytes(data, len)) {
        throw std::runtime_error("gzip: invalid gzip magic or truncated stream");
    }

    // Use trailing ISIZE as a safe reserve hint to minimize reallocations on large shards
    std::uint32_t isize_hint = get_u32_le(data + len - 4);
    std::vector<std::uint8_t> out;
    if (isize_hint > 0 && isize_hint <= 512u * 1024u * 1024u) {
        out.reserve(static_cast<std::size_t>(isize_hint));
    }

    std::size_t pos = 0;
    while (pos < len) {
        if (pos + 18 > len || data[pos] != 0x1Fu || data[pos + 1] != 0x8Bu) {
            throw std::runtime_error("gzip: invalid member header");
        }
        if (data[pos + 2] != 8u) {
            throw std::runtime_error("gzip: unsupported compression method (expected DEFLATE=8)");
        }
        std::uint8_t flg = data[pos + 3];
        if ((flg & 0xE0u) != 0) {
            throw std::runtime_error("gzip: reserved header flags set");
        }
        pos += 10; // ID1, ID2, CM, FLG, MTIME(4), XFL, OS

        if (flg & 0x04u) { // FEXTRA
            if (pos + 2 > len) throw std::runtime_error("gzip: truncated FEXTRA length");
            std::uint16_t xlen = get_u16_le(data + pos);
            pos += 2;
            if (pos + xlen > len) throw std::runtime_error("gzip: truncated FEXTRA payload");
            pos += xlen;
        }
        if (flg & 0x08u) { // FNAME
            while (pos < len && data[pos] != 0) ++pos;
            if (pos >= len) throw std::runtime_error("gzip: unterminated FNAME");
            ++pos;
        }
        if (flg & 0x10u) { // FCOMMENT
            while (pos < len && data[pos] != 0) ++pos;
            if (pos >= len) throw std::runtime_error("gzip: unterminated FCOMMENT");
            ++pos;
        }
        if (flg & 0x02u) { // FHCRC
            if (pos + 2 > len) throw std::runtime_error("gzip: truncated FHCRC");
            pos += 2;
        }

        std::size_t member_start = out.size();
        detail::GzipBitReader br(data, len, pos);
        detail::inflate_deflate_member(br, out, member_start);
        br.align_to_byte();
        pos = br.byte_pos();
        if (pos + 8 > len) {
            throw std::runtime_error("gzip: truncated member trailer");
        }

        std::uint32_t expected_crc = get_u32_le(data + pos);
        std::uint32_t expected_isize = get_u32_le(data + pos + 4);
        pos += 8;

        std::size_t member_len = out.size() - member_start;
        std::uint32_t actual_crc = crc32_ieee(
            member_len > 0 ? (out.data() + member_start) : nullptr, member_len);
        if (actual_crc != expected_crc) {
            throw std::runtime_error("gzip: CRC-32 mismatch after decompression");
        }
        if ((static_cast<std::uint32_t>(member_len) & 0xFFFFFFFFu) != expected_isize) {
            throw std::runtime_error("gzip: ISIZE mismatch after decompression");
        }
    }
    return out;
}

} // namespace polybench
