# `.pbench` v1 Binary Interchange Format Specification

All multi-byte integers and IEEE-754 floating-point values are **little-endian**.

## 1. Fixed Header (128 bytes)

| Offset | Size | Type | Field | Description |
| ---: | ---: | :--- | :--- | :--- |
| `0` | `8` | `char[8]` | `magic` | ASCII `"PBENCH01"` |
| `8` | `4` | `uint32` | `format_version` | `1` |
| `12` | `1` | `uint8` | `dataset_kind` | `0 = INDEPENDENT`, `1 = SEQUENCE` |
| `13` | `1` | `uint8` | `coeff_encoding` | `0 = FP32`, `1 = FP64`, `2 = DD106`, `3 = QD212`, `4 = MP_DYADIC`, `5 = MP_RATIONAL` |
| `14` | `1` | `uint8` | `root_encoding` | `2 = DD106`, `3 = QD212`, `4 = MP_DYADIC` |
| `15` | `1` | `uint8` | `is_complex_coeffs` | `0 = real`, `1 = complex` |
| `16` | `2` | `uint16` | `coeff_exact_bits` | Minimum exact bit width of input coefficients (`24`, `53`, `106`, `212`, or `0 = exact rational/arbitrary`) |
| `18` | `2` | `uint16` | `oracle_bits` | Bit precision used by offline oracle (e.g., `256`, `512`, `1024`) |
| `20` | `4` | `uint32` | `flags` | Bitmask: `0x01 UNIFORM_STEPS`, `0x02 HAS_CASE_NAMES`, `0x04 HAS_ORACLE_RADII`, `0x08 HAS_CLUSTERS`, `0x10 HAS_KAPPA`, `0x20 HAS_EXACT_NREAL`, `0x40 HAS_STEP_DELTAS`, `0x80 HAS_PLANTED_ROOTS` |
| `24` | `4` | `uint32` | `num_polys` | Total polynomials $N$ |
| `28` | `4` | `uint32` | `num_lanes` | Independent lanes $L$ (`L = N` for `INDEPENDENT`) |
| `32` | `4` | `uint32` | `uniform_steps` | Constant step count $T \ge 1$ when `UNIFORM_STEPS` is set, else `0` |
| `36` | `4` | `uint32` | `degree_min` | Minimum polynomial degree |
| `40` | `4` | `uint32` | `degree_max` | Maximum polynomial degree |
| `44` | `4` | `uint32` | `num_sections` | Number of entries in the section directory |
| `48` | `8` | `uint64` | `total_coeffs` | $\sum_{i=0}^{N-1} (\text{deg}_i + 1)$ |
| `56` | `8` | `uint64` | `total_roots` | $\sum_{i=0}^{N-1} \text{deg}_i$ |
| `64` | `8` | `uint64` | `section_table_offset` | Byte offset to section directory (typically `128`) |
| `72` | `52` | `uint8[52]` | `reserved` | Zero-filled |
| `124` | `4` | `uint32` | `header_crc32` | IEEE 802.3 CRC-32 (`0xEDB88320`) over bytes `[0..124)` |

Python `struct` format: `"<8sIBBBBHHIIIIIIIQQQ52sI"` (`128` bytes).

## 2. Section Directory (`num_sections × 24 bytes`)

Each entry is `"<IIQQ"`: `(uint32 section_id, uint32 reserved, uint64 offset, uint64 size)`.

| Section ID | Name | Payload |
| ---: | :--- | :--- |
| `1` | `SEC_METADATA_JSON` | UTF-8 JSON object containing `dataset_id`, `summary`, `math_family`, `failure_modes_targeted`, `domain_tags`, `tags`, `producer`, `condition_number_summary`, `recommended_for`, `prng_seed`, `created_utc`, `license`, etc. |
| `2` | `SEC_POLY_INDEX` | $N$ records of 40 bytes (`"<IiQQQII"`): `(uint32 degree, int32 exact_nreal, uint64 coeff_byte_offset, uint64 root_byte_offset, uint64 coeff_hash, uint32 case_name_offset, uint32 case_name_len)`. |
| `3` | `SEC_STRING_TABLE` | Concatenated UTF-8 `local_id` bytes referenced by `(case_name_offset, case_name_len)`. |
| `4` | `SEC_LANE_OFFSETS` | `uint32[L + 1]` grouping consecutive indices into lane $m \in [0, L)$. |
| `5` | `SEC_STEP_DELTAS` | `double[N]` perturbation magnitude $\delta$ for each step (`0.0` at $t = 0$). |
| `6` | `SEC_COEFFS` | Exact ascending coefficients $c_0, c_1, \dots, c_D$: fixed-width binary (`FP32` 4B/8B, `FP64` 8B/16B, `DD106` 16B/32B, `QD212` 32B/64B), or variable-length `uint32 byte_len` + UTF-8 canonical string per coefficient (`MP_DYADIC`: C99 hex-float `"0x1.921fb54442d18p+1"`, complex `"<re>,<im>"`; `MP_RATIONAL`: `"p/q"`, complex `"<re>,<im>"`). |
| `7` | `SEC_ROOTS` | Ground-truth oracle roots: `DD106` (`double[4]`: `re_hi, re_lo, im_hi, im_lo`, 32 B/root), `QD212` (`double[8]`, 64 B/root), or `MP_DYADIC` (per-root `uint32 byte_len` + UTF-8 `"<re_hex>,<im_hex>"`). |
| `8` | `SEC_ORACLE_RADII` | `double[total_roots]` rigorous error radii from oracle. |
| `9` | `SEC_ORACLE_CLUSTERS` | `int32[total_roots]` oracle cluster IDs (`0..K-1`). |
| `10` | `SEC_ORACLE_KAPPA` | `double[total_roots]` Gautschi/Wilkinson root condition numbers $\kappa^*(z_i)$. |
| `11` | `SEC_PLANTED_ROOTS` | `DD106[total_roots]` (`double[4]` per root) pre-rounding synthetic roots for paper-protocol benchmarks. |

## 3. Canonical `case_id` & `coeff_hash`

- **Canonical `case_id`**: `<dataset_id>/<local_id>`. If `case_name_len > 0`, `local_id` is read from `SEC_STRING_TABLE`. Otherwise it is derived deterministically:
  - `INDEPENDENT`: zero-padded 6-digit index (`000000`, `000001`, …)
  - `SEQUENCE`: `seq<04d>_step<02d>` (e.g., `seq0142_step07`)
- **Canonical `coeff_hash`**: 64-bit FNV-1a (`offset=14695981039346656037`, `prime=1099511628211`) computed over:
  1. `uint32_le(degree)`
  2. `uint8(is_complex_coeffs)`
  3. `uint8(coeff_encoding)`
  4. Raw exact coefficient byte slice for that polynomial in `SEC_COEFFS`.
