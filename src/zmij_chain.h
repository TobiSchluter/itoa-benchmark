// Integer formatting by scalar multiply chains, extracted from zmij's integer
// formatter: https://github.com/vitaut/zmij/
//
// Copyright (c) 2025 - present, Victor Zverovich, Tobias Schlüter
// Distributed under the MIT license (see LICENSE) or alternatively
// the Boost Software License, Version 1.0.
//
// Self-contained: no SIMD and no other file of the library. This is
// zmij-int.cc as built with ZMIJ_U32_JEAIII=1 and ZMIJ_U64_CHAIN=4 (the
// benchmark's zmij_chain866x3), with every other kernel removed.
//
// Both bodies are jeaiii fraction chains (https://github.com/jeaiii/itoa) run
// on a left-aligned value: one multiply puts the leading digits above a fixed
// binary point with the rest as a fraction below it, and each further
// multiply by 100 or 1000 lifts the next two or three digits, which go from a
// table straight to memory. See itoa_u32_chain and itoa_u64_blocks3.
//
// Needs gcc or clang on a little-endian 64-bit target. The functions write no
// terminator and return one past the last digit.

#ifndef ZMIJ_CHAIN_H_
#define ZMIJ_CHAIN_H_

#include <stddef.h>  // size_t
#include <stdint.h>  // uint64_t

#if !defined(__GNUC__) || !defined(__SIZEOF_INT128__)
#  error "zmij_chain.h needs gcc or clang on a 64-bit target"
#endif
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#  error "zmij_chain.h needs a little-endian target"
#endif

// Store the 64-bit low block's last triple as 4 bytes instead of 2 + 1. The
// fourth byte lands on out[len], so the 64-bit buffers grow by one.
#ifndef ZMIJ_CHAIN_TAIL4
#  define ZMIJ_CHAIN_TAIL4 0
#endif

#ifdef __has_builtin
#  define ZMIJ_CHAIN_HAS_BUILTIN(x) __has_builtin(x)
#else
#  define ZMIJ_CHAIN_HAS_BUILTIN(x) 0
#endif

#define ZMIJ_CHAIN_INLINE __attribute__((always_inline)) inline

// count_digits tables are indexed by the RAW output of the leading-zero
// instruction (see count_digits_tables).
#if defined(__LZCNT__) || !defined(__x86_64__)
#  define ZMIJ_CHAIN_BSR 0  // hardware returns the leading-zero count as-is
#else
#  define ZMIJ_CHAIN_BSR 1  // clz evaluated via bsr ^ 63
#endif

namespace zmij_chain {

// Minimum buffer sizes. The kernels write up to these bounds regardless of
// the digit count.
enum {
  uint32_buffer_size = 12,
  int32_buffer_size = 13,
  uint64_buffer_size = 20 + ZMIJ_CHAIN_TAIL4,
  int64_buffer_size = 21 + ZMIJ_CHAIN_TAIL4,
};

namespace {

__extension__ using uint128_t = unsigned __int128;

constexpr auto umul128(uint64_t x, uint64_t y) noexcept -> uint128_t {
  return uint128_t(x) * y;
}

// Traps unless `out` has room for `need` bytes. Skipped when the size isn't
// known, exactly as _FORTIFY_SOURCE does.
ZMIJ_CHAIN_INLINE void check_room(void* out, size_t need) noexcept {
#if ZMIJ_CHAIN_HAS_BUILTIN(__builtin_dynamic_object_size)
  size_t room = __builtin_dynamic_object_size(out, 0);
  if (room != size_t(-1) && room < need) __builtin_trap();
#else
  (void)out, (void)need;
#endif
}

// Copy for destinations already covered by a check_room call. Bypasses the
// fortified memcpy, whose per-copy check is a runtime computation whenever
// the destination offset isn't constant -- as in the 64-bit body, where the
// digit count decides where the last digits land, costing a call plus clamp
// branches on every conversion.
ZMIJ_CHAIN_INLINE void copy_bytes(void* dst, const void* src,
                                  size_t n) noexcept {
  __builtin_memcpy(dst, src, n);
}

// count_digits tables. The index is the RAW output of the leading-zero
// instruction so no fixup is ever emitted: with LZCNT (or ARM's clz) that is
// clz(n | 1) itself, while on x64 without it clz lowers to bsr ^ 63, so
// indexing by clz(n | 1) ^ 63 cancels back into the plain bsr result. The
// entries are computed rather than spelled out: for MSB position b the estimate
// is the digit count of 2^(b+1) - 1 and the correction threshold is
// 10^(estimate-1) (0 for the one-digit rows, so the correction never fires).
struct count_digits_tables {
  // Fused form valid only for n < 1e16 (< 2^54): each entry is
  // (estimate << 54) - threshold, so a single 64-bit add + `>> 54` yields the
  // digit count, the power-of-10 compare folded into the add's carry.
  uint64_t inc_lt1e16[65] = {};
  // Digit-count estimate of a 64-bit value by MSB position, plus the
  // power-of-ten threshold deciding the -1 correction, both indexed by the
  // leading-zero index. Row 64 serves n == 0 on the defined-at-zero clz form
  // (never indexed by the bsr form).
  uint8_t estimate[65] = {};
  uint64_t threshold[65] = {};

private:
  // Table index of an entry by MSB position.
  static constexpr auto index64(int msb) noexcept -> int {
    return ZMIJ_CHAIN_BSR ? msb : 63 - msb;
  }

public:
  // Table index for a value.
  static auto index_of(uint64_t n) noexcept -> uint64_t {
#if ZMIJ_CHAIN_BSR
    // bsr is undefined at zero; the | 1 makes it legal and ^ 63 cancels the
    // clz lowering back into the plain bsr result.
    return uint64_t(__builtin_clzll(n | 1) ^ 63);
#elif ZMIJ_CHAIN_HAS_BUILTIN(__builtin_clzg)
    // The hardware count is defined at zero (lzcnt / ARM clz return 64) and
    // row 64 covers it, so no | 1 is needed.
    return unsigned(__builtin_clzg(n, 64));
#else
    return uint64_t(__builtin_clzll(n | 1));
#endif
  }

  constexpr count_digits_tables() {
    uint64_t p10[20] = {1};  // 10^i, i in [0, 19]
    for (int i = 1; i < 20; ++i) p10[i] = p10[i - 1] * 10;
    for (int b = 0; b < 64; ++b) {
      uint64_t max_val = (uint64_t(2) << b) - 1;  // b == 63 wraps to ~0
      int t = 1;  // digit count of max_val
      while (t < 20 && max_val >= p10[t]) ++t;
      estimate[index64(b)] = uint8_t(t);
      if (b < 54)  // n < 1e16 => MSB <= 53
        inc_lt1e16[index64(b)] = (uint64_t(t) << 54) - (t > 1 ? p10[t - 1] : 0);
      threshold[index64(b)] = t > 1 ? p10[t - 1] : 0;
    }
    // Row 64: n == 0 under the defined-at-zero clz form. One digit, no
    // correction (threshold[64] stays 0 from the initializer).
    estimate[64] = 1;
    inc_lt1e16[64] = uint64_t(1) << 54;
  }
};

// Per-length multipliers for the 32-bit chain: entry len is
// ceil(2^57 * 10^(2 - len)), which both left-aligns a len-digit value to the
// ten-digit field and divides by 1e8 to lift its leading pair above bit 57.
//
// At that fixed point the multiplier fits in 64 bits for every length, and
// so does the product: it is under 100 * 2^57 by construction, because the
// aligned field's leading pair is at most 99. Precision holds only because a
// uint32 stops at 4.29e9 rather than 1e10 -- the multiplier's rounding slip
// is under 1 ulp, so the error reaching the last digit is
// value * slip / 2^57, which at ten digits is 4.29e9 * 0.2414 / 2^57, just
// inside the 1e-8 it has to stay under. Verified exhaustively over the whole
// 32-bit range.
struct u32_align_muls {
  uint64_t entries[11] = {};
  constexpr u32_align_muls() {
    for (int len = 1; len <= 10; ++len) {
      uint64_t pow = 1;
      for (int k = 0; k < (len > 2 ? len - 2 : 2 - len); ++k) pow *= 10;
      entries[len] = len <= 2 ? (uint64_t(1) << 57) * pow
                              : ((uint64_t(1) << 57) + pow - 1) / pow;
    }
  }
};
// The widest fraction a x100 step can carry without overflowing 64 bits
// (57 + log2(100) = 63.6).
constexpr uint64_t u32_chain_mask = (uint64_t(1) << 57) - 1;

// Digit pairs. They move four bytes at a time -- the pair plus the two
// characters after it, which the next store overwrites -- which keeps the
// table reads clear of zero extension. Two entries of padding so a four-byte
// read of the last pair stays inside the table.
struct u32_pair_table {
  uint16_t entries[102] = {};
  constexpr u32_pair_table() {
    for (int i = 0; i < 100; ++i) {
      entries[i] = uint16_t(('0' + i / 10) | ('0' + i % 10) << 8);
    }
  }
};

// Constants for the 64-bit chain (see itoa_u64_blocks3).
struct u64_chain_muls {
  // The aligned chain's multiplier per length, at a 54-bit fixed point so
  // the steps can be x1000 (1000 * 2^54 < 2^64): 10^(6 - digits) for a lower
  // block's fraction, which arrives already multiplied by 1000 (the fixed
  // fields' first step), and for the top block -- an integer of len - 12
  // digits -- ceil(2^54 * 10^(3 - digits)), which puts its leading TRIPLE
  // above bit 54.
  uint64_t blk3_align[21] = {};
  // ceil(2^83 / 1e6), whose 128-bit product with a value of up to 20 digits
  // has the exact quotient by 1e6 above bit 83 and the remainder as a
  // fraction below (slip 0.35, allowed 0.52).
  uint64_t blk_m6 = 9671406556917033398ull;
  // ceil(2^103 / 1e12): v / 1e12 exact above bit 103 (slip 0.026, allowed
  // 0.55) and the twelve low digits as the fraction below; the middle
  // block's triples read off that fraction, the low block's digits beneath
  // them are real digits, so no boundary is closer than 1e-12.
  uint64_t blk_m12 = 10141204801825835212ull;
  constexpr u64_chain_muls() {
    uint64_t pow10[20] = {1};
    for (int i = 1; i < 20; ++i) pow10[i] = pow10[i - 1] * 10;
    for (int len = 1; len <= 20; ++len) {
      if (len <= 6) {
        blk3_align[len] = pow10[6 - len];
      } else if (len <= 12) {
        blk3_align[len] = pow10[12 - len];
      } else {
        int j = len - 12;
        blk3_align[len] = j <= 3 ? (uint64_t(1) << 54) * pow10[3 - j]
                                 : ((uint64_t(1) << 54) + pow10[j - 3] - 1) /
                                       pow10[j - 3];
      }
    }
  }
};

// Digit triples for the x1000 chain: three characters and a pad byte per
// entry, so a triple moves as one 4-byte store whose pad the next store
// overwrites. 4 KB. One entry of padding for the last over-read.
struct u64_triple_table {
  uint32_t entries[1001] = {};
  constexpr u64_triple_table() {
    for (int i = 0; i < 1000; ++i) {
      entries[i] = uint32_t('0' + i / 100) | uint32_t('0' + i / 10 % 10) << 8 |
                   uint32_t('0' + i % 10) << 16;
    }
  }
};
constexpr uint64_t u64_chain3_mask = (uint64_t(1) << 54) - 1;

// Every table in one object, so that all of them load off the same pinned
// base pointer (see the barrier in the entry points) rather than each needing
// an address of its own.
struct data {
  count_digits_tables cd_tables;
  u32_align_muls u32_align;
  u32_pair_table u32_pairs;
  u64_chain_muls u64_chain;
  u64_triple_table u64_triples;
};
alignas(64) constexpr data static_data;

// Number of decimal digits in n (1 for n == 0). Branchless: the MSB position
// gives a log10 estimate via a small table, corrected by a single power-of-10
// compare (the Kendall Willets technique, as used by fmt).
ZMIJ_CHAIN_INLINE auto count_digits(uint64_t n, const data& d) noexcept
    -> uint64_t {
  uint64_t z = count_digits_tables::index_of(n);
  return d.cd_tables.estimate[z] - (n < d.cd_tables.threshold[z]);
}

// Number of decimal digits in n, valid only for n < 1e16. Fused single-load
// form (see inc_lt1e16): one add + shift, no second dependent load or compare.
ZMIJ_CHAIN_INLINE auto count_digits_lt_1e16(uint64_t n, const data& d) noexcept
    -> uint64_t {
  uint64_t i = count_digits_tables::index_of(n);
  return (n + d.cd_tables.inc_lt1e16[i]) >> 54;
}

// Number of decimal digits in a 32-bit n (1 for n == 0). Every uint32_t is
// below 1e16, so the fused form covers it. Goes through the uint64_t
// parameter above rather than widening n here: gcc's code for the 32-bit
// entry point is two instructions longer otherwise.
ZMIJ_CHAIN_INLINE auto count_digits(uint32_t n, const data& d) noexcept
    -> uint64_t {
  return count_digits_lt_1e16(n, d);
}

// The 32-bit body as a scalar jeaiii chain.
//
// The value is first left-aligned to the ten-digit field, which turns its
// leading zeros into trailing ones -- and trailing zeros need no handling at
// all, since they land past the returned pointer where the buffer contract
// leaves the bytes unspecified. Every digit pair is then whole and all five
// stores sit at constant offsets: no shift, no clamp, no case where a pair
// straddles the first significant digit.
//
// The alignment is not a separate step. Scaling a len-digit value to the
// field and then dividing by 1e8 to expose the leading pair is one
// operation, a multiply by 10^(2 - len), so a single multiply does both and
// hands back the leading pair above bit 57 with the other eight digits as
// the fraction below it -- exactly where the x100 steps want them. Four x100
// steps then lift each remaining pair in turn, and each goes straight to
// memory.
//
// Every store moves four bytes rather than two. The two extra characters are
// the next table entry, and the following store covers them; the last
// store's are covered by the buffer contract, which leaves everything above
// the digit count unspecified. Writing stops at out + 12.
ZMIJ_CHAIN_INLINE char* itoa_u32_chain(char* out, uint32_t value, uint64_t len,
                                       const data& d) noexcept {
  // Indexed off `d` rather than through a local pointer to the table: the
  // table's offset then rides in the load's displacement, where a local
  // costs gcc an address of its own and two instructions.
  uint64_t p = uint64_t(value) * d.u32_align.entries[len];
  copy_bytes(out, &d.u32_pairs.entries[p >> 57], 4);         // D1 D2
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 2, &d.u32_pairs.entries[p >> 57], 4);     // D3 D4
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 4, &d.u32_pairs.entries[p >> 57], 4);     // D5 D6
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 6, &d.u32_pairs.entries[p >> 57], 4);     // D7 D8
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 8, &d.u32_pairs.entries[p >> 57], 4);     // D9 D10
  return out + len;
}

// The 64-bit body as three blocks of 8 + 6 + 6 digits, read three digits at
// a time. Two folded splits, both straight from v and no multiply-back:
// v * blk_m12 has v / 1e12 exact above bit 103 and the twelve low digits as
// the fraction below it, which the middle block reads its two triples from;
// v * blk_m6 has v % 1e6 as the fraction below bit 83 for the low block. The
// block holding the leading digit runs the aligned chain (3 + 3 + 2): the
// top block as an integer times its per-length multiplier, a lower block as
// its fraction times 10^(6 - digits). The other two are fixed 6-digit fields
// (3 + 3), stored after the aligned field over its trailing zeros; a fixed
// field whose digits are all in the aligned block goes to junk space past
// the digits. The +1 on each fraction covers the shift's truncation.
//
// 7 chain multiplies and 7 table reads and stores for twenty digits.
ZMIJ_CHAIN_INLINE char* itoa_u64_blocks3(char* out, uint64_t value,
                                         uint64_t len, const data& d) noexcept {
  uint128_t p1 = umul128(value, d.u64_chain.blk_m6);
  uint64_t fc = (uint64_t(p1 >> 29) + 1) & u64_chain3_mask;  // (v % 1e6) / 1e6
  uint128_t p2 = umul128(value, d.u64_chain.blk_m12);
  uint64_t top = uint64_t(p2 >> 103);  // v / 1e12, exact
  uint64_t fb = (uint64_t(p2 >> 49) + 1) & u64_chain3_mask;  // (v % 1e12) / 1e12
  // The fixed fields' first x1000 comes before the select, so the aligned
  // block reuses it and fb / fc die here.
  uint64_t pb = fb * 1000;
  uint64_t pc = fc * 1000;
  // Masks rather than ?: (gcc branches on those): both compilers lower these
  // to cmovs, and gcc then needs no materialized condition at all.
  uint64_t mid_mask = 0 - uint64_t(len > 6);
  uint64_t top_mask = 0 - uint64_t(len > 12);
  uint64_t hv = pc ^ ((pc ^ pb) & mid_mask);
  hv ^= (hv ^ top) & top_mask;
  uint64_t p = hv * d.u64_chain.blk3_align[len];
  // A fixed field whose digits are all in the aligned block is junk and goes
  // right after the digits, at out + len: it ends within out + len + 7,
  // which is inside the buffer exactly when the block is empty (len <= 12,
  // resp. <= 6), so it fits by construction and cannot touch a digit. The
  // sign mask subtracts the block offset only when the field is real.
  char* bo = out + len - (12 & uint64_t(int64_t(12 - len) >> 63));
  char* co = out + len - (6 & uint64_t(int64_t(6 - len) >> 63));
  copy_bytes(out, &d.u64_triples.entries[p >> 54], 4);
  p = (p & u64_chain3_mask) * 1000;
  copy_bytes(out + 3, &d.u64_triples.entries[p >> 54], 4);
  p = (p & u64_chain3_mask) * 100;
  copy_bytes(out + 6, &d.u32_pairs.entries[p >> 54], 4);
  copy_bytes(bo, &d.u64_triples.entries[pb >> 54], 4);
  pb = (pb & u64_chain3_mask) * 1000;
  copy_bytes(bo + 3, &d.u64_triples.entries[pb >> 54], 4);
  copy_bytes(co, &d.u64_triples.entries[pc >> 54], 4);
  pc = (pc & u64_chain3_mask) * 1000;
  if (ZMIJ_CHAIN_TAIL4) {
    copy_bytes(co + 3, &d.u64_triples.entries[pc >> 54], 4);  // to out + len + 1
  } else {
    // 3 bytes (a word and a byte store): 4 would reach out + 21 at len == 20.
    copy_bytes(co + 3, &d.u64_triples.entries[pc >> 54], 3);
  }
  return out + len;
}

// Writes the decimal representation of value to out, which must have room
// for uint32_buffer_size bytes. Returns one past the last digit.
ZMIJ_CHAIN_INLINE auto u32toa(char* out, uint32_t value) noexcept -> char* {
  // One check up front covers every copy below, which then need none of their
  // own: the kernels write within this bound regardless of the digit count.
  check_room(out, uint32_buffer_size);
  const auto* d = &static_data;
  asm("" : "+r"(d));  // Load constants from memory.
  return itoa_u32_chain(out, value, count_digits(value, *d), *d);
}

// As u32toa, with room for uint64_buffer_size bytes.
ZMIJ_CHAIN_INLINE auto u64toa(char* out, uint64_t value) noexcept -> char* {
  check_room(out, uint64_buffer_size);
  const auto* d = &static_data;
  asm("" : "+r"(d));  // Load constants from memory.
  return itoa_u64_blocks3(out, value, count_digits(value, *d), *d);
}

// As u32toa for a signed value, with room for int32_buffer_size bytes.
ZMIJ_CHAIN_INLINE auto i32toa(char* out, int32_t value) noexcept -> char* {
  check_room(out, int32_buffer_size);
  uint32_t mag = value >= 0 ? uint32_t(value) : -uint32_t(value);
  *out = '-';
  out += value < 0;
  return u32toa(out, mag);
}

// As u32toa for a signed value, with room for int64_buffer_size bytes.
ZMIJ_CHAIN_INLINE auto i64toa(char* out, int64_t value) noexcept -> char* {
  check_room(out, int64_buffer_size);
  uint64_t mag = value >= 0 ? uint64_t(value) : -uint64_t(value);
  *out = '-';
  out += value < 0;
  return u64toa(out, mag);
}

}  // namespace
}  // namespace zmij_chain

#endif  // ZMIJ_CHAIN_H_
