// Integer formatting for zmij: https://github.com/vitaut/zmij/
//
// Copyright (c) 2025 - present, Victor Zverovich
// Distributed under the MIT license (see LICENSE) or alternatively
// the Boost Software License, Version 1.0.
//
// Self-contained: shares only zmij.h with the floating-point implementation.
// Kernels are selected by ISA: NEON, SSE4.1 (+ AVX2 wide paths and, on Zen 5,
// the float-reciprocal u64 split), plain SSE2, and a scalar SWAR fallback.

#include "zmij.h"

#include <assert.h>  // assert
#include <stddef.h>  // offsetof
#include <stdint.h>  // uint64_t
#include <string.h>  // memcpy

#include <type_traits>  // std::make_unsigned, std::conditional_t

// The configuration macros below mirror zmij.cc so that both files compile
// standalone with the same settings; identical redefinitions keep unity
// builds that include both files valid.

#ifndef ZMIJ_USE_SIMD
#  define ZMIJ_USE_SIMD 1
#endif

#ifdef ZMIJ_USE_NEON
// Use the provided definition.
#elif defined(__ARM_NEON) || defined(_M_ARM64)
#  define ZMIJ_USE_NEON ZMIJ_USE_SIMD
#else
#  define ZMIJ_USE_NEON 0
#endif
#if ZMIJ_USE_NEON
#  include <arm_neon.h>
#endif

#ifdef ZMIJ_USE_SSE
// Use the provided definition.
#elif defined(__SSE2__)
#  define ZMIJ_USE_SSE ZMIJ_USE_SIMD
#elif defined(_M_AMD64) || (defined(_M_IX86_FP) && _M_IX86_FP == 2)
#  define ZMIJ_USE_SSE ZMIJ_USE_SIMD
#else
#  define ZMIJ_USE_SSE 0
#endif
#if ZMIJ_USE_SSE
#  include <immintrin.h>
#endif

#ifdef ZMIJ_USE_SSE4_1
// Use the provided definition.
static_assert(!ZMIJ_USE_SSE4_1 || ZMIJ_USE_SSE);
#elif defined(__SSE4_1__) || defined(__AVX__)
// On MSVC there's no way to check for SSE4.1 specifically so check __AVX__.
#  define ZMIJ_USE_SSE4_1 ZMIJ_USE_SSE
#else
#  define ZMIJ_USE_SSE4_1 0
#endif

// 256-bit paths for the u128 body chunks.
#ifdef ZMIJ_USE_AVX2
// Use the provided definition.
static_assert(!ZMIJ_USE_AVX2 || ZMIJ_USE_SSE4_1);
#elif defined(__AVX2__)
#  define ZMIJ_USE_AVX2 ZMIJ_USE_SSE4_1
#else
#  define ZMIJ_USE_AVX2 0
#endif

// The float-reciprocal 4-digit peel for the u64 head. A win on Zen 5, where
// the FP digit kernel rides ports the integer chain leaves idle; a loss on
// the Intel cores measured, whose vector and scalar ports are shared.
#ifdef ZMIJ_USE_AVX2_U64_FP
// Use the provided definition.
static_assert(!ZMIJ_USE_AVX2_U64_FP || ZMIJ_USE_AVX2);
#elif ZMIJ_USE_AVX2 && (defined(__znver5__) || defined(__tune_znver5__))
#  define ZMIJ_USE_AVX2_U64_FP 1
#else
#  define ZMIJ_USE_AVX2_U64_FP 0
#endif

// The 12 + 8 u64 split, whose 8-digit tail rides to_ascii_4x4 in XMM. Like
// the FP peel this pays off where vector and scalar ports are split (Zen 5)
// and loses where they are shared: +22-31% on the u64 streams measured on
// Tiger Lake, so generic SSE4.1 keeps the 16 + 4 peel below. The fork uses
// it unconditionally on SSE4.1 (tuned on Zen 5).
#ifdef ZMIJ_USE_U64_SPLIT12
// Use the provided definition.
#elif ZMIJ_USE_SSE4_1 && (defined(__znver5__) || defined(__tune_znver5__))
#  define ZMIJ_USE_U64_SPLIT12 1
#else
#  define ZMIJ_USE_U64_SPLIT12 0
#endif

// Gates the AVX-512 (x86-64-v4: F/DQ/BW/VL) u64 kernels: each 8-digit group
// (< 1e8, exact in f64) is converted one digit per f64 lane in a ZMM
// register -- an embedded-round-down FMA floors n / 10^k straight into the
// 2^52 + '0' magic bias, valignq supplies the previous digit's quotient for
// the x10 step, and vpmovqb narrows the 8 lanes to bytes. No base-10000
// split, so the integer /1e4 multiply chain and the SSE 4x4 kernel go away.
// The u64 split is 4 + 8 + 8: the head runs the same kernel on q16.
#ifdef ZMIJ_USE_AVX512_BODY
// Use the provided definition.
static_assert(!ZMIJ_USE_AVX512_BODY || ZMIJ_USE_AVX2);
#elif ZMIJ_USE_AVX2 && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VL__)
#  define ZMIJ_USE_AVX512_BODY 1
#else
#  define ZMIJ_USE_AVX512_BODY 0
#endif

// With the AVX-512 kernels, split u64 as 12 + 8 instead of 4 + 8 + 8: the
// 12-digit head (v / 1e8) rides the integer 16-digit kernel and only the
// 8-digit tail goes through the f64 digit kernel. Two chains instead of
// three, at the price of keeping the /1e4 multiply chain for the head.
#ifndef ZMIJ_USE_AVX512_SPLIT12
#  define ZMIJ_USE_AVX512_SPLIT12 0
#endif

// Replaces the 32-bit body with a scalar jeaiii fraction chain.
//
// The value is first left-aligned to the ten-digit field, which turns its
// leading zeros into trailing ones -- and trailing zeros need no handling at
// all, since they land past the returned pointer where the buffer contract
// leaves the bytes unspecified. Every digit pair is then whole and all five
// two-byte stores sit at constant offsets: no shift, no clamp, no case where
// a pair straddles the first significant digit.
//
// The alignment is not a separate step. Scaling a len-digit value to the
// field and then dividing by 1e8 to expose the leading pair is one
// operation, a multiply by 10^(2 - len), so a single multiply does both and
// hands back the leading pair above bit 57 with the other eight digits as
// the fraction below it -- exactly where the x100 steps want them. The
// per-length multipliers live in static_data so they load off the same
// pinned base pointer as the digit-count table.
//
// No SIMD, so this is selectable at every ISA level. It measures faster than
// the SSE4.1 body it replaces on both compilers.
//
// The digit pairs come from a copy of digits2 inside static_data, so their
// reads share that pinned base pointer rather than needing an address of
// their own, and they move four bytes at a time -- the pair plus the two
// characters after it, which the next store overwrites. The table is padded
// so the last entry's over-read stays inside it.
#ifndef ZMIJ_U32_JEAIII
#  define ZMIJ_U32_JEAIII 0
#endif

// Extends the chain to the 64-bit body (see itoa_u64_chain): two ten-digit
// chains, each started by a two-limb multiply straight from the value.
#ifndef ZMIJ_U64_CHAIN
#  define ZMIJ_U64_CHAIN 0
#endif
// With ZMIJ_U64_CHAIN == 4, store the low block's last triple as 4 bytes
// (needs a 22-byte buffer) instead of 2 + 1 (stays within 20).
#ifndef ZMIJ_U64_CHAIN_TAIL4
#  define ZMIJ_U64_CHAIN_TAIL4 0
#endif
// With ZMIJ_U64_CHAIN == 4, step the chains by x125 (three leas, off port 1)
// with the fixed point sliding down 3 bits per step, instead of x1000 by imul
// (1); or only the aligned block's final pair step as x25, two leas (2).
#ifndef ZMIJ_U64_CHAIN_LEA
#  define ZMIJ_U64_CHAIN_LEA 0
#endif

#ifdef __x86_64__
#  define ZMIJ_X86_64 1
#else
#  define ZMIJ_X86_64 0
#endif

#ifdef __clang__
#  define ZMIJ_CLANG 1
#else
#  define ZMIJ_CLANG 0
#endif

#ifdef _MSC_VER
#  define ZMIJ_MSC_VER _MSC_VER
#else
#  define ZMIJ_MSC_VER 0
#endif

#if defined(__has_builtin) && !defined(ZMIJ_NO_BUILTINS)
#  define ZMIJ_HAS_BUILTIN(x) __has_builtin(x)
#else
#  define ZMIJ_HAS_BUILTIN(x) 0
#endif
#ifdef __has_attribute
#  define ZMIJ_HAS_ATTRIBUTE(x) __has_attribute(x)
#else
#  define ZMIJ_HAS_ATTRIBUTE(x) 0
#endif
#ifdef __has_cpp_attribute
#  define ZMIJ_HAS_CPP_ATTRIBUTE(x) __has_cpp_attribute(x)
#else
#  define ZMIJ_HAS_CPP_ATTRIBUTE(x) 0
#endif

#if ZMIJ_HAS_CPP_ATTRIBUTE(likely) && ZMIJ_HAS_CPP_ATTRIBUTE(unlikely)
#  define ZMIJ_LIKELY likely
#  define ZMIJ_UNLIKELY unlikely
#else
#  define ZMIJ_LIKELY
#  define ZMIJ_UNLIKELY
#endif

#if ZMIJ_HAS_CPP_ATTRIBUTE(maybe_unused)
#  define ZMIJ_MAYBE_UNUSED maybe_unused
#else
#  define ZMIJ_MAYBE_UNUSED
#endif

#ifdef ZMIJ_OPTIMIZE_SIZE
// Use the provided definition.
#elif defined(__OPTIMIZE_SIZE__)
#  define ZMIJ_OPTIMIZE_SIZE 1
#else
#  define ZMIJ_OPTIMIZE_SIZE 0
#endif

#if ZMIJ_HAS_ATTRIBUTE(always_inline) && !ZMIJ_OPTIMIZE_SIZE
#  define ZMIJ_INLINE __attribute__((always_inline)) inline
#elif ZMIJ_MSC_VER
#  define ZMIJ_INLINE __forceinline
#else
#  define ZMIJ_INLINE inline
#endif

#if ZMIJ_HAS_ATTRIBUTE(noinline)
#  define ZMIJ_NOINLINE __attribute__((noinline))
#elif ZMIJ_MSC_VER
#  define ZMIJ_NOINLINE __declspec(noinline)
#else
#  define ZMIJ_NOINLINE
#endif

#ifdef __GNUC__
#  define ZMIJ_ASM(x) asm x
#else
#  define ZMIJ_ASM(x)
#endif

// Whether check_room can see the destination's size (see itoa).
#if ZMIJ_HAS_BUILTIN(__builtin_dynamic_object_size)
#  define ZMIJ_CHECK_ROOM 1
#else
#  define ZMIJ_CHECK_ROOM 0
#endif

namespace zmij {
namespace details_int {
namespace {

using detail::uint128;
using detail::uint128_t;
using detail::umul128;

// Traps unless `out` has room for `need` bytes. Skipped when the size isn't
// known, exactly as _FORTIFY_SOURCE does.
ZMIJ_INLINE void check_room(void* out, size_t need) noexcept {
  if (!ZMIJ_CHECK_ROOM) return;
#if ZMIJ_CHECK_ROOM
  size_t room = __builtin_dynamic_object_size(out, 0);
  if (room != size_t(-1) && room < need) __builtin_trap();
#else
  (void)out, (void)need;
#endif
}

// Copy for destinations already covered by a check_room call. Bypasses the
// fortified memcpy, whose per-copy check is a runtime computation whenever
// the destination offset isn't constant -- as in itoa, where the digit count
// decides where the last digits land, costing a call plus clamp branches on
// every conversion.
ZMIJ_INLINE void copy_bytes(void* dst, const void* src, size_t n) noexcept {
#if ZMIJ_HAS_BUILTIN(__builtin_memcpy)
  __builtin_memcpy(dst, src, n);
#else
  memcpy(dst, src, n);  // MSVC: memcpy is an intrinsic and isn't fortified.
#endif
}

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
constexpr bool is_big_endian = true;
#else
constexpr bool is_big_endian = false;
#endif

inline auto bswap64(uint64_t x) noexcept -> uint64_t {
#if ZMIJ_HAS_BUILTIN(__builtin_bswap64)
  return __builtin_bswap64(x);
#elif ZMIJ_MSC_VER
  return _byteswap_uint64(x);
#else
  return ((x & 0xff00000000000000) >> 56) | ((x & 0x00ff000000000000) >> 40) |
         ((x & 0x0000ff0000000000) >> 24) | ((x & 0x000000ff00000000) >> +8) |
         ((x & 0x00000000ff000000) << +8) | ((x & 0x0000000000ff0000) << 24) |
         ((x & 0x000000000000ff00) << 40) | ((x & 0x00000000000000ff) << 56);
#endif
}

inline auto clz(uint64_t x) noexcept -> int {
  assert(x != 0);
#if ZMIJ_HAS_BUILTIN(__builtin_clzll)
  return __builtin_clzll(x);
#elif defined(_M_AMD64) && defined(__AVX2__)
  // Use lzcnt only on AVX2-capable CPUs that have this BMI instruction.
  return __lzcnt64(x);
#elif defined(_M_AMD64) || defined(_M_ARM64)
  unsigned long idx;
  _BitScanReverse64(&idx, x);  // Fallback to the BSR instruction.
  return 63 - idx;
#elif ZMIJ_MSC_VER
  // Fallback to the 32-bit BSR instruction.
  unsigned long idx;
  if (_BitScanReverse(&idx, uint32_t(x >> 32))) return 31 - idx;
  _BitScanReverse(&idx, uint32_t(x));
  return 63 - idx;
#else
  int n = 64;
  for (; x > 0; x >>= 1) --n;
  return n;
#endif
}

// Used by the SSE4.1 to_bcd8 length count only.
[[ZMIJ_MAYBE_UNUSED]] inline auto ctz(uint64_t x) noexcept -> int {
  assert(x != 0);
#if ZMIJ_HAS_BUILTIN(__builtin_ctzll)
  return __builtin_ctzll(x);
#elif defined(_M_AMD64) || defined(_M_ARM64)
  unsigned long idx;
  _BitScanForward64(&idx, x);
  return idx;
#elif ZMIJ_MSC_VER
  unsigned long idx;
  if (_BitScanForward(&idx, uint32_t(x))) return idx;
  _BitScanForward(&idx, uint32_t(x >> 32));
  return idx + 32;
#else
  int n = 0;
  for (; (x & 1) == 0; x >>= 1) ++n;
  return n;
#endif
}

constexpr auto umul128_hi64(uint64_t x, uint64_t y) noexcept -> uint64_t {
  return uint64_t(umul128(x, y) >> 64);
}

// Returns true_value if condition != 0, else false_value, without branching
// (from zmij.cc). gcc turns a ?: that guards a multiply into a branch, which
// mispredicts on mixed digit counts; the asm pins it to a cmov.
ZMIJ_INLINE auto select(uint64_t condition, int64_t true_value,
                        int64_t false_value) noexcept -> int64_t {
  // Clang can figure it out on its own.
  if (!ZMIJ_X86_64 || ZMIJ_CLANG) return condition ? true_value : false_value;
  ZMIJ_ASM(
      volatile("test %2, %2\n\t"
               "cmovne %1, %0\n\t" :  //
               "+r"(false_value) : "r"(true_value),
               "r"(condition) : "cc"));
  return false_value;
}

inline auto count_trailing_nonzeros(uint64_t x) noexcept -> int {
  // We count the number of bytes until there are only zeros left.
  // The code is equivalent to
  //   return 8 - clz(x) / 8
  // but if the BSR instruction is emitted (as gcc on x64 does with
  // default settings), subtracting the constant before dividing allows
  // the compiler to combine it with the subtraction which it inserts
  // due to BSR counting in the opposite direction.
  //
  // Additionally, the BSR instruction requires a zero check.  Since the
  // high bit is unused we can avoid the zero check by shifting the
  // datum left by one and inserting a sentinel bit at the end. This can
  // be faster than the automatically inserted range check.
  if (is_big_endian) x = bswap64(x);
  return (size_t(70) - clz((x << 1) | 1)) / 8;  // size_t for native arithmetic
}

// Converts value in the range [0, 100) to a string. GCC generates a bit better
// code when value is pointer-size (https://www.godbolt.org/z/5fEPMT1cc).
// Unused on the AVX2 tiers, whose kernels never leave SIMD registers.
[[ZMIJ_MAYBE_UNUSED]] inline auto digits2(size_t value) noexcept -> const char* {
  // Align data since unaligned access may be slower when crossing a
  // hardware-specific boundary.
  alignas(2) static const char data[] =
      "0001020304050607080910111213141516171819"
      "2021222324252627282930313233343536373839"
      "4041424344454647484950515253545556575859"
      "6061626364656667686970717273747576777879"
      "8081828384858687888990919293949596979899";
  return &data[value * 2];
}

constexpr int div10k_exp = 40;
constexpr uint32_t div10k_sig = uint32_t((1ull << div10k_exp) / 10000 + 1);
constexpr uint32_t neg10k = uint32_t((1ull << 32) - 10000);

constexpr int div100_exp = 19;
constexpr uint32_t div100_sig = (1 << div100_exp) / 100 + 1;
constexpr uint32_t neg100 = (1 << 16) - 100;

constexpr int div10_exp = 10;
constexpr uint32_t div10_sig = (1 << div10_exp) / 10 + 1;
constexpr uint32_t neg10 = (1 << 8) - 10;

constexpr uint64_t zeros = 0x0101010101010101u * '0';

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

// Start multipliers for the 64-bit chain, per digit count 1..20. Both
// halves start from a two-limb fixed-point reciprocal of the value itself,
// so neither the split nor the alignment is a separate step:
//
//   high: value * 2^57 * 10^(2 - len), the u32 multiplier at 121 bits --
//         D1D2 above bit 57, the other eighteen digits as the fraction;
//   low:  frac(value / 10^(len - 10)) * 2^57 -- the low ten digits as a
//         fraction, zero for len <= 10.
//
// One 64-bit limb is not enough for either. The low half needs ten exact
// fraction digits of a 20-digit value, a ~97-bit reciprocal (k = 1 already
// fails with 64), and a ten-digit start from a plain imul is off above
// 5.97e9 whichever way it is cut. Each start is
// value * m1 + mulhi(value, m0) with m = m1 * 2^64 + m0; the first term's
// 128-bit product has a zero low half, so the sum needs no carry.
//
// The high start's fraction holds eighteen digits where 2^57 resolves
// seventeen, so its pairs cannot be read off as they are -- a value like
// 1000000000|9999999999 sits 1e-18 below a pair boundary. The caller first
// subtracts the low fraction / 1e8 (mulhi by inv1e8), leaving a multiple of
// 1e-8 plus a small positive error, exactly the u32 chain's situation.
//
// The biases in m0 make each start's error one-sided (mulhi truncates):
// value * bias / 2^64 lands in [3, 30) for the high start, covering the
// truncation of the start and of the correction, and in [1, 10) for the
// low one; the chains tolerate 2^57 * 1e-8 and 2^57 * 1e-10.
struct u64_chain_muls {
  struct limbs {
    uint64_t hi, lo;
  };
  // ceil(2^121 / den) for den < 2^60, by bitwise long division.
  static constexpr auto ceil_pow2_div(uint64_t den) -> limbs {
    uint64_t hi = 0, lo = 0, r = 1;
    for (int i = 0; i < 121; ++i) {
      r <<= 1;
      uint64_t bit = r >= den;
      r -= bit ? den : 0;
      hi = (hi << 1) | (lo >> 63);
      lo = (lo << 1) | bit;
    }
    if (r != 0 && ++lo == 0) ++hi;
    return {hi, lo};
  }
  // ceil(2^64 / den) for den not a power of two.
  static constexpr auto ceil_2p64_div(uint64_t den) -> uint64_t {
    return ~uint64_t(0) / den + 1;
  }
  static constexpr auto add(limbs m, uint64_t b) -> limbs {
    m.lo += b;
    if (m.lo < b) ++m.hi;
    return m;
  }

  uint64_t entries[21][4] = {};       // {h1, h0, l1, l0} per length
  uint64_t inv1e8 = 184467440738ull;  // ceil(2^64 / 1e8)
  // ZMIJ_U64_CHAIN == 2 (itoa_u64_split_chain): the u32 per-length
  // multiplier for whichever part rides the aligned chain -- the whole value
  // at len <= 9, the high part v / 1e10 at len >= 11 -- and 0 at len == 10,
  // where the value goes through the fixed-field chain instead.
  uint64_t split_align[21] = {};
  // ceil(2^97 / 1e10): v / 1e10 = mulhi(v, .) >> 33, exact over 2^64.
  // 1e10 for the multiply-back. ceil(2^90 / 1e8): the ten-digit fixed
  // field's start, (L * .) >> 33, error under 1.2 units.
  uint64_t split_consts[3] = {15845632502852867519ull, 10000000000ull,
                              12379400392853802749ull};
  // ZMIJ_U64_CHAIN == 3 (itoa_u64_blocks): the aligned chain's multiplier
  // per length -- the u32 multiplier for the 8-digit top block (an integer)
  // at len >= 13, 10^(6 - digits) for the middle or low block's fraction
  // times 100 otherwise -- and ceil(2^83 / 1e6), whose 128-bit product with
  // a value of up to 20 digits has the exact quotient by 1e6 above bit 83
  // and the remainder as a fraction below (slip 0.35, allowed 0.52).
  //
  // Per-block factor tables, so that each block's start multiply takes its
  // own per-length factor and nothing follows the select, were measured
  // slower both ways (selecting the destination, or scaling the three
  // candidates before the select): the fixed fields' starts then wait on a
  // table load behind count_digits instead of an immediate x100, which is
  // ~8 cycles later on the path to the last digit, and gcc lost 5-10%
  // throughput.
  uint64_t blk_align[21] = {};
  // ZMIJ_U64_CHAIN == 4 (itoa_u64_blocks3): the same, at a 54-bit fixed
  // point so the steps can be x1000 (1000 * 2^54 < 2^64): 10^(6 - digits)
  // for a lower block's fraction times 1000, the top block's multiplier with
  // its leading TRIPLE above bit 54.
  uint64_t blk3_align[21] = {};
  uint64_t blk_m6 = 9671406556917033398ull;
  // ceil(2^103 / 1e12): v / 1e12 exact above bit 103 (slip 0.026, allowed
  // 0.55) and the twelve low digits as the fraction below; the middle
  // block's pairs read off that fraction, the low block's digits beneath
  // them are real digits, so no boundary is closer than 1e-12.
  uint64_t blk_m12 = 10141204801825835212ull;
  constexpr u64_chain_muls() {
    uint64_t pow10[20] = {1};
    for (int i = 1; i < 20; ++i) pow10[i] = pow10[i - 1] * 10;
    for (int len = 1; len <= 20; ++len) {
      limbs h = len <= 2 ? limbs{(uint64_t(1) << 57) * pow10[2 - len], 0}
                         : add(ceil_pow2_div(pow10[len - 2]),
                               3 * ceil_2p64_div(pow10[len - 1]));
      limbs l = len <= 10 ? limbs{0, 0}
                          : add(ceil_pow2_div(pow10[len - 10]),
                                ceil_2p64_div(pow10[len - 1]));
      entries[len][0] = h.hi;
      entries[len][1] = h.lo;
      entries[len][2] = l.hi;
      entries[len][3] = l.lo;
      int k = len <= 9 ? len : len - 10;  // 0 at len == 10
      if (k != 0) {
        split_align[len] = k <= 2 ? (uint64_t(1) << 57) * pow10[2 - k]
                                  : ((uint64_t(1) << 57) + pow10[k - 2] - 1) /
                                        pow10[k - 2];
      }
      // The fractions arrive already multiplied by 100 (the fixed fields'
      // first step), so the lower blocks' factors are 10^(6 - digits).
      if (len <= 6) {
        blk_align[len] = pow10[6 - len];
        blk3_align[len] = pow10[6 - len];
      } else if (len <= 12) {
        blk_align[len] = pow10[12 - len];
        blk3_align[len] = pow10[12 - len];
      } else {
        int j = len - 12;
        blk_align[len] = j <= 2 ? (uint64_t(1) << 57) * pow10[2 - j]
                                : ((uint64_t(1) << 57) + pow10[j - 2] - 1) /
                                      pow10[j - 2];
        blk3_align[len] = j <= 3 ? (uint64_t(1) << 54) * pow10[3 - j]
                                 : ((uint64_t(1) << 54) + pow10[j - 3] - 1) /
                                       pow10[j - 3];
      }
    }
  }
};

// digits2's pairs, for the copy that lives in static_data. Two entries of
// padding so a four-byte read of the last pair stays inside the table.
struct u32_pair_table {
  uint16_t entries[102] = {};
  constexpr u32_pair_table() {
    for (int i = 0; i < 100; ++i) {
      entries[i] = uint16_t(('0' + i / 10) | ('0' + i % 10) << 8);
    }
  }
};

// Digit triples for the x1000 chain (ZMIJ_U64_CHAIN == 4): three characters
// and a pad byte per entry, so a triple moves as one 4-byte store whose pad
// the next store overwrites. 4 KB. One entry of padding for the last
// over-read.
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

// Splits x < 1e8 into (x / 10000) << 32 | (x % 10000). x < 1e8 is a caller
// precondition the type cannot express: values reach ~1e8 (27 bits) so the
// input is uint32_t, but uint32_t's range (~4.29e9) runs well past the
// reciprocal's ~4.94e8 exactness limit, so an out-of-contract input would
// silently divide wrong. The result packs into 64 bits, and the divide
// multiply is widened back to 64 bits, where it must stay.
[[ZMIJ_MAYBE_UNUSED]] ZMIJ_INLINE auto split10k(uint32_t x) noexcept
    -> uint64_t {
  return x + neg10k * ((uint64_t(x) * div10k_sig) >> div10k_exp);
}

// count_digits tables. The index is the RAW output of the leading-zero
// instruction so no fixup is ever emitted: with LZCNT (or ARM's clz) that is
// clz(n | 1) itself, while on x64 without it clz lowers to bsr ^ 63, so
// indexing by clz(n | 1) ^ 63 cancels back into the plain bsr result. The
// entries are computed rather than spelled out: for MSB position b the estimate
// is the digit count of 2^(b+1) - 1 and the correction threshold is
// 10^(estimate-1) (0 for the one-digit rows, so the correction never fires).
#if defined(__LZCNT__) || (ZMIJ_MSC_VER && defined(__AVX2__)) || !ZMIJ_X86_64
#  define ZMIJ_COUNT_DIGITS_BSR 0  // hardware returns the leading-zero count as-is
#else
#  define ZMIJ_COUNT_DIGITS_BSR 1  // clz evaluated via bsr ^ 63
#endif

struct count_digits_tables {
#if !ZMIJ_USE_NEON
  // Fused form valid only for n < 1e16 (< 2^54): each entry is
  // (estimate << 54) - threshold, so a single 64-bit add + `>> 54` yields the
  // digit count, the power-of-10 compare folded into the add's carry. First
  // member; on NEON the equivalent rows live at the front of `data` instead
  // (see inc_lt1e16_rows).
  uint64_t inc_lt1e16[65] = {};
#endif
  // Digit-count estimate of a 64-bit value by MSB position, plus the
  // power-of-ten thresholds (indexed by estimate) deciding the -1 correction.
  // Row 64 serves n == 0 on the defined-at-zero clz form (never indexed by
  // the bsr form).
  uint8_t estimate[65] = {};
#if ZMIJ_OPTIMIZE_SIZE
  // Correction thresholds indexed by the digit estimate.
  uint64_t pow10[21] = {};
#else
  // Correction threshold indexed by the leading-zero index rather than by the
  // digit estimate.
  uint64_t threshold[65] = {};
#endif

private:
  // Table index of an entry by MSB position.
  static constexpr auto index64(int msb) noexcept -> int {
    return ZMIJ_COUNT_DIGITS_BSR ? msb : 63 - msb;
  }

public:
  // Table index for a value.
  static auto index_of(uint64_t n) noexcept -> uint64_t {
#if ZMIJ_COUNT_DIGITS_BSR
    // bsr is undefined at zero; the | 1 makes it legal and ^ 63 cancels the
    // clz lowering back into the plain bsr result.
    return clz(n | 1) ^ 63;
#elif ZMIJ_HAS_BUILTIN(__builtin_clzg)
    // The hardware count is defined at zero (lzcnt / ARM clz return 64) and
    // row 64 covers it, so no | 1 is needed.
    return unsigned(__builtin_clzg(n, 64));
#elif ZMIJ_MSC_VER && ZMIJ_X86_64
    return __lzcnt64(n);  // BSR == 0 on MSVC x64 implies AVX2, so lzcnt exists
#else
    return clz(n | 1);
#endif
  }

  constexpr count_digits_tables() {
    uint64_t p10[20] = {1};  // 10^i, i in [0, 19]
    for (int i = 1; i < 20; ++i) p10[i] = p10[i - 1] * 10;
#if ZMIJ_OPTIMIZE_SIZE
    for (int t = 2; t <= 20; ++t) pow10[t] = p10[t - 1];
#endif
    for (int b = 0; b < 64; ++b) {
      uint64_t max_val = (uint64_t(2) << b) - 1;  // b == 63 wraps to ~0
      int t = 1;  // digit count of max_val
      while (t < 20 && max_val >= p10[t]) ++t;
      estimate[index64(b)] = uint8_t(t);
#if !ZMIJ_USE_NEON
      if (b < 54)  // n < 1e16 => MSB <= 53
        inc_lt1e16[index64(b)] = (uint64_t(t) << 54) - (t > 1 ? p10[t - 1] : 0);
#endif
#if !ZMIJ_OPTIMIZE_SIZE
      threshold[index64(b)] = t > 1 ? p10[t - 1] : 0;
#endif
    }
    // Row 64: n == 0 under the defined-at-zero clz form. One digit, no
    // correction (threshold[64] stays 0 from the initializer).
    estimate[64] = 1;
#if !ZMIJ_USE_NEON
    inc_lt1e16[64] = uint64_t(1) << 54;
#endif
  }
};

#if ZMIJ_USE_NEON
// The NEON layout stores only rows 10..64: the index -- a leading-zero count
// of a value below 2^54 (or 64 for zero) -- never goes below 10, and the
// entry load wants byte offset index * 8 straight off the pinned data
// pointer (one scaled register-offset ldr, no address add), so rows 0..9 are
// dead space that data's scalar-constant head occupies instead.
struct inc_lt1e16_rows {
  uint64_t rows[55] = {};

  constexpr inc_lt1e16_rows() {
    uint64_t p10[20] = {1};  // 10^i, i in [0, 19]
    for (int i = 1; i < 20; ++i) p10[i] = p10[i - 1] * 10;
    for (int b = 0; b < 54; ++b) {  // n < 1e16 => MSB <= 53, index 63 - b >= 10
      uint64_t max_val = (uint64_t(2) << b) - 1;
      int t = 1;  // digit count of max_val
      while (t < 20 && max_val >= p10[t]) ++t;
      rows[63 - b - 10] = (uint64_t(t) << 54) - (t > 1 ? p10[t - 1] : 0);
    }
    // Row 64: n == 0 under the defined-at-zero clz form (one digit).
    rows[64 - 10] = uint64_t(1) << 54;
  }
};
#endif  // ZMIJ_USE_NEON

struct data {
  static constexpr auto splat64(uint64_t x) -> uint128 { return {x, x}; }
  static constexpr auto splat32(uint32_t x) -> uint128 {
    return splat64(uint64_t(x) << 32 | x);
  }
  static constexpr auto splat16(uint16_t x) -> uint128 {
    return splat32(uint32_t(x) << 16 | x);
  }
  static constexpr auto pack8(uint8_t a, uint8_t b, uint8_t c, uint8_t d,  //
                              uint8_t e, uint8_t f, uint8_t g, uint8_t h)
      -> uint64_t {
    using u64 = uint64_t;
    return u64(h) << 56 | u64(g) << 48 | u64(f) << 40 | u64(e) << 32 |
           u64(d) << 24 | u64(c) << 16 | u64(b) << +8 | u64(a);
  }

#if ZMIJ_USE_NEON
  static constexpr int32_t neg10k = 0x10000 - 10000;

  using int32x4 = std::conditional_t<ZMIJ_MSC_VER != 0, int32_t[4], int32x4_t>;
  using int16x8 = std::conditional_t<ZMIJ_MSC_VER != 0, int16_t[8], int16x8_t>;

  // Scalar-constant head, exactly 80 bytes: it occupies the dead rows 0..9
  // of the fused count_digits table that follows (see inc_lt1e16_rows), and
  // staying under byte 80 keeps every pair inside ldp immediate range.
  // mul_const and neg1e8 are adjacent for the itoa head's single ldp.
  uint64_t mul_const = 0xabcc77118461cefd;
  // (1 << 32) - 1e8: one madd packs a value's base-1e8 divmod as
  // remainder | quotient << 32 (see to_unshuffled_digits_itoa).
  uint64_t neg1e8 = (uint64_t(1) << 32) - 100000000;
  // u64toa head constants, paired for one ldp: the full-range /1e4 umulh
  // reciprocal (post-shift 11, the compiler's own magic) and the 16-digit
  // threshold 1e16 - 1.
  uint64_t u64toa_consts[2] = {0x346dc5d63886594b, 9999999999999999};
  int32x4 multipliers32 = {div10k_sig, neg10k, div100_sig << 12, neg100};
  int16x8 multipliers16 = {0xce0, neg10};
  // Full-range u32 /100 reciprocal (ceil(2^37 / 100), shift 37) paired with
  // the divisor so the u64 path's digits2 tail gets both from one ldp.
  uint32_t div100_full[2] = {0x51EB851F, 100};
  uint64_t hundred_million = 100000000;
  // Rows 10..64 of the fused count table, at byte offset 80 == 10 * 8.
  inc_lt1e16_rows inc_rows;
#endif
#if ZMIJ_USE_SSE
  // Ordered so the SIMD kernel constants fit in a single cache line.
  uint128 div100 = splat32(div100_sig);
  uint128 div10 = splat16((1 << 16) / 10 + 1);
#  if ZMIJ_USE_SSE4_1
  uint128 neg100 = splat32(details_int::neg100);
  uint128 neg10 = splat16((1 << 8) - 10);
  // The full 16-byte reversal, as raw memory bytes 15, 14, ..., 0. Written
  // against detail::uint128's lo-first layout: the (hi, lo) constructor takes
  // the *high* half first, so the byte run 15..8 goes in the lo member.
  // (The itoa-benchmark fork spells this with swapped arguments because its
  // local uint128 stores hi first -- the bytes, not the code, are the spec.)
  uint128 bswap = uint128{pack8(7, 6, 5, 4, 3, 2, 1, 0),
                          pack8(15, 14, 13, 12, 11, 10, 9, 8)};
#  else
  uint128 hundred = splat32(100);
  uint128 moddiv10 = splat16(10 * (1 << 8) - 1);
#  endif  // ZMIJ_USE_SSE4_1
  uint128 div10k = splat64(div10k_sig);
  uint128 neg10k = splat64(details_int::neg10k);
  uint128 zeros = splat64(details_int::zeros);
#  if !ZMIJ_USE_SSE4_1
  // 10^lz for lz = 16 - len in [0, 15]: scaling a len-digit value by it moves
  // the MSD into the top digit of the 16-digit field.
  uint64_t scale10[16] = {1,
                          10,
                          100,
                          1000,
                          10000,
                          100000,
                          1000000,
                          10000000,
                          100000000,
                          1000000000,
                          10000000000,
                          100000000000,
                          1000000000000,
                          10000000000000,
                          100000000000000,
                          1000000000000000};
#  endif  // !ZMIJ_USE_SSE4_1
#endif    // ZMIJ_USE_SSE

  // Reverse-and-left-align shuffle for integer output. Indexing at offset `lz`
  // (the leading-zero count) yields a window {15-lz, 14-lz, ..., 0, <zero>...}
  // that reverses an MSB-first BCD vector while dropping `lz` leading zeros in a
  // single pshufb. Indices >= 0x80 emit a zero byte (positions past the last
  // significant digit, which the caller does not write out). Only itoa_body's
  // SSE4.1 pshufb uses it (SSE2 itoa left-aligns by the scale10 pre-scale;
  // the padded bodies use bswap), so it's absent from non-SSE4.1 builds.
#if ZMIJ_USE_SSE4_1
  // The 0x80 run extends to offset 24 so every all-padding window is a valid
  // 16-byte load. Offsets past 16 arise where a store's digits are entirely
  // overwritten by a later store: u64toa lets its kernel length go negative
  // (down to -7) rather than clamping it, which puts the offset 16 - len as
  // high as 23.
  alignas(32) unsigned char revalign_shuffle[40] = {
      15,   14,   13,   12,   11,   10,   9,    8,    7,    6,
      5,    4,    3,    2,    1,    0,    0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
  // Like revalign_shuffle, but for itoa_body10's lane layout (lane0 = mid
  // 4 digits, lane1 = top 4, lane2 = bottom 2): indexing at 10 - len drops
  // the leading zeros and emits the ten digits MSB-first in one pshufb.
  alignas(32) unsigned char revalign_shuffle10[26] = {
      7,    6,    5,    4,    3,    2,    1,    0,    9,    8,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
#  if ZMIJ_USE_AVX2
  // Sliding reversal window for itoa_body_head16_pad's 256-bit head+tail pass.
  // The base [7..0, 15..8] is the per-8-byte-half reversal to_ascii16x2_256
  // emits. Loading 16 bytes at offset lz = 16 - hlen gives the head lane
  // (reverse + drop lz leading zeros, 0x80 tail); offset 0 gives the fixed tail
  // lane -- one array serves both, merged with loadu2_m128i. lz is in [0, 13]
  // (hlen in [3, 16]; the [2^63, 2^64) corner has a 3-digit head), so the max
  // read at offset 13 + 16 stays inside the 32 bytes.
  alignas(32) unsigned char mixed_align_shuffle[32] = {
      7,    6,    5,    4,    3,    2,    1,    0,
      15,   14,   13,   12,   11,   10,   9,    8,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
  // Sliding gather+trim for itoa_top8. The base picks the 8 top-block
  // digits MSD-first from the four /10 lanes (each 32-bit lane holds
  // [units, tens] in its low 16 bits). Loading 16 bytes at offset (8 - len)
  // fuses the leading-zero trim into the same pshufb; 0x80 lanes past the
  // significant digits emit zero (not stored). Offset <= 7, so the 16-byte read
  // at offset 7 stays inside the 24 bytes.
  alignas(32) unsigned char top8_shuffle[24] = {
      13,   12,   9,    8,    5,    4,    1,    0,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
  // Float constants for the reciprocal digit kernels, kept in the table so they
  // load as disp(base) off the shared data pointer like the integer constants.
#    if ZMIJ_USE_AVX2_U64_FP
  alignas(16) float peel4_recip[4] = {1e-3f, 1e-2f, 1e-1f, 1e0f};  // to_ascii4_ps
  alignas(16) float peel4_bias[4] = {8388608.0f + '0', 8388608.0f + '0',
                                     8388608.0f + '0', 8388608.0f + '0'};
  alignas(16) float ten_ps[4] = {10.0f, 10.0f, 10.0f, 10.0f};
#    endif  // ZMIJ_USE_AVX2_U64_FP
#    if ZMIJ_USE_AVX2_U64_FP || ZMIJ_USE_AVX512_BODY
  // Sliding gather for the to_ascii4_dig_ps digits (ASCII in the low byte of
  // each 32-bit lane, MSD first): loading 16 bytes at offset lz both packs
  // the four digits and drops lz leading ones in the same pshufb. lz <= 4,
  // so the 16-byte read at offset 4 stays inside the 32 bytes. Shared with
  // to_ascii4_512, whose lanes have the same layout.
  alignas(32) unsigned char peel4_pack[32] = {
      0,    4,    8,    12,   0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
#    endif  // ZMIJ_USE_AVX2_U64_FP || ZMIJ_USE_AVX512_BODY
#    if ZMIJ_USE_AVX512_BODY
  // to_ascii8_pd: 10^-(7 - j) * (1 + 2^-40) for lane j, floor(n / 10^k) for
  // n < 1e8 via a round-down FMA. The tiny upward bias keeps the product
  // above the exact quotient, so the floor never lands one below at integer
  // quotients; it stays under 1e8 * 2^-40 < 1e-4, so it never carries into
  // the next integer either.
#define ZMIJ_R(k) (k * (1.0 + 0x1p-40))
  alignas(64) double recip8[8] = {ZMIJ_R(1e-7), ZMIJ_R(1e-6), ZMIJ_R(1e-5),
                                  ZMIJ_R(1e-4), ZMIJ_R(1e-3), ZMIJ_R(1e-2),
                                  ZMIJ_R(1e-1), ZMIJ_R(1e0)};
#undef ZMIJ_R
  // Per-lane x10 multiplier for the digit step: the previous digit's
  // quotient comes from the lane below by valignq; lane 0 (the top digit)
  // has none, so it multiplies by 0 -- digit = q there.
  alignas(64) double ten8[8] = {0.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0};
  // Reciprocals for the two u64 group divides, v / 1e16 (>> 51 of the high
  // half) and v / 1e8 (>> 26). Kept in the table so they load as disp(base)
  // off the shared data pointer instead of two 10-byte movabs into GPRs,
  // like the NEON u64toa_consts and the u128 divmod constants.
  uint64_t u64_div_consts[2] = {0x39a5652fb1137857ull, 0xabcc77118461cefdull};
  // Sliding trim for the body's 16 MSD-first digit bytes: the window at
  // offset lz drops the lz leading zeros and zero-fills the tail.
  alignas(32) unsigned char trim16[32] = {
      0,    1,    2,    3,    4,    5,    6,    7,
      8,    9,    10,   11,   12,   13,   14,   15,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
#    endif  // ZMIJ_USE_AVX512_BODY
  alignas(16) float top8_recip[4] = {1e0f, 1e-2f, 1e-4f, 1e-6f};  // itoa_top8
  alignas(16) float hundred_ps[4] = {100.0f, 100.0f, 100.0f, 100.0f};
#  endif  // ZMIJ_USE_AVX2
#endif    // ZMIJ_USE_SSE4_1

#if ZMIJ_USE_NEON
  // Reverse-and-left-align shuffle for integer output. The BCD from
  // to_unshuffled_digits_itoa is LSD-first across the whole vector (byte b =
  // digit 15 - b), so the first 16 entries are the plain descending run;
  // indexing at offset `lz` (leading-zero count) reverses while dropping `lz`
  // leading zeros, and offset 0 is a pure reversal (used by itoa_body16_pad).
  // Indices >= 16 (0x80) emit a zero byte past the last significant digit.
  alignas(32) unsigned char revalign_shuffle[31] = {
      15,   14,   13,   12,   11,   10,   9,    8,    7,    6,   5,
      4,    3,    2,    1,    0,    0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
      0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80};
  // Post-shuffle bias for itoa_i32, row-selected by neg: negatives get '-'
  // on byte 0 (which holds a padded BCD leading zero after the widened
  // shuffle window) and '0' on the digits. Two 16-byte rows rather than a
  // 17-byte sliding pair so the row address is neg << 4 off the base and the
  // struct offset folds into the load's scaled immediate.
  alignas(32) unsigned char sign_bias[2][16] = {
      {'0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
       '0', '0'},
      {'-', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
       '0', '0'}};
  // u128 wide-path constants: the 128-bit /1e16 reciprocal (hi, lo), the
  // second peel's 5^16 reciprocal (ceil(2^96 / 5^16)), and 1e16 itself --
  // loaded instead of mov/movk-materialized (~15 instructions per wide
  // call). Plain ldrs: the head's ldp range is fully occupied.
  uint64_t u128_consts[4] = {0x39a5652fb1137856, 0xd30baf9a1e626a6d,
                             0x734aca5f6226f0b, 10000000000000000};
#endif  // ZMIJ_USE_NEON

  count_digits_tables cd_tables;
  // Appended last so every offset above is untouched: the 32-bit chain's
  // per-length alignment multipliers, here rather than in their own object
  // so they load off the same pinned base as the count table instead of
  // needing a second address.
  u32_align_muls u32_align;
  u32_pair_table u32_pairs;
  u64_chain_muls u64_chain;
  u64_triple_table u64_triples;
};
alignas(64) constexpr data static_data;

#if ZMIJ_USE_NEON
// count_digits_lt_1e16 loads the fused count entry from byte offset
// index * 8 of `data` itself; the index (a leading-zero count of n < 2^54,
// or 64 for zero) is never below 10, and the scalar head must exactly fill
// those dead rows so stored row 0 lands in unreachable row 10's slot.
static_assert(offsetof(data, inc_rows) == 10 * sizeof(uint64_t),
              "scalar head must end exactly at the count table's row 10");
static_assert(offsetof(data, inc_rows) + sizeof(inc_lt1e16_rows::rows) ==
                  65 * sizeof(uint64_t),
              "stored rows must cover count indices 10..64");
#endif

#if ZMIJ_USE_NEON  // An optimized version for NEON by Dougall Johnson.

// Converts four numbers < 10000, one in each 32-bit lane, to BCD digits.
ZMIJ_INLINE auto to_bcd_4x4(int32x4_t efgh_abcd_mnop_ijkl,
                            const data& d) noexcept -> uint8x16_t {
  // Compiler barrier, or clang breaks the subsequent MLA into UADDW + MUL.
  ZMIJ_ASM(("" : "+w"(efgh_abcd_mnop_ijkl)));

  int32x4_t ef_ab_mn_ij =
      vqdmulhq_n_s32(efgh_abcd_mnop_ijkl, d.multipliers32[2]);
  int16x8_t gh_ef_cd_ab_op_mn_kl_ij = vreinterpretq_s16_s32(
      vmlaq_n_s32(efgh_abcd_mnop_ijkl, ef_ab_mn_ij, d.multipliers32[3]));
  int16x8_t high_10s =
      vqdmulhq_n_s16(gh_ef_cd_ab_op_mn_kl_ij, d.multipliers16[0]);
  return vreinterpretq_u8_s16(
      vmlaq_n_s16(gh_ef_cd_ab_op_mn_kl_ij, high_10s, d.multipliers16[1]));
}

#elif ZMIJ_USE_SSE

using m128ptr = const __m128i*;

// Converts four numbers < 10000, one in each 32-bit lane, to BCD digits.
// Digits in each 32-bit lane will be in order for SSE2, reversed for SSE4.1.
ZMIJ_INLINE auto to_bcd_4x4(__m128i y, const data& d) noexcept -> __m128i {
  const __m128i div100 = _mm_load_si128(m128ptr(&d.div100));
  const __m128i div10 = _mm_load_si128(m128ptr(&d.div10));
#  if ZMIJ_USE_SSE4_1
  const __m128i neg100 = _mm_load_si128(m128ptr(&d.neg100));
  const __m128i neg10 = _mm_load_si128(m128ptr(&d.neg10));

  // _mm_mullo_epi32 is SSE 4.1
  __m128i z = _mm_add_epi64(
      y,
      _mm_mullo_epi32(neg100, _mm_srli_epi32(_mm_mulhi_epu16(y, div100), 3)));
  return _mm_add_epi16(z, _mm_mullo_epi16(neg10, _mm_mulhi_epu16(z, div10)));
#  else
  const __m128i hundred = _mm_load_si128(m128ptr(&d.hundred));
  const __m128i moddiv10 = _mm_load_si128(m128ptr(&d.moddiv10));

  __m128i y_div_100 = _mm_srli_epi16(_mm_mulhi_epu16(y, div100), 3);
  __m128i y_mod_100 = _mm_sub_epi16(y, _mm_mullo_epi16(y_div_100, hundred));
  __m128i z = _mm_or_si128(_mm_slli_epi32(y_mod_100, 16), y_div_100);
  return _mm_sub_epi16(_mm_slli_epi16(z, 8),
                       _mm_mullo_epi16(moddiv10, _mm_mulhi_epu16(z, div10)));
#  endif  // ZMIJ_USE_SSE4_1
}

#  if ZMIJ_USE_SSE4_1
// Converts four numbers < 10000, one in each 32-bit lane, to ASCII digits,
// reversed within each 32-bit lane like to_bcd_4x4. The '0' bias is added to
// z in parallel with the 10s mulhi/mullo chain.
ZMIJ_INLINE auto to_ascii_4x4(__m128i y, const data& d) noexcept -> __m128i {
  const __m128i div100 = _mm_load_si128(m128ptr(&d.div100));
  const __m128i div10 = _mm_load_si128(m128ptr(&d.div10));
  const __m128i neg100 = _mm_load_si128(m128ptr(&d.neg100));
  const __m128i neg10 = _mm_load_si128(m128ptr(&d.neg10));
  const __m128i zeros = _mm_load_si128(m128ptr(&d.zeros));

  __m128i z = _mm_add_epi64(
      y,
      _mm_mullo_epi32(neg100, _mm_srli_epi32(_mm_mulhi_epu16(y, div100), 3)));
  __m128i biased = _mm_add_epi16(z, zeros);
  // Compiler barrier to prevent gcc and clang from reassociating and adding
  // zeros to the mullo result, and thus lengthening the critical path.
  ZMIJ_ASM(("" : "+x"(biased)));
  return _mm_add_epi16(biased,
                       _mm_mullo_epi16(neg10, _mm_mulhi_epu16(z, div10)));
}
#  endif  // ZMIJ_USE_SSE4_1

#  if ZMIJ_USE_AVX2_U64_FP
// Converts one number < 10000 to its four ASCII digits via a float reciprocal
// multiply. The four lanes hold floor(n/1000), floor(n/100), floor(n/10), n;
// a per-lane truncation floors exactly (n < 2^24, so n and every quotient are
// representable in f32 and the reciprocal rounding never crosses an integer
// boundary), and fnmadd(10, shift1(qf), qf) isolates each decimal digit as
// digit_k = qf_k - 10 * qf_{k-1}. Returns the len significant digits as
// ASCII in the low bytes (most-significant first, zero fill above), ready
// for a 4-byte store: the sliding peel4_pack window both packs the digit
// lanes and drops the 4 - len leading zeros in one pshufb.
ZMIJ_INLINE auto to_ascii4_ps(uint32_t n, uint64_t len,
                              const data& d) noexcept -> __m128i {
  const __m128 recip = _mm_load_ps(d.peel4_recip);
  const __m128 ten = _mm_load_ps(d.ten_ps);
  // peel4_bias = 2^23 + '0': adding it to the exact-integer digit forces the
  // float->int round-magic (the integer lands in the low mantissa bits) while
  // also biasing by '0', so the low byte of each lane is directly the ASCII code
  // -- no cvttps and no separate '0' add. The add runs parallel with the shift.
  const __m128 bias = _mm_load_ps(d.peel4_bias);
  __m128 xf = _mm_cvtepi32_ps(_mm_set1_epi32(int(n)));
  __m128 qf = _mm_round_ps(_mm_mul_ps(xf, recip),
                           _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
  __m128 shifted = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(qf), 4));
  // digit_k + '0' + 2^23 = (qf_k + bias) - 10 * qf_{k-1}
  __m128i dig =
      _mm_castps_si128(_mm_fnmadd_ps(ten, shifted, _mm_add_ps(qf, bias)));
  __m128i pack = _mm_loadu_si128(m128ptr(d.peel4_pack + (4 - len)));
  return _mm_shuffle_epi8(dig, pack);
}
#  endif  // ZMIJ_USE_AVX2_U64_FP

#  if ZMIJ_USE_AVX512_BODY
// Converts n < 1e8 to its eight ASCII digits, MSD first in the low 8 bytes
// (zero above). One digit per f64 lane: lane j holds
// q = floor(n / 10^(7-j)) + 2^52 + '0' from one round-down FMA -- with the
// sum above 2^52 the f64 ulp is 1, so rounding toward -inf *is* the floor,
// and the '0' rides in the bias. digit = q - 10 * (q_prev - bias), q_prev
// the lane below (valignq, zero-filled at lane 0 whose multiplier is 0), is
// exact; the bias has to come off q_prev first (d - 9 * 2^52 would need 56
// mantissa bits). vpmovqb keeps the low byte of each lane -- the ASCII code.
ZMIJ_INLINE auto to_ascii8_pd(uint32_t n, const data& d) noexcept -> __m128i {
  const __m512d recip = _mm512_load_pd(d.recip8);
  const __m512d ten = _mm512_load_pd(d.ten8);
  const __m512d bias = _mm512_set1_pd(4503599627370496.0 + '0');
  __m512d nf = _mm512_cvtepi64_pd(_mm512_set1_epi64(n));
  __m512d q = _mm512_fmadd_round_pd(nf, recip, bias,
                                    _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  __m512d q1 = _mm512_castsi512_pd(_mm512_alignr_epi64(
      _mm512_castpd_si512(q), _mm512_setzero_si512(), 7));
  __m512d dig = _mm512_fnmadd_pd(ten, _mm512_sub_pd(q1, bias), q);
  return _mm512_cvtepi64_epi8(_mm512_castpd_si512(dig));
}

// Writes the 16 ASCII digits of hi * 1e8 + lo (hi, lo < 1e8) at out, left-
// aligned by dropping lz leading zeros; the 16 - lz digits are followed by
// junk digits up to out + 16 (the caller's buffer contract permits it). The
// two 8-digit chains are independent; one sliding pshufb trims the pair.
ZMIJ_INLINE void itoa_body16_pd(char* out, uint32_t hi, uint32_t lo,
                                uint64_t lz, const data& d) noexcept {
  __m128i digits = _mm_unpacklo_epi64(to_ascii8_pd(hi, d), to_ascii8_pd(lo, d));
  __m128i trim = _mm_loadu_si128(m128ptr(d.trim16 + lz));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
                   _mm_shuffle_epi8(digits, trim));
}
#  endif  // ZMIJ_USE_AVX512_BODY

#endif  // ZMIJ_USE_SSE

struct bcd_result {
  uint64_t bcd;
  int len;
};

// to_bcd8 with the base-10000 quotient abcd = abcdefgh / 10000 supplied by the
// caller, so callers that can compute it off the critical path (e.g. the u32
// fallback, where it equals value / 1e6, available in parallel with
// value / 100) skip the chained divide.
ZMIJ_INLINE auto to_bcd8_split(uint32_t abcdefgh, uint32_t abcd) noexcept
    -> bcd_result {
  if (!ZMIJ_USE_SSE && !ZMIJ_USE_NEON) {
    // Three steps BCD. Base 10000 -> base 100 -> base 10 (see split10k for
    // the simultaneous div/mod trick, continued here at the lower bases).
    uint64_t abcd_efgh = abcdefgh + neg10k * uint64_t(abcd);
    uint64_t ab_cd_ef_gh =
        abcd_efgh +
        neg100 * (((abcd_efgh * div100_sig) >> div100_exp) & 0x7f0000007f);
    uint64_t a_b_c_d_e_f_g_h =
        ab_cd_ef_gh +
        neg10 * (((ab_cd_ef_gh * div10_sig) >> div10_exp) & 0xf000f000f000f);
    uint64_t bcd = is_big_endian ? a_b_c_d_e_f_g_h : bswap64(a_b_c_d_e_f_g_h);
    return {bcd, count_trailing_nonzeros(bcd)};
  }

  const auto* d = &static_data;
  ZMIJ_ASM(("" : "+r"(d)));  // Load constants from memory.

#if ZMIJ_USE_NEON
  uint64_t abcd_efgh_64 = abcdefgh + neg10k * uint64_t(abcd);
  int32x4_t abcd_efgh = vcombine_s32(
      vreinterpret_s32_u64(vcreate_u64(abcd_efgh_64)), vdup_n_s32(0));
  uint8x16_t digits_128 = to_bcd_4x4(abcd_efgh, *d);
  uint8x8_t digits = vget_low_u8(digits_128);
  uint64_t bcd = vget_lane_u64(vreinterpret_u64_u8(vrev64_u8(digits)), 0);
  return {bcd, count_trailing_nonzeros(bcd)};
#elif ZMIJ_USE_SSE4_1
  uint64_t abcd_efgh = abcdefgh + neg10k * uint64_t(abcd);
  uint64_t unshuffled_bcd =
      _mm_cvtsi128_si64(to_bcd_4x4(_mm_set_epi64x(0, abcd_efgh), *d));
  int len = unshuffled_bcd ? 8 - ctz(unshuffled_bcd) / 8 : 0;
  return {bswap64(unshuffled_bcd), len};
#elif ZMIJ_USE_SSE
  // Evaluate the 4-digit limbs and arrange them such that we get a result which
  // is in the correct order.
  uint64_t abcd_efgh =
      (uint64_t(abcdefgh) << 32) - uint64_t((10000ull << 32) - 1) * abcd;
  __m128i v = to_bcd_4x4(_mm_set_epi64x(0, abcd_efgh), *d);
#  if defined(__x86_64__) || defined(_M_X64)
  uint64_t bcd = _mm_cvtsi128_si64(v);
#  else
  uint64_t bcd = uint64_t(_mm_cvtsi128_si32(_mm_srli_si128(v, 4))) << 32 |
                 uint32_t(_mm_cvtsi128_si32(v));
#  endif
  return {bcd, count_trailing_nonzeros(bcd)};
#endif  // ZMIJ_USE_SSE
}

auto to_bcd8(uint32_t abcdefgh) noexcept -> bcd_result {
  return to_bcd8_split(
      abcdefgh, uint32_t((uint64_t(abcdefgh) * div10k_sig) >> div10k_exp));
}

// Number of decimal digits in n (1 for n == 0). Branchless: the MSB position
// gives a log10 estimate via a small table, corrected by a single power-of-10
// compare (the Kendall Willets technique, as used by fmt). The tables live in
// `data`, so they load as disp(base) off the same pinned pointer as the other
// constants rather than via their own RIP-relative address.
ZMIJ_INLINE auto count_digits(uint64_t n, const data& d) noexcept -> uint64_t {
  uint64_t z = count_digits_tables::index_of(n);
#if ZMIJ_OPTIMIZE_SIZE
  uint64_t t = d.cd_tables.estimate[z];
  return t - (n < d.cd_tables.pow10[t]);
#else
  return d.cd_tables.estimate[z] - (n < d.cd_tables.threshold[z]);
#endif
}

// Number of decimal digits in n, valid only for n < 1e16. Fused single-load
// form (see inc_lt1e16): one add + shift, no second dependent load or compare.
ZMIJ_INLINE auto count_digits_lt_1e16(uint64_t n, const data& d) noexcept
    -> uint64_t {
  assert(n < uint64_t(1e16));
  uint64_t i = count_digits_tables::index_of(n);
#if ZMIJ_USE_NEON
  // Entry at byte offset i * 8 off the data pointer itself: i >= 10 always
  // (n < 2^54), and data's scalar head occupies rows 0..9's space, so the
  // load is one scaled register-offset ldr with no address add.
  uint64_t inc;
  memcpy(&inc, reinterpret_cast<const char*>(&d) + i * 8, sizeof(inc));
  return (n + inc) >> 54;
#else
  return (n + d.cd_tables.inc_lt1e16[i]) >> 54;
#endif
}

// Number of decimal digits in a 32-bit n (1 for n == 0). Every uint32_t is
// below 1e16, so the fused form covers it and no 32-bit table is needed.
ZMIJ_INLINE auto count_digits(uint32_t n, const data& d) noexcept -> uint64_t {
  return count_digits_lt_1e16(n, d);
}

#if ZMIJ_USE_INT128
// High 128 bits of the 256-bit product a*b.
ZMIJ_INLINE auto mulhi128(uint128_t a, uint128_t b) noexcept -> uint128_t {
  uint64_t a0 = uint64_t(a), a1 = uint64_t(a >> 64);
  uint64_t b0 = uint64_t(b), b1 = uint64_t(b >> 64);
  uint128_t t0 = umul128(a0, b0);
  uint128_t t1 = umul128(a1, b0) + uint64_t(t0 >> 64);
  uint128_t t2 = umul128(a0, b1) + uint64_t(t1);
  return umul128(a1, b1) + uint64_t(t1 >> 64) + uint64_t(t2 >> 64);
}

// Division of uint128_t by 1e16, explicit implementation avoids libcall.
struct divmod_1e16_result {
  uint128_t quot;
  uint64_t rem;
};
ZMIJ_INLINE auto divmod_1e16(uint128_t n,
                             [[ZMIJ_MAYBE_UNUSED]] const data& d) noexcept
    -> divmod_1e16_result {
#if ZMIJ_USE_NEON
  // The constants come from static_data (see u128_consts); materializing
  // them costs mov + 3 movk apiece.
  const uint128_t magic =
      (uint128_t(d.u128_consts[0]) << 64) | d.u128_consts[1];
  uint128_t q = mulhi128(n, magic) >> 51;
  return {q, uint64_t(n - q * d.u128_consts[3])};
#else
  const uint128_t magic =
      (uint128_t(0x39a5652fb1137856ull) << 64) | 0xd30baf9a1e626a6dull;
  uint128_t q = mulhi128(n, magic) >> 51;
  return {q, uint64_t(n - q * uint64_t(1e16))};
#endif
}

// Divmod by 1e16 for the second peel: n = value / 1e16 < 2**75, so with
// 1e16 = 2**16 * 5**16 the quotient needs only one 64-bit reciprocal --
// (n >> 16) < 2**59 divided by 5**16 (magic exact to 2**62) -- and the
// remainder, < 1e16, comes from the low 64 bits alone.
struct divmod_1e16_narrow_result {
  uint32_t quot;
  uint64_t rem;
};

ZMIJ_INLINE auto divmod_1e16_narrow(
    uint128_t n, [[ZMIJ_MAYBE_UNUSED]] const data& d) noexcept
    -> divmod_1e16_narrow_result {
#if ZMIJ_USE_NEON
  uint32_t q =
      uint32_t(umul128_hi64(uint64_t(n >> 16), d.u128_consts[2]) >> 32);
  // Remainder is evaluated mod 2**64; quot is <= 7 digits, so uint32_t holds
  // it and every consumer gets the cheaper 32-bit count_digits.
  return {q, uint64_t(n) - q * d.u128_consts[3]};
#else
  constexpr uint64_t div5p16_sig = 0x734aca5f6226f0b;  // ceil(2**96 / 5**16)
  uint32_t q = uint32_t(umul128_hi64(uint64_t(n >> 16), div5p16_sig) >> 32);
  // Remainder is evaluated mod 2**64; quot is <= 7 digits, so uint32_t holds
  // it and every consumer gets the cheaper 32-bit count_digits.
  return {q, uint64_t(n) - q * uint64_t(1e16)};
#endif
}
#endif  // ZMIJ_USE_INT128

#if ZMIJ_USE_NEON
// to_unshuffled_digits with the base-1e8 split packed by one madd -- value +
// ((1 << 32) - 1e8) * (value / 1e8) = remainder | quotient << 32 -- placing
// the low 8-digit group in lane 0. The BCD bytes then come out LSD-first
// across the whole vector (byte b = digit 15 - b), matching
// revalign_shuffle's descending windows.
ZMIJ_INLINE auto to_unshuffled_digits_itoa(uint64_t value, const data& d)
    -> uint8x16_t {
  uint64_t abcdefgh = uint64_t(umul128(value, d.mul_const) >> 90);
  uint64_t packed = value + d.neg1e8 * abcdefgh;
  // Compiler barrier, or clang unpairs the 64-bit pack into vector inserts.
  ZMIJ_ASM(("" : "+r"(packed)));
  int32x2_t ijklmnop_abcdefgh = vreinterpret_s32_u64(vcreate_u64(packed));

  int32x2_t ijkl_abcd = vreinterpret_s32_u32(
      vshr_n_u32(vreinterpret_u32_s32(
                     vqdmulh_n_s32(ijklmnop_abcdefgh, d.multipliers32[0])),
                 9));
  int32x2_t mnop_ijkl_efgh_abcd_32 =
      vmla_n_s32(ijklmnop_abcdefgh, ijkl_abcd, d.multipliers32[1]);

  int32x4_t mnop_ijkl_efgh_abcd = vreinterpretq_s32_u32(
      vshll_n_u16(vreinterpret_u16_s32(mnop_ijkl_efgh_abcd_32), 0));
  return to_bcd_4x4(mnop_ijkl_efgh_abcd, d);
}

// Build the 16-wide BCD of value in [0, 1e16), convert to ASCII, and
// apply shuffle.
ZMIJ_INLINE auto to_ascii16_and_shuffle(uint64_t value, uint8x16_t shuffle,
                                        const data& d) noexcept -> uint8x16_t {
  uint8x16_t ascii =
      vaddq_u8(to_unshuffled_digits_itoa(value, d), vdupq_n_u8('0'));
  return vqtbl1q_u8(ascii, shuffle);
}

// Convert value in [0, 1e16) to ASCII digits, write left-aligned at out.
// Returns the past-the-end pointer, out + len. `len` is the digit count of
// `value`, which the caller supplies (it depends only on `value`, so it
// computes in parallel with the BCD work; u32-range callers use the cheaper
// fused 32-bit counter).
// Mirrors the SSE4.1 itoa_body, folding the BCD reversal and leading-zero drop
// into one vqtbl1q_u8.
ZMIJ_INLINE char* itoa_body(char* out, uint64_t value, uint64_t len,
                            const data& d) noexcept {
  uint64_t leading_zeroes = 16 - len;
  uint8x16_t shuffle = vld1q_u8(d.revalign_shuffle + leading_zeroes);
  vst1q_u8(reinterpret_cast<uint8_t*>(out),
           to_ascii16_and_shuffle(value, shuffle, d));
  return out + len;
}

// No narrow 32-bit kernel on NEON (the SSE4.1 SWAR-pack diet measured
// exact instruction-count and time parity with this route on the M5); the
// 32-bit entry forwards to the 16-digit body.
ZMIJ_INLINE char* itoa_body10(char* out, uint32_t value, uint64_t len,
                              const data& d) noexcept {
  return itoa_body(out, uint64_t(value), len, d);
}

// Signed 32-bit body folding the '-' into the single 16-byte store: the
// shuffle window is widened by one for negatives (byte 0 then holds a padded
// BCD leading zero), and the post-shuffle bias -- sign_bias at offset
// 1 - neg -- turns that zero into '-' while biasing the digits with '0'.
ZMIJ_INLINE char* itoa_i32(char* out, int32_t value, const data& d) noexcept {
  uint32_t mag = value >= 0 ? uint32_t(value) : -uint32_t(value);
  uint64_t neg = value < 0;
  uint64_t chars = count_digits(mag, d) + neg;
  uint8x16_t shuffle = vld1q_u8(d.revalign_shuffle + (16 - chars));
  uint8x16_t bias = vld1q_u8(d.sign_bias[neg]);
  vst1q_u8(
      reinterpret_cast<uint8_t*>(out),
      vaddq_u8(vqtbl1q_u8(to_unshuffled_digits_itoa(mag, d), shuffle), bias));
  return out + chars;
}

// Writes exactly 16 ASCII digits of `value` in [0, 1e16) at `out`, zero-padded,
// no length trim -- a mid/low 16-digit chunk of a u128. Offset 0 into
// revalign_shuffle is a pure reversal (the analogue of the SSE4.1 bswap).
ZMIJ_INLINE void itoa_body16_pad(char* out, uint64_t value,
                                 const data& d) noexcept {
  uint8x16_t shuffle = vld1q_u8(d.revalign_shuffle);
  vst1q_u8(reinterpret_cast<uint8_t*>(out),
           to_ascii16_and_shuffle(value, shuffle, d));
}

// Writes 32 ASCII digits: `mid` at out[0,16) then `low` at out[16,32), both
// zero-padded. Mirrors the SSE4.1 (non-AVX2) two-chunk itoa_body32_pad.
ZMIJ_NOINLINE static void itoa_body32_pad(char* out, uint64_t mid,
                                          uint64_t low,
                                          const data& d) noexcept {
  itoa_body16_pad(out, mid, d);
  itoa_body16_pad(out + 16, low, d);
}

#elif ZMIJ_USE_SSE4_1

// Mirrors the NEON implementation

// Builds the 16 ASCII digits from the two 8-digit lanes (hi = value / 1e8,
// lo = value % 1e8) and applies shuffle. Taking the lanes rather than the
// value lets u64toa compute them from independent divides of v (see there).
ZMIJ_INLINE auto to_ascii16_lanes_and_shuffle(uint32_t hi, uint32_t lo,
                                              const __m128i& shuffle,
                                              const data& d) noexcept
    -> __m128i {
  const __m128i div10k = _mm_load_si128(m128ptr(&d.div10k));
  const __m128i neg10k = _mm_load_si128(m128ptr(&d.neg10k));
  __m128i x = _mm_set_epi64x(hi, lo);
  __m128i y = _mm_add_epi64(
      x, _mm_mul_epu32(neg10k,
                       _mm_srli_epi64(_mm_mul_epu32(x, div10k), div10k_exp)));
  return _mm_shuffle_epi8(to_ascii_4x4(y, d), shuffle);
}

ZMIJ_INLINE auto to_ascii16_and_shuffle(uint64_t value, const __m128i& shuffle,
                                        const data& d) noexcept -> __m128i {
  return to_ascii16_lanes_and_shuffle(uint32_t(value / 100'000'000),
                                      uint32_t(value % 100'000'000), shuffle,
                                      d);
}

// Unused under AVX2, where the u64 path uses itoa_body_lanes and the u128
// paths use itoa_body_head16_pad / itoa_top8.
[[ZMIJ_MAYBE_UNUSED]] ZMIJ_INLINE char* itoa_body(char* out, uint64_t value,
                                                  uint64_t len,
                                                  const data& d) noexcept {
  uint64_t leading_zeroes = 16 - len;
  __m128i shuffle = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(d.revalign_shuffle + leading_zeroes));

  __m128i ascii = to_ascii16_and_shuffle(value, shuffle, d);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), ascii);
  return out + len;
}

// itoa_body with the value / 1e8 divmod lanes supplied by the caller, and the
// revalign_shuffle offset (16 - digit count) rather than the count itself, so
// the caller can pass an offset past 16 -- an all-padding window emitting 16
// zero bytes -- where a later store overwrites the field entirely. The caller
// advances its own output pointer. Used by the gated u64 splits only.
[[ZMIJ_MAYBE_UNUSED]] ZMIJ_INLINE void itoa_body_lanes(char* out, uint32_t hi, uint32_t lo,
                                 uint64_t leading_zeroes,
                                 const data& d) noexcept {
  __m128i shuffle = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(d.revalign_shuffle + leading_zeroes));

  __m128i ascii = to_ascii16_lanes_and_shuffle(hi, lo, shuffle, d);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), ascii);
}

ZMIJ_INLINE char* itoa_body10(char* out, uint32_t value, uint64_t len,
                              const data& d) noexcept {
  __m128i shuffle =
      _mm_loadu_si128(m128ptr(d.revalign_shuffle10 + (10 - len)));
  uint32_t high8 = value / 100;
  uint32_t top4 = value / 1'000'000;
  uint32_t low2 = value - high8 * 100;
  uint64_t ae = high8 + neg10k * uint64_t(top4);
  __m128i x = _mm_set_epi64x(low2, ae);
  __m128i ascii = to_ascii_4x4(x, d);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
                   _mm_shuffle_epi8(ascii, shuffle));
  return out + len;
}

// Write value in [0, 1e16) as ASCII at out, zero-padded.
// This is a mid/low 16-digit chunk of a u128. Unused under AVX2, which fuses
// the padded chunks into 256-bit passes.
[[ZMIJ_MAYBE_UNUSED]] ZMIJ_INLINE void itoa_body16_pad(
    char* out, uint64_t value, const data& d) noexcept {
  __m128i shuffle = _mm_load_si128(m128ptr(&d.bswap));

  __m128i ascii = to_ascii16_and_shuffle(value, shuffle, d);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), ascii);
}

#  if ZMIJ_USE_AVX2
// Broadcasts the 64-bit splat pattern of a data constant straight from
// memory.  Reading eight bytes is enough for all, doing it this way
// measured faster than expanding the constants to 32 bytes.
ZMIJ_INLINE auto bcastq256(const void* p) noexcept -> __m256i {
  int64_t v;
  copy_bytes(&v, p, sizeof v);
  return _mm256_set1_epi64x(v);
}

// 32 ASCII digits of two values in [0, 1e16): lane0 = a, lane1 = b. Same
// sequence as the SSE4.1 to_ascii_4x4, but widened to two 128-bit lanes; the
// '0' bias is added to z in parallel with the 10s mulhi/mullo chain. The lane
// setup is picked to minimize setup time (remainders become available after
// quotients). The caller shuffles accordingly.
ZMIJ_INLINE auto to_ascii16x2_256(uint64_t a, uint64_t b,
                                  const data& d) noexcept -> __m256i {
  uint32_t ah = uint32_t(a / 100'000'000), al = uint32_t(a % 100'000'000);
  uint32_t bh = uint32_t(b / 100'000'000), bl = uint32_t(b % 100'000'000);
  __m256i x = _mm256_set_epi64x(bl, bh, al, ah);  // lane0 = a, lane1 = b
  const __m256i div10k = bcastq256(&d.div10k);
  const __m256i neg10k = bcastq256(&d.neg10k);
  const __m256i div100 = bcastq256(&d.div100);
  const __m256i div10 = bcastq256(&d.div10);
  const __m256i neg100 = bcastq256(&d.neg100);
  const __m256i neg10 = bcastq256(&d.neg10);
  const __m256i zeros = bcastq256(&d.zeros);
  __m256i y = _mm256_add_epi64(
      x,
      _mm256_mul_epu32(
          neg10k, _mm256_srli_epi64(_mm256_mul_epu32(x, div10k), div10k_exp)));
  __m256i z = _mm256_add_epi64(
      y, _mm256_mullo_epi32(
             neg100, _mm256_srli_epi32(_mm256_mulhi_epu16(y, div100), 3)));
  // Compiler barrier, or gcc reassociates the final sum to
  // (product + zeros) + z, moving the bias back onto the critical path.
  __m256i biased = _mm256_add_epi16(z, zeros);
  ZMIJ_ASM(("" : "+x"(biased)));
  return _mm256_add_epi16(
      biased, _mm256_mullo_epi16(neg10, _mm256_mulhi_epu16(z, div10)));
}

// Writes 32 ASCII digits: mid (16 digits) at out[0,16) then low at out[16,32),
// both zero-padded. Left inlinable under AVX2: the itoa_top8 u128 tail
// benefits (gcc gains ~1-2.5%, clang unchanged). The other tiers keep the
// noinline barrier, which otherwise pessimizes their other cases via extra
// stack adjustment.
static void itoa_body32_pad(char* out, uint64_t mid, uint64_t low,
                            const data& d) noexcept {
  __m256i ascii_bcd = to_ascii16x2_256(mid, low, d);  // lane0 = mid, lane1 = low
  __m256i shuffle = _mm256_broadcastsi128_si256(
      _mm_load_si128(m128ptr(d.mixed_align_shuffle)));
  __m256i ascii = _mm256_shuffle_epi8(ascii_bcd, shuffle);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), ascii);
}

// Writes a trimmed head chunk (`head` < 1e16, `hlen` significant digits) left-
// aligned at `out`, immediately followed by the fixed 16-digit `tail` chunk at
// `out + hlen`. Both chunks are converted in one 256-bit pass; lane0 gets the
// reverse+trim revalign shuffle, lane1 the plain reversal. The two 16-byte
// lanes are stored to separate addresses (offset by hlen), so the digits
// concatenate without any lane-crossing shuffle. Returns out + hlen + 16.
ZMIJ_INLINE char* itoa_body_head16_pad(char* out, uint64_t head, uint64_t hlen,
                                       uint64_t tail, const data& d) noexcept {
  __m256i ascii_bcd = to_ascii16x2_256(head, tail, d);  // lane0=head, lane1=tail
  // lane0 (head): sliding window at offset lz = 16 - hlen; lane1 (tail): the
  // fixed reversal at offset 0. Both come from the one mixed_align_shuffle
  // array.
  __m256i mask =
      _mm256_loadu2_m128i(m128ptr(d.mixed_align_shuffle),
                          m128ptr(d.mixed_align_shuffle + (16 - hlen)));
  __m256i ascii = _mm256_shuffle_epi8(ascii_bcd, mask);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
                   _mm256_castsi256_si128(ascii));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out + hlen),
                   _mm256_extracti128_si256(ascii, 1));
  return out + hlen + 16;
}
#  else
ZMIJ_INLINE void itoa_body32_pad(char* out, uint64_t mid, uint64_t low,
                                 const data& d) noexcept {
  itoa_body16_pad(out, mid, d);
  itoa_body16_pad(out + 16, low, d);
}
#  endif  // ZMIJ_USE_AVX2

#elif ZMIJ_USE_SSE

// Builds the 16 first ASCII digits of `value` in [0, 1e16), right-aligned
// and zero-padded.
ZMIJ_INLINE auto to_ascii16(uint64_t value, const data& d) noexcept
    -> __m128i {
  uint32_t hi = uint32_t(value / 100'000'000);
  uint32_t lo = uint32_t(value % 100'000'000);
  const __m128i div10k = _mm_load_si128(m128ptr(&d.div10k));
  const __m128i neg10k = _mm_load_si128(m128ptr(&d.neg10k));
  __m128i x = _mm_set_epi64x(hi, lo);
  __m128i y = _mm_add_epi64(
      x, _mm_mul_epu32(neg10k,
                       _mm_srli_epi64(_mm_mul_epu32(x, div10k), div10k_exp)));
  y = _mm_shuffle_epi32(y, _MM_SHUFFLE(0, 1, 2, 3));
  return _mm_or_si128(to_bcd_4x4(y, d), _mm_load_si128(m128ptr(&d.zeros)));
}

// Writes value in [0, 1e16) as ASCII at dst, zero-padded.
ZMIJ_INLINE void itoa_body16_pad(char* dst, uint64_t value,
                                 const data& d) noexcept {
  _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), to_ascii16(value, d));
}

ZMIJ_INLINE void itoa_body32_pad(char* dst, uint64_t mid, uint64_t low,
                                 const data& d) noexcept {
  itoa_body16_pad(dst, mid, d);
  itoa_body16_pad(dst + 16, low, d);
}

// Convert value in [0, 1e16) to ASCII digits, write left-aligned at out.
// Returns the past-the-end pointer, out + len. `len` is the digit count of
// `value`, which the caller supplies.
ZMIJ_INLINE char* itoa_body(char* out, uint64_t value, uint64_t len,
                            const data& d) noexcept {
  // Scale by 10^(16 - len) so the MSD lands in the top digit of the field:
  // the kernel's output is left-aligned in the register and the XMM stores
  // directly -- no GPR extraction and no 128-bit shift. The kernel now waits
  // on the digit count and the scale multiply, but the returned length does
  // not.
  uint64_t scaled = value * d.scale10[16 - len];
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), to_ascii16(scaled, d));
  return out + len;
}

// Left-aligned head for a value < 1e8 (the 33-39-digit u128 top group): one
// 8-digit BCD group, right-aligned in a u64, shifted down by the leading
// zeros and stored as 8 bytes -- the following padded chunks overwrite the
// bytes past len. Cheaper than the 16-digit kernel, whose scaled form would
// wait on the digit count at the end of the two-divmod u128 chain. Mirrors
// the scalar u32 path's high-group store.
ZMIJ_INLINE char* itoa_head7(char* out, uint32_t top, uint64_t len) noexcept {
  uint64_t bcd = to_bcd8(top).bcd + zeros;
  uint64_t sh = 8 * (8 - len);
  uint64_t aligned = is_big_endian ? bcd << sh : bcd >> sh;
  copy_bytes(out, &aligned, 8);
  return out + len;
}

#endif  // ZMIJ_USE_SSE

#if ZMIJ_USE_AVX2
// The u128 highest block: top < 1e7 (<= 7 digits, so < 2^24 and exact in f32).
// Four base-100 blocks via the FP reciprocals -- no scalar divide -- then each
// block split to two digits by one SWAR /10 (the same mul/shift the scalar
// paths use), left-trimmed to `len` significant digits and stored. No LUT, no
// memcpy, one store.
ZMIJ_INLINE char* itoa_top8(char* out, uint32_t top, uint64_t len,
                            const data& d) noexcept {
  // top < 1e7 < 2^24, so top and every floor(top / 10^k) are exact in f32 and
  // the naive reciprocals truncate correctly -- no shift, no fold needed here.
  __m128 x = _mm_cvtepi32_ps(_mm_set1_epi32(int(top)));
  __m128 q = _mm_round_ps(
      _mm_mul_ps(x, _mm_load_ps(d.top8_recip)),
      _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);  // [top, /100, /1e4, /1e6]
  __m128 prev = _mm_castsi128_ps(_mm_srli_si128(_mm_castps_si128(q), 4));
  // 4 base-100 blocks in [0,99], each in the low 16 bits of a 32-bit lane.
  __m128i blocks =
      _mm_cvttps_epi32(_mm_fnmadd_ps(_mm_load_ps(d.hundred_ps), prev, q));
  const __m128i div10 = _mm_load_si128(m128ptr(&d.div10));
  const __m128i neg10 = _mm_load_si128(m128ptr(&d.neg10));
  const __m128i zeros = _mm_load_si128(m128ptr(&d.zeros));
  __m128i biased = _mm_add_epi16(blocks, zeros);
  __m128i digs = _mm_add_epi16(
      biased, _mm_mullo_epi16(neg10, _mm_mulhi_epu16(blocks, div10)));
  // One pshufb both gathers the 8 digits MSD-first and drops the (8 - len)
  // leading zeros, via the sliding top8_shuffle window.
  __m128i sh = _mm_loadu_si128(m128ptr(d.top8_shuffle + (8 - len)));
  _mm_storel_epi64(reinterpret_cast<__m128i*>(out),
                   _mm_shuffle_epi8(digs, sh));
  return out + len;
}
#endif  // ZMIJ_USE_AVX2

// The 32-bit body as a scalar jeaiii chain (see ZMIJ_U32_JEAIII). One
// multiply turns the value into the left-aligned field's leading pair, above
// bit 57, and the fraction holding its other eight digits, below. Four x100
// steps then lift each remaining pair in turn, and each goes straight to
// memory at a constant offset.
//
// Every store moves four bytes rather than two, which keeps the table reads
// clear of zero extension. The two extra characters are the next table
// entry, and the following store covers them; the last store's are covered
// by the buffer contract, which leaves everything above the digit count
// unspecified. Writing stops at out + 12, inside the 16 the caller checked.
ZMIJ_INLINE char* itoa_u32_chain(char* out, uint32_t value, uint64_t len,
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


// The 64-bit body as two ten-digit chains (see ZMIJ_U64_CHAIN and
// u64_chain_muls). The start multiplies left-align the value to a
// twenty-digit field and split it at the middle, so both chains write at
// fixed offsets -- the high ten digits at out, the low ten at out + 10 --
// with the field's trailing zeros past the returned pointer. Short values
// need no special placement: their low half is zero.
ZMIJ_INLINE char* itoa_u64_chain(char* out, uint64_t value, uint64_t len,
                                 const data& d) noexcept {
  // Low ten digits as a 57-bit fraction, then the high start with that
  // fraction's share (its digits / 1e8) taken back out.
  uint64_t f = (value * d.u64_chain.entries[len][2] +
                umul128_hi64(value, d.u64_chain.entries[len][3])) &
               u32_chain_mask;
  uint64_t p = value * d.u64_chain.entries[len][0] +
               umul128_hi64(value, d.u64_chain.entries[len][1]) -
               umul128_hi64(f, d.u64_chain.inv1e8);
  uint64_t q = f * 100;
  copy_bytes(out, &d.u32_pairs.entries[p >> 57], 4);         // D1 D2
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 2, &d.u32_pairs.entries[p >> 57], 4);     // D3 D4
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 4, &d.u32_pairs.entries[p >> 57], 4);     // D5 D6
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 6, &d.u32_pairs.entries[p >> 57], 4);     // D7 D8
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 8, &d.u32_pairs.entries[p >> 57], 4);     // D9 D10
  copy_bytes(out + 10, &d.u32_pairs.entries[q >> 57], 4);    // D11 D12
  q = (q & u32_chain_mask) * 100;
  copy_bytes(out + 12, &d.u32_pairs.entries[q >> 57], 4);    // D13 D14
  q = (q & u32_chain_mask) * 100;
  copy_bytes(out + 14, &d.u32_pairs.entries[q >> 57], 4);    // D15 D16
  q = (q & u32_chain_mask) * 100;
  copy_bytes(out + 16, &d.u32_pairs.entries[q >> 57], 4);    // D17 D18
  q = (q & u32_chain_mask) * 100;
  // Two bytes: the buffer contract ends at 20.
  copy_bytes(out + 18, &d.u32_pairs.entries[q >> 57], 2);    // D19 D20
  return out + len;
}

// The 64-bit body as split-then-align (ZMIJ_U64_CHAIN == 2): v is split at
// 1e10 first, then the high part runs the u32 aligned chain (it is under
// 1.85e9, so the plain-imul start is exact) and the low part runs a
// fixed ten-digit field whose start is one wide multiply. The high field's
// trailing zeros are overwritten by the low field, stored second at
// out + len - 10. Values under 1e10 have an empty high part: at len <= 9
// the whole value takes the aligned chain and the low field goes to junk
// space at out + 10; at len == 10 the whole value is the fixed field itself
// (the aligned start is not exact there) and the high chain's zeros go to
// out + 8, under the low field's later stores.
ZMIJ_INLINE char* itoa_u64_split_chain(char* out, uint64_t value,
                                       uint64_t len, const data& d) noexcept {
  uint64_t high = umul128_hi64(value, d.u64_chain.split_consts[0]) >> 33;
  uint64_t low = value - high * d.u64_chain.split_consts[1];
  // Selects as masks: gcc turns the ?: forms into branches (it would rather
  // skip the multiply than if-convert it), which mispredict on mixed lengths.
  uint64_t big_mask = 0 - uint64_t(len > 10);
  uint64_t hv = value ^ ((value ^ high) & big_mask);  // len > 10 ? high : value
  uint64_t p = hv * d.u64_chain.split_align[len];
  uint64_t q = uint64_t(umul128(low, d.u64_chain.split_consts[2]) >> 33) + 1;
  uint64_t t = len - 10;  // wraps for len < 10
  uint64_t short_mask = uint64_t(int64_t(t) >> 63);
  char* ho = out + (uint64_t(len == 10) << 3);
  char* lo = out + (t ^ ((t ^ 10) & short_mask));  // len >= 10 ? len - 10 : 10
  copy_bytes(ho, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(ho + 2, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(ho + 4, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(ho + 6, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(ho + 8, &d.u32_pairs.entries[p >> 57], 4);
  copy_bytes(lo, &d.u32_pairs.entries[q >> 57], 4);
  q = (q & u32_chain_mask) * 100;
  copy_bytes(lo + 2, &d.u32_pairs.entries[q >> 57], 4);
  q = (q & u32_chain_mask) * 100;
  copy_bytes(lo + 4, &d.u32_pairs.entries[q >> 57], 4);
  q = (q & u32_chain_mask) * 100;
  copy_bytes(lo + 6, &d.u32_pairs.entries[q >> 57], 4);
  q = (q & u32_chain_mask) * 100;
  copy_bytes(lo + 8, &d.u32_pairs.entries[q >> 57], 2);  // ends at out + len
  return out + len;
}

// The 64-bit body as three blocks of 8 + 6 + 6 digits (ZMIJ_U64_CHAIN == 3).
// Two folded splits, both straight from v and no multiply-back: v * m12 has
// v / 1e12 exact above bit 103 and the twelve low digits as the fraction
// below it, which the middle block reads its three pairs from; v * m6 has
// v % 1e6 as the fraction below bit 83 for the low block. The block
// holding the leading digit runs the aligned chain (4 pairs): the top block
// as an integer times the u32 multiplier, a lower block as its fraction
// times 10^(8 - digits). The other two are fixed 6-digit fields (3 pairs
// each), stored after the aligned field over its trailing zeros; a fixed
// field whose digits are all in the aligned block goes to junk space past
// the digits. The +1 on each fraction covers the shift's truncation.
ZMIJ_INLINE char* itoa_u64_blocks(char* out, uint64_t value, uint64_t len,
                                  const data& d) noexcept {
  uint128_t p1 = umul128(value, d.u64_chain.blk_m6);
  // The two fractions are the remainders scaled to 2^57: (v % 1e6) / 1e6
  // and (v % 1e12) / 1e12, not the integers.
  uint64_t fc = (uint64_t(p1 >> 26) + 1) & u32_chain_mask;
  uint128_t p2 = umul128(value, d.u64_chain.blk_m12);
  uint64_t top = uint64_t(p2 >> 103);  // v / 1e12, exact
  uint64_t fb = (uint64_t(p2 >> 46) + 1) & u32_chain_mask;
  // The fixed fields' first x100 comes before the select, so the aligned
  // block reuses it and fb / fc die here: fewer values in flight, at three
  // cycles more on the path to the aligned block's first pair.
  uint64_t pb = fb * 100;
  uint64_t pc = fc * 100;
  // Masks rather than ?: (gcc branches on those) or the asm select (its
  // condition costs a setcc + test on gcc): both compilers lower these to
  // cmovs, and gcc then needs no materialized condition at all.
  uint64_t mid_mask = 0 - uint64_t(len > 6);
  uint64_t top_mask = 0 - uint64_t(len > 12);
  uint64_t hv = pc ^ ((pc ^ pb) & mid_mask);
  hv ^= (hv ^ top) & top_mask;
  uint64_t p = hv * d.u64_chain.blk_align[len];
  // A fixed field whose digits are all in the aligned block is junk and goes
  // right after the digits, at out + len: its 8 (or 6) bytes then end at
  // out + len + 8 <= out + 20 exactly when the block is empty (len <= 12,
  // resp. <= 6), so it fits by construction and cannot touch a digit. The
  // sign mask subtracts the block offset only when the field is real.
  char* bo = out + len - (12 & uint64_t(int64_t(12 - len) >> 63));
  char* co = out + len - (6 & uint64_t(int64_t(6 - len) >> 63));
  copy_bytes(out, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 2, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 4, &d.u32_pairs.entries[p >> 57], 4);
  p = (p & u32_chain_mask) * 100;
  copy_bytes(out + 6, &d.u32_pairs.entries[p >> 57], 4);
  copy_bytes(bo, &d.u32_pairs.entries[pb >> 57], 4);
  pb = (pb & u32_chain_mask) * 100;
  copy_bytes(bo + 2, &d.u32_pairs.entries[pb >> 57], 4);
  pb = (pb & u32_chain_mask) * 100;
  copy_bytes(bo + 4, &d.u32_pairs.entries[pb >> 57], 4);
  copy_bytes(co, &d.u32_pairs.entries[pc >> 57], 4);
  pc = (pc & u32_chain_mask) * 100;
  copy_bytes(co + 2, &d.u32_pairs.entries[pc >> 57], 4);
  pc = (pc & u32_chain_mask) * 100;
  copy_bytes(co + 4, &d.u32_pairs.entries[pc >> 57], 2);  // ends at out + len
  return out + len;
}

// itoa_u64_blocks with the chains stepping by x1000 (ZMIJ_U64_CHAIN == 4):
// the aligned block as 3 + 3 + 2, each 6-digit field as 3 + 3, at a 54-bit
// fixed point. 7 chain multiplies instead of 10, 7 table reads and stores
// instead of 10, one level less on every chain; a 4 KB triple table.
// x5 as one lea; the barriers keep the compiler from refolding a x5 chain
// into an imul, which is the point of ZMIJ_U64_CHAIN_LEA.
ZMIJ_INLINE auto times5(uint64_t x) noexcept -> uint64_t {
  x += x << 2;
  ZMIJ_ASM(("" : "+r"(x)));
  return x;
}

ZMIJ_INLINE char* itoa_u64_blocks3(char* out, uint64_t value, uint64_t len,
                                   const data& d) noexcept {
  uint128_t p1 = umul128(value, d.u64_chain.blk_m6);
  uint64_t fc = (uint64_t(p1 >> 29) + 1) & u64_chain3_mask;  // (v % 1e6) / 1e6
  uint128_t p2 = umul128(value, d.u64_chain.blk_m12);
  uint64_t top = uint64_t(p2 >> 103);  // v / 1e12, exact
  uint64_t fb = (uint64_t(p2 >> 49) + 1) & u64_chain3_mask;  // (v % 1e12) / 1e12
  uint64_t pb = fb * 1000;
  uint64_t pc = fc * 1000;
  // Selection and placement as in itoa_u64_blocks: masks and sign masks.
  uint64_t mid_mask = 0 - uint64_t(len > 6);
  uint64_t top_mask = 0 - uint64_t(len > 12);
  uint64_t hv = pc ^ ((pc ^ pb) & mid_mask);
  hv ^= (hv ^ top) & top_mask;
  uint64_t p = hv * d.u64_chain.blk3_align[len];
  char* bo = out + len - (12 & uint64_t(int64_t(12 - len) >> 63));
  char* co = out + len - (6 & uint64_t(int64_t(6 - len) >> 63));
  copy_bytes(out, &d.u64_triples.entries[p >> 54], 4);
  if (ZMIJ_U64_CHAIN_LEA == 2) {
    p = (p & u64_chain3_mask) * 1000;
    copy_bytes(out + 3, &d.u64_triples.entries[p >> 54], 4);
    p = times5(times5(p & u64_chain3_mask));  // x25: the pair lands at bit 52
    copy_bytes(out + 6, &d.u32_pairs.entries[p >> 52], 4);
    copy_bytes(bo, &d.u64_triples.entries[pb >> 54], 4);
    pb = (pb & u64_chain3_mask) * 1000;
    copy_bytes(bo + 3, &d.u64_triples.entries[pb >> 54], 4);
    copy_bytes(co, &d.u64_triples.entries[pc >> 54], 4);
    pc = (pc & u64_chain3_mask) * 1000;
  } else if (ZMIJ_U64_CHAIN_LEA) {
    // 1000 = 125 * 8 and 100 = 25 * 4: multiply by the odd part only and
    // let the fixed point slide -- the next triple sits at bit 51, the pair
    // after it at bit 49 -- so each step is and, three (two) leas, shr.
    constexpr uint64_t mask51 = (uint64_t(1) << 51) - 1;
    p = times5(times5(times5(p & u64_chain3_mask)));
    copy_bytes(out + 3, &d.u64_triples.entries[p >> 51], 4);
    p = times5(times5(p & mask51));
    copy_bytes(out + 6, &d.u32_pairs.entries[p >> 49], 4);
    copy_bytes(bo, &d.u64_triples.entries[pb >> 54], 4);
    pb = times5(times5(times5(pb & u64_chain3_mask)));
    copy_bytes(bo + 3, &d.u64_triples.entries[pb >> 51], 4);
    copy_bytes(co, &d.u64_triples.entries[pc >> 54], 4);
    pc = times5(times5(times5(pc & u64_chain3_mask))) << 3;  // back to bit 54
  } else {
    p = (p & u64_chain3_mask) * 1000;
    copy_bytes(out + 3, &d.u64_triples.entries[p >> 54], 4);
    p = (p & u64_chain3_mask) * 100;
    copy_bytes(out + 6, &d.u32_pairs.entries[p >> 54], 4);
    copy_bytes(bo, &d.u64_triples.entries[pb >> 54], 4);
    pb = (pb & u64_chain3_mask) * 1000;
    copy_bytes(bo + 3, &d.u64_triples.entries[pb >> 54], 4);
    copy_bytes(co, &d.u64_triples.entries[pc >> 54], 4);
    pc = (pc & u64_chain3_mask) * 1000;
  }
  if (ZMIJ_U64_CHAIN_TAIL4) {
    copy_bytes(co + 3, &d.u64_triples.entries[pc >> 54], 4);  // to out + len + 1
  } else {
    // 3 bytes (a word and a byte store): 4 would reach out + 21 at len == 20.
    copy_bytes(co + 3, &d.u64_triples.entries[pc >> 54], 3);
  }
  return out + len;
}

#if ZMIJ_USE_INT128
ZMIJ_INLINE auto itoa_u128(char* out, uint128_t value) noexcept -> char*;
#endif

}  // namespace

// Writes the decimal representation of unsigned value to out. Minimum buffer
// sizes: u32 -> 16, u64 -> 20, u128 -> 48 bytes (+1 for the sign in the signed
// wrappers). Returns one past the last digit.
template <typename UInt>
ZMIJ_INLINE auto itoa(char* out, UInt value) noexcept -> char* {
  // One check up front covers every copy below, which then need none of their
  // own: the kernels write within this bound regardless of the digit count.
  check_room(out, sizeof(UInt) <= 4   ? uint32_buffer_size
                  : sizeof(UInt) <= 8 ? uint64_buffer_size
                                      : uint128_buffer_size);
#if ZMIJ_USE_INT128
  // Guarded like the sizeof(Int) > 8 block in itoa_signed: MSVC at /Od keeps
  // the reference to itoa_u128 in the statically-false branch, so the
  // preprocessor has to remove it where no 128-bit support exists.
  if (sizeof(UInt) > 8) {
    return itoa_u128(out, value);
  } else
#endif
  {
    uint64_t v = value;
    const auto* d = &static_data;
    ZMIJ_ASM(("" : "+r"(d)));  // Load constants from memory.
    if (sizeof(UInt) <= 4) {
      if (ZMIJ_U32_JEAIII) {
        return itoa_u32_chain(out, uint32_t(value),
                              count_digits(uint32_t(value), *d), *d);
      }
#if ZMIJ_USE_SSE4_1 || ZMIJ_USE_NEON
      return itoa_body10(out, uint32_t(value),
                         count_digits(uint32_t(value), *d), *d);
#else
      uint32_t high8 = uint32_t(value) / 100;
      uint32_t top4 = uint32_t(value) / 1'000'000;
      uint64_t hi = to_bcd8_split(high8, top4).bcd + zeros;
      uint32_t low2 = uint32_t(value) - high8 * 100;
      uint64_t len = count_digits(uint32_t(value), *d);
      uint64_t len_hi = len < 2 ? 0 : len - 2;  // 0..8 significant high chars
      uint64_t sh = (8 * (8 - len_hi)) & 63;  // &63: hsig==0 => shift is dead anyway
      uint64_t hi_aligned = is_big_endian ? hi << sh : hi >> sh;
      copy_bytes(out, &hi_aligned, 8);  // high sig at out[0..hsig)
      const char* d2 = digits2(low2);
      out[len_hi] = d2[0];
      out[len - 1] = d2[1];  // if len == 1 overwrites d2[0]
      return out + len;
#endif
    } else {
      if (ZMIJ_U64_CHAIN == 4) {
        return itoa_u64_blocks3(out, v, count_digits(v, *d), *d);
      }
      if (ZMIJ_U64_CHAIN == 3) {
        return itoa_u64_blocks(out, v, count_digits(v, *d), *d);
      }
      if (ZMIJ_U64_CHAIN == 2) {
        return itoa_u64_split_chain(out, v, count_digits(v, *d), *d);
      }
      if (ZMIJ_U64_CHAIN) {
        return itoa_u64_chain(out, v, count_digits(v, *d), *d);
      }
#if ZMIJ_USE_AVX512_BODY && ZMIJ_USE_AVX512_SPLIT12
      // 12 + 8 split: hi12 = v / 1e8 through the integer 16-digit kernel
      // (see the SSE4.1 12 + 8 form below for the unclamped 24 - c offset),
      // lo8 = v % 1e8 through the f64 digit kernel, trimmed by the trim16
      // window at 8 - min(c, 8) and stored as 8 bytes at out + klen.
      uint32_t q16 = uint32_t(umul128_hi64(v, d->u64_div_consts[0]) >> 51);
      uint64_t q8 = umul128_hi64(v, d->u64_div_consts[1]) >> 26;
      uint64_t c = count_digits(v, *d);
      uint64_t klen = c > 8 ? c - 8 : 0;
      uint32_t hi = uint32_t(q8 - q16 * 100'000'000ull);
      uint32_t lo8 = uint32_t(v - q8 * 100'000'000ull);
      itoa_body_lanes(out, q16, hi, 24 - c, *d);
      __m128i trim = _mm_loadu_si128(m128ptr(d->trim16 + (8 - c + klen)));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(out + klen),
                       _mm_shuffle_epi8(to_ascii8_pd(lo8, *d), trim));
      return out + c;
#elif ZMIJ_USE_AVX512_BODY
      // 4 + 8 + 8 split, every group through the f64 digit kernel. The head
      // is q16's low four digits: the trim window at 8 - hlen picks them out
      // of its 8-byte result (all zeros for hlen == 0), and the body's
      // 16-byte store overwrites its garbage bytes above hlen.
      uint32_t q16 = uint32_t(umul128_hi64(v, d->u64_div_consts[0]) >> 51);
      uint64_t q8 = umul128_hi64(v, d->u64_div_consts[1]) >> 26;
      uint64_t c = count_digits(v, *d);
      uint64_t hlen = c < 16 ? 0 : c - 16;
      __m128i head = _mm_shuffle_epi8(
          to_ascii8_pd(q16, *d), _mm_loadu_si128(m128ptr(d->trim16 + 8 - hlen)));
      _mm_storeu_si32(out, head);
      uint32_t hi = uint32_t(q8 - q16 * 100'000'000ull);
      uint32_t lo = uint32_t(v - q8 * 100'000'000ull);
      itoa_body16_pd(out + hlen, hi, lo, c < 16 ? 16 - c : 0, *d);
      return out + c;
#elif ZMIJ_USE_SSE4_1 && (ZMIJ_USE_AVX2_U64_FP || ZMIJ_USE_U64_SPLIT12)
      // Both SSE4.1 forms split v with the same pair of independent
      // reciprocal multiplies -- q16 = v / 1e16 and q8 = v / 1e8, where
      // (v / 1e8) / 1e8 == q16 -- so neither divide nests on the other or on
      // a cmov. They differ in where the split falls, and the tiers disagree
      // about which is better: with AVX2 the 4-digit group rides the FP digit
      // kernel on the FP ports, so peeling 4 + 16 wins; without it that group
      // would go through the GPR divmod/LUT, and 12 + 8 -- whose 8-digit
      // group reuses the integer to_ascii_4x4 -- wins instead.
      uint32_t q16 = uint32_t(v / uint64_t(1e16));
      uint64_t q8 = v / 100'000'000ull;
      uint64_t c = count_digits(v, *d);
#  if ZMIJ_USE_AVX2_U64_FP
      // 4 + 16 split: the <= 4-digit head is out of the FP digit kernel,
      // whose sliding pack window drops its leading zeros, and stores
      // straight from the register; rest = v % 1e16 goes through the
      // 16-digit kernel, whose 16-byte store overwrites the head's garbage
      // bytes above hlen.
      uint64_t hlen = c < 16 ? 0 : c - 16;
      _mm_storeu_si32(out, to_ascii4_ps(q16, hlen, *d));
      uint32_t hi = uint32_t(q8 - q16 * 100'000'000ull);
      uint32_t lo = uint32_t(v - q8 * 100'000'000ull);
      itoa_body_lanes(out + hlen, hi, lo, c < 16 ? 16 - c : 0, *d);
#  else
      // 12 + 8 split: hi12 = v / 1e8 through the 16-digit kernel, lo8 =
      // v % 1e8 as an 8-digit tail through to_ascii_4x4, trimmed and
      // reversed by one revalign_shuffle window.
      //
      // The kernel's digit count, c - 8, is not clamped: for v < 1e8 it goes
      // negative and the offset 16 - (c - 8) = 24 - c runs past the shuffle
      // table's real entries into the 0x80 run, so the kernel stores 16 zero
      // bytes that the tail store then overwrites. That keeps the mask offset
      // dependent on c alone instead of waiting for a clamp. Only the tail's
      // store address still needs one, since a negative offset would write
      // before out; it is off the critical path, and the tail's own offset
      // 16 - min(c, 8) derives from it without a second compare.
      uint64_t klen = c > 8 ? c - 8 : 0;
      uint32_t hi = uint32_t(q8 - q16 * 100'000'000ull);
      uint32_t lo8 = uint32_t(v - q8 * 100'000'000ull);
      itoa_body_lanes(out, q16, hi, 24 - c, *d);
      __m128i ascii = to_ascii_4x4(_mm_set_epi64x(0, split10k(lo8)), *d);
      __m128i shuf =
          _mm_loadu_si128(m128ptr(d->revalign_shuffle + (16 - c + klen)));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(out + klen),
                       _mm_shuffle_epi8(ascii, shuf));
#  endif
      return out + c;
#elif ZMIJ_USE_SSE || ZMIJ_USE_NEON
      // We peel off the last four digits and always write them at the end,
      // but if the number is < 10000 we don't move them around but instead
      // fill them into the SIMD kernel.  This benchmarked fastest out of
      // the variations that I tried.
#  if ZMIJ_USE_NEON
      // The big constants (the /1e4 umulh reciprocal, the 1e16 - 1 threshold
      // and the tail's /100 pair) load from static_data ldp pairs; letting
      // the compiler materialize them costs seven mov/movk and, measured on
      // the M5, ~a cycle per call.
      uint64_t high = umul128_hi64(v, d->u64toa_consts[0]) >> 11;
      uint64_t big = v > d->u64toa_consts[1];
      uint32_t low4 = uint32_t(v - high * 10000);
      uint64_t body = big ? high : v;  // body < 1e16 either way
      char* p = itoa_body(out, body, count_digits_lt_1e16(body, *d), *d);
      uint32_t low4_hi = uint32_t((uint64_t(low4) * d->div100_full[0]) >> 37);
      copy_bytes(p, digits2(low4_hi), 2);
      copy_bytes(p + 2, digits2(low4 - low4_hi * d->div100_full[1]), 2);
      // The trailing digits only count if they aren't redundant.
      return p + 4 * big;
#  else
      uint64_t high = v / 10000;
      uint32_t low4 = uint32_t(v - high * 10000);
      uint64_t big = v >= uint64_t(1e16);
      uint64_t body = big ? high : v;  // body < 1e16 either way
      char* p = itoa_body(out, body, count_digits_lt_1e16(body, *d), *d);
      copy_bytes(p, digits2(low4 / 100), 2);
      copy_bytes(p + 2, digits2(low4 % 100), 2);
      // The trailing digits only count if they aren't redundant.
      return p + 4 * big;
#  endif  // ZMIJ_USE_NEON
#else
      // u64: at most 20 digits -> three groups (top, mid 8, low 8). The top
      // group is v / 1e16 in [0, 1844], at most 4 digits, so divmod100 + two
      // digits2 lookups beat a full to_bcd8. Right-aligned, those 4 bytes land
      // at buf[4..8) -- where the len==20 read window (buf + 24 - len) begins.
      char buf[48] = {};
      uint64_t q = v / 100'000'000ull;
      uint32_t top = uint32_t(v / uint64_t(1e16));  // <= 1844
      uint64_t lo = to_bcd8(uint32_t(v - q * 100'000'000ull)).bcd + zeros;
      uint64_t mid = to_bcd8(uint32_t(q - top * 100'000'000ull)).bcd + zeros;
      uint32_t top_hi = (top * div100_sig) >> div100_exp;
      copy_bytes(buf + 4, digits2(top_hi), 2);
      copy_bytes(buf + 6, digits2(top - top_hi * 100), 2);
      copy_bytes(buf + 8, &mid, 8);
      copy_bytes(buf + 16, &lo, 8);
      uint64_t len = count_digits(v, *d);
      copy_bytes(out, buf + 24 - len, 20);
      return out + len;
#endif  // ZMIJ_USE_SSE4_1
    }
  }
}

namespace {

#if ZMIJ_USE_INT128
// gcc and clang need some handholding.  The combination of ZMIJ_NOINLINE here,
// ZMIJ_UNLIKELY in itoa_signed and ZMIJ_NOINLINE on itoa_body32_pad turned out
// to be the best compromise with neither compiler regressing >10% on some
// benchmarks.
#if ZMIJ_USE_SSE && !ZMIJ_USE_SSE4_1
ZMIJ_NOINLINE
#else
ZMIJ_INLINE
#endif
auto itoa_u128_wide(char* out, uint128_t value) noexcept -> char* {
  const auto* d = &static_data;
  ZMIJ_ASM(("" : "+r"(d)));  // Load constants from memory.
  if (!ZMIJ_USE_SSE && !ZMIJ_USE_NEON) {
    // Mirrors the SIMD paths, but we have to move in 8-digit blocks.
    bool big = value >= uint128_t(uint64_t(1e16)) * uint64_t(1e16);  // >= 1e32
    divmod_1e16_result lo = divmod_1e16(value, *d);  // lo.rem = low 16 digits
    uint64_t low_hi = to_bcd8(uint32_t(lo.rem / 100'000'000ull)).bcd + zeros;
    uint64_t low_lo = to_bcd8(uint32_t(lo.rem % 100'000'000ull)).bcd + zeros;
    // No zero-init: unwritten bytes are only ever copied into the scratch
    // region past out + len that the buffer contract already permits.
    // Digit groups end at buf + 40, so the read window buf + 40 - len starts
    // at buf + 8 at the lowest (len <= 32) and buf + 1 in the 33-39 case.
    char buf[64];
    copy_bytes(buf + 24, &low_hi, 8);
    copy_bytes(buf + 32, &low_lo, 8);
    if (!big) {  // 19-32 digits: top (<=16) + low 16
      uint64_t top = uint64_t(lo.quot);
      uint64_t top_hi = to_bcd8(uint32_t(top / 100'000'000ull)).bcd + zeros;
      uint64_t top_lo = to_bcd8(uint32_t(top % 100'000'000ull)).bcd + zeros;
      copy_bytes(buf + 8, &top_hi, 8);
      copy_bytes(buf + 16, &top_lo, 8);
      uint64_t len = 16 + count_digits(top, *d);
      copy_bytes(out, buf + 40 - len, 32);
      return out + len;
    }
    // 33-39 digits: top (<=7) + mid 16 + low 16.
    divmod_1e16_narrow_result hi = divmod_1e16_narrow(lo.quot, *d);
    uint32_t top = hi.quot;
    uint64_t mid = hi.rem;
    // top is <= 7 digits, so one to_bcd8 covers it.
    uint64_t top_8 = to_bcd8(top).bcd + zeros;
    uint64_t mid_hi = to_bcd8(uint32_t(mid / 100'000'000ull)).bcd + zeros;
    uint64_t mid_lo = to_bcd8(uint32_t(mid % 100'000'000ull)).bcd + zeros;
    copy_bytes(buf, &top_8, 8);
    copy_bytes(buf + 8, &mid_hi, 8);
    copy_bytes(buf + 16, &mid_lo, 8);
    uint64_t len = 32 + count_digits(top, *d);
    copy_bytes(out, buf + 40 - len, 40);
    return out + len;
  }
#if ZMIJ_USE_SSE || ZMIJ_USE_NEON
  divmod_1e16_result lo = divmod_1e16(value, *d);  // lo.rem = digits [0, 16)
#if ZMIJ_USE_NEON
  // Same 1e16 the divmod just loaded, so the compare reuses the register.
  uint64_t ten16 = d->u128_consts[3];
#else
  uint64_t ten16 = uint64_t(1e16);
#endif
  if (lo.quot < uint128_t(ten16)) {  // 19-32 digits: top (<=16) + low
    uint64_t q = uint64_t(lo.quot);
#if ZMIJ_USE_AVX2
    // Fuse the trimmed head (q) and the fixed low chunk into one 256-bit pass,
    // then store the two lanes at out and out + len(q) (offset concatenation,
    // no lane-crossing shuffle).
    return itoa_body_head16_pad(out, q, count_digits_lt_1e16(q, *d), lo.rem,
                                *d);
#else
    char* p = itoa_body(out, q, count_digits_lt_1e16(q, *d), *d);  // q < 1e16
    itoa_body16_pad(p, lo.rem, *d);
    return p + 16;
#endif
  }
  // hi.rem = digits [16, 32); hi.quot = top (<= 7 digits)
  divmod_1e16_narrow_result hi = divmod_1e16_narrow(lo.quot, *d);
#if ZMIJ_USE_AVX2
  char* p = itoa_top8(out, hi.quot, count_digits(hi.quot, *d), *d);
#elif ZMIJ_USE_SSE && !ZMIJ_USE_SSE4_1
  char* p = itoa_head7(out, hi.quot, count_digits(hi.quot, *d));
#else
  char* p = itoa_body(out, hi.quot, count_digits(hi.quot, *d), *d);
#endif
  itoa_body32_pad(p, hi.rem, lo.rem, *d);
  return p + 32;
#endif
}
#endif  // ZMIJ_USE_INT128

// std::make_unsigned is ill-formed for __int128 in strict-conformance mode
// (it's not a standard integer type), so map it here. The specialization sits
// behind ZMIJ_USE_INT128, which is 0 on toolchains without __int128 (e.g.
// MSVC), so the primary template handles 32/64-bit there.
template <typename Int>
struct itoa_make_unsigned {
  using type = typename std::make_unsigned<Int>::type;
};
#if ZMIJ_USE_INT128
template <>
struct itoa_make_unsigned<__int128> {
  using type = unsigned __int128;
};
#endif

}  // namespace

// Write the decimal representation of signed value.
template <typename Int>
ZMIJ_INLINE auto itoa_signed(char* out, Int value) noexcept -> char* {
  check_room(out, sizeof(Int) <= 4   ? int32_buffer_size
                  : sizeof(Int) <= 8 ? int64_buffer_size
                                     : int128_buffer_size);
#if ZMIJ_USE_INT128
  // If possible, use the 64bit path.  The 128x128 multiplications required for
  // the full width are more expensive than branching.
  if (sizeof(Int) > 8) {
    if (value == Int(int64_t(value))) [[ZMIJ_LIKELY]] {
      return itoa_signed(out, int64_t(value));
    } else [[ZMIJ_UNLIKELY]] {
      using UInt = typename itoa_make_unsigned<Int>::type;
      UInt mag = value < 0 ? -UInt(value) : UInt(value);
      *out = '-';
      out += value < 0;
      return itoa_u128_wide(out, mag);
    }
  }
#endif
  using UInt = typename itoa_make_unsigned<Int>::type;
#if ZMIJ_USE_NEON
  if (sizeof(Int) <= 4) {
    const auto* d = &static_data;
    ZMIJ_ASM(("" : "+r"(d)));  // Load constants from memory.
    return itoa_i32(out, int32_t(value), *d);
  }
#endif
  UInt mag = value >= 0 ? UInt(value) : -UInt(value);
  *out = '-';
  out += value < 0;
  return itoa(out, mag);
}

namespace {

#if ZMIJ_USE_INT128
// A u128 holds 20-39 digits. Values <= u64 delegate to the u64 path (realistic
// data is overwhelmingly small, so this branch is well predicted). Otherwise
// peel 16 decimal digits at a time with a 128-bit reciprocal: one peel leaves a
// 19-32 digit value (top <=16 + low 16); two peels leave 33-39 (top <=7 +
// mid 16 + low 16). The two interior chunks are fixed-width; only the top trims
// leading zeros.
ZMIJ_INLINE auto itoa_u128(char* out, uint128_t value) noexcept -> char* {
  if (value <= UINT64_MAX) [[ZMIJ_LIKELY]] return itoa(out, uint64_t(value));
  return itoa_u128_wide(out, value);
}
#endif

}  // namespace

template auto itoa(char* out, uint32_t value) noexcept -> char*;
template auto itoa(char* out, uint64_t value) noexcept -> char*;
template auto itoa_signed(char* out, int32_t value) noexcept -> char*;
template auto itoa_signed(char* out, int64_t value) noexcept -> char*;
#if ZMIJ_USE_INT128
template auto itoa(char* out, uint128_t value) noexcept -> char*;
template auto itoa_signed(char* out, __int128 value) noexcept -> char*;
#endif

}  // namespace details_int
}  // namespace zmij
