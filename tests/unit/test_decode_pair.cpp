/**
 * @file test_decode_pair.cpp
 * @brief Regression tests for the SSOT upper-triangle pair decode.
 *
 * Targets two defects of the pair decode:
 *   - FP32 sqrt: the Metal decode_pair used an FP32 sqrt, over-estimating the
 *     row near row boundaries so the last pair of most rows decoded WRONG for
 *     large N (the single upward `if` could not recover an over-estimate).
 *   - int32 overflow: every int32 copy overflowed the i*(2N-i-1)
 *     intermediate at N >= 46341.
 *
 * The shared dtwc::detail::decode_pair (FP64 seed + int64 correction) must
 * decode correctly at N = 8192 and N = 50000 and match the MPI
 * reference formula bit-for-bit. Pure host C++ — buildable with no CUDA or Metal
 * toolchain, so it runs everywhere.
 *
 * @author Volkan Kumtepeli
 * @date 07 Jul 2026
 */

#include <catch2/catch_test_macros.hpp>

#include <detail/decode_pair.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace {

/// Oracle A: the MPI reference formula (FP64 seed + `while`),
/// reproduced as it stood in mpi_distance_matrix.cpp before the SSOT extraction.
/// This is the "correct copy" the shared decode must match.
std::pair<std::int64_t, std::int64_t> mpi_reference_decode(std::int64_t k, std::int64_t N)
{
  const double Nd = static_cast<double>(N);
  auto i = static_cast<std::int64_t>(std::floor(
      Nd - 0.5 - std::sqrt((Nd - 0.5) * (Nd - 0.5) - 2.0 * static_cast<double>(k))));
  std::int64_t row_start = i * (2 * N - i - 1) / 2;
  while (row_start + (N - i - 1) <= k) {
    row_start += (N - i - 1);
    ++i;
  }
  const std::int64_t j = i + 1 + (k - row_start);
  return { i, j };
}

/// Independent re-encode: linear index of pair (i, j) with 0 <= i < j < N.
std::int64_t encode_pair(std::int64_t i, std::int64_t j, std::int64_t N)
{
  return i * (2 * N - i - 1) / 2 + (j - i - 1);
}

/// Correctness of the shared decode for one k. Independent of the decode method:
///   (a) matches the MPI reference exactly,
///   (b) round-trips: encode(decode(k)) == k,
///   (c) bounds: 0 <= i < j < N.
bool shared_decode_ok(std::int64_t k, std::int64_t N)
{
  std::int64_t i = -1, j = -1;
  dtwc::detail::decode_pair(k, N, i, j);
  const auto ref = mpi_reference_decode(k, N);
  return i == ref.first && j == ref.second && 0 <= i && i < j && j < N
      && encode_pair(i, j, N) == k;
}

/// Sweep k over [k0, k1) with the given stride; return the first failing k
/// (or -1 if all pass). REGISTERED pass band (zero tolerance): every sampled k
/// must satisfy shared_decode_ok().
std::int64_t first_failing_k(std::int64_t N, std::int64_t k0, std::int64_t k1,
                             std::int64_t stride)
{
  for (std::int64_t k = k0; k < k1; k += stride)
    if (!shared_decode_ok(k, N)) return k;
  return -1;
}

/// Check every row boundary for a sampled row (where the FP-seed correction
/// loop is most likely to be off by one). Returns first failing k or -1.
std::int64_t first_failing_row_boundary(std::int64_t N, std::int64_t i)
{
  if (i < 0 || i >= N - 1) return -1;
  const std::int64_t row_start = encode_pair(i, i + 1, N);
  const std::int64_t row_len = N - i - 1;
  const std::int64_t ks[] = { row_start,                    // (i, i+1)
                              row_start + row_len - 1,       // (i, N-1)
                              row_start + row_len / 2 };      // interior
  for (std::int64_t k : ks)
    if (!shared_decode_ok(k, N)) return k;
  return -1;
}

/// Oracle C: host transliteration of kDecodePairMSL
/// (dtwc/detail/decode_pair.hpp:88-116) — the integer-only, 64-bit `long` decode
/// the Metal backend prepends to its runtime-compiled kernel library, because
/// MSL has neither `double` nor a wide-enough FP32 mantissa for large N.
///
/// The body below is copied VERBATIM from that MSL source, with only the two
/// mechanical language substitutions MSL->C++ require:
///   MSL `long`               -> std::int64_t   (both are 64-bit signed)
///   MSL `sqrt((float)disc)`  -> std::sqrt(static_cast<float>(disc))
/// Nothing else changes: the `float` seed is deliberately preserved so this is
/// the SAME computation the GPU performs. The two integer correction loops
/// (`while ((s+1)*(s+1) <= disc)` / `while (s*s > disc)`) compute the EXACT
/// integer square root of the int64 `disc`, so the final (i, j) is independent
/// of any last-ULP difference between this host's float sqrt and a Metal GPU's.
///
/// Passing the test below therefore proves the ALGORITHM in kDecodePairMSL is
/// bit-identical to the SSOT dtwc::detail::decode_pair. It does NOT execute the
/// MSL *string*: that is compiled only by a Metal driver, so the string itself
/// stays RUNTIME-UNVERIFIED until a macOS Metal CI job exists (there is no Metal
/// toolchain on this host).
void msl_isqrt_decode(std::int64_t k, std::int64_t N, std::int64_t &i, std::int64_t &j)
{
  // ---- begin verbatim transliteration of kDecodePairMSL body ----
  const std::int64_t a = 2 * N - 1;
  const std::int64_t disc = a * a - 8 * k;                     // < 4N^2, fits int64
  std::int64_t s = static_cast<std::int64_t>(std::sqrt(static_cast<float>(disc)));
  while ((s + 1) * (s + 1) <= disc) ++s;                       // correct up
  while (s * s > disc) --s;                                    // correct down -> isqrt(disc)
  std::int64_t row = (a - s) / 2;
  while (row > 0 && row * (2 * N - row - 1) / 2 > k) --row;    // correct down
  std::int64_t row_start = row * (2 * N - row - 1) / 2;
  while (row_start + (N - row - 1) <= k) {                     // correct up
    row_start += (N - row - 1);
    ++row;
  }
  i = row;
  j = row + 1 + (k - row_start);
  // ---- end verbatim transliteration ----
}

} // namespace

// ---------------------------------------------------------------------------
// Decode correctness
// ---------------------------------------------------------------------------

TEST_CASE("decode_pair matches brute-force enumeration for small N", "[decode_pair]")
{
  std::int64_t bad = 0, bad_N = -1, bad_i = -1, bad_j = -1;
  for (std::int64_t N = 2; N <= 200 && bad == 0; ++N) {
    std::int64_t k = 0;
    for (std::int64_t bi = 0; bi < N; ++bi) {
      for (std::int64_t bj = bi + 1; bj < N; ++bj) {
        std::int64_t i = -1, j = -1;
        dtwc::detail::decode_pair(k, N, i, j);
        if (i != bi || j != bj) { ++bad; bad_N = N; bad_i = bi; bad_j = bj; break; }
        ++k;
      }
      if (bad) break;
    }
  }
  CAPTURE(bad_N, bad_i, bad_j);
  REQUIRE(bad == 0);
}

TEST_CASE("decode_pair is correct at N=8192", "[decode_pair]")
{
  // FP32-sqrt threshold: FP32 loses integer precision above 2^24 ~ 1.68e7,
  // and num_pairs = 8192*8191/2 ~ 3.35e7 exceeds that, so the retired FP32
  // decode went wrong in the upper half of the index range.
  constexpr std::int64_t N = 8192;
  const std::int64_t num_pairs = N * (N - 1) / 2;

  CHECK(first_failing_k(N, 0, num_pairs, 101) == -1); // dense strided sweep
  CHECK(shared_decode_ok(0, N));
  CHECK(shared_decode_ok(num_pairs - 1, N));
  for (std::int64_t k = num_pairs - 64; k < num_pairs; ++k) CHECK(shared_decode_ok(k, N));
  for (std::int64_t i : { std::int64_t(0), std::int64_t(1), std::int64_t(2),
                          std::int64_t(100), N / 4, N / 2, 3 * N / 4,
                          N - 3, N - 2 })
    CHECK(first_failing_row_boundary(N, i) == -1);
}

TEST_CASE("decode_pair is correct at N=50000", "[decode_pair]")
{
  // int32-overflow threshold: i*(2N-i-1) overflows int32 near N=46341; N=50000 is
  // safely past it. num_pairs ~ 1.25e9 is too large to sweep fully, so we test
  // a coarse global stride plus dense row boundaries around the overflow point.
  constexpr std::int64_t N = 50000;
  const std::int64_t num_pairs = N * (N - 1) / 2;

  CHECK(first_failing_k(N, 0, num_pairs, 999983) == -1); // ~1250 coarse samples
  CHECK(shared_decode_ok(0, N));
  CHECK(shared_decode_ok(num_pairs - 1, N));
  for (std::int64_t k = num_pairs - 64; k < num_pairs; ++k) CHECK(shared_decode_ok(k, N));
  for (std::int64_t i : { std::int64_t(0), std::int64_t(1), std::int64_t(2),
                          std::int64_t(46341), std::int64_t(46342),
                          N / 4, N / 2, 3 * N / 4, N - 3, N - 2 })
    CHECK(first_failing_row_boundary(N, i) == -1);
}

// ---------------------------------------------------------------------------
// Metal kDecodePairMSL algorithm equivalence
// ---------------------------------------------------------------------------

TEST_CASE("kDecodePairMSL integer-isqrt algorithm matches SSOT decode_pair",
          "[decode_pair][metal]")
{
  // LIVE code path exercised: dtwc::detail::decode_pair — the single source of
  // truth compiled into this build and consumed by the host and CUDA
  // backends. The Metal backend uses a hand-transliterated copy of the SAME
  // algorithm (kDecodePairMSL, an MSL string in metal_dtw.mm); msl_isqrt_decode
  // above is a verbatim host copy of that string's body. This test compares the
  // two decoders. It proves the ALGORITHM matches; the MSL string itself is
  // compiled only by a Metal driver and stays runtime-unverified until a macOS
  // CI job exists (no Metal toolchain on this host).
  //
  // REGISTERED pass band (written BEFORE running, zero tolerance): for every
  // sampled k in [0, N*(N-1)/2), the MSL algorithm and decode_pair MUST return
  // identical (i, j), both must satisfy 0 <= i < j < N, and encode_pair must
  // round-trip to k. A single mismatch FAILS the test.
  //
  // N = 70000 makes num_pairs = 70000*69999/2 = 2,449,965,000 > 2^31 (INT32_MAX
  // = 2,147,483,647) — the exact regime where the retired int32 num_pairs / pid
  // plumbing (now widened to 64-bit `long` in the KVN and LB/compact kernels)
  // overflowed. int64 disc for N=70000 is a*a = 139999^2 = 19,599,720,001, well
  // within int64.
  auto agree = [](std::int64_t k, std::int64_t N) {
    std::int64_t mi = -1, mj = -1, si = -1, sj = -1;
    msl_isqrt_decode(k, N, mi, mj);
    dtwc::detail::decode_pair(k, N, si, sj);
    return mi == si && mj == sj && 0 <= mi && mi < mj && mj < N
        && encode_pair(mi, mj, N) == k;
  };

  for (std::int64_t N : { std::int64_t(8192), std::int64_t(50000),
                          std::int64_t(70000) }) {
    const std::int64_t num_pairs = N * (N - 1) / 2;

    // Coarse global sweep (~20000 samples per N, bounded regardless of N).
    const std::int64_t stride = std::max<std::int64_t>(1, num_pairs / 20000);
    std::int64_t mismatch = -1;
    for (std::int64_t k = 0; k < num_pairs; k += stride) {
      if (!agree(k, N)) { mismatch = k; break; }
    }
    CAPTURE(N, num_pairs, mismatch);
    CHECK(mismatch == -1);

    // Endpoints and the last 64 pairs (where an off-by-one in the isqrt seed or
    // the row-correction loops would surface first).
    CHECK(agree(0, N));                     // (0, 1)
    CHECK(agree(num_pairs - 1, N));         // last pair == (N-2, N-1)
    for (std::int64_t k = num_pairs - 64; k < num_pairs; ++k) CHECK(agree(k, N));

    // Every row boundary for sampled rows, including the int32-multiply overflow
    // point at i = 46341 and the final rows.
    for (std::int64_t i : { std::int64_t(0), std::int64_t(1), std::int64_t(46341),
                            N / 4, N / 2, 3 * N / 4, N - 3, N - 2 }) {
      if (i < 0 || i >= N - 1) continue;
      const std::int64_t row_start = encode_pair(i, i + 1, N);
      const std::int64_t row_len = N - i - 1;
      CHECK(agree(row_start, N));                    // (i, i+1)
      CHECK(agree(row_start + row_len - 1, N));       // (i, N-1) last pair of row i
      CHECK(agree(row_start + row_len / 2, N));       // interior
    }

    // Explicit last-pair identity under the MSL algorithm.
    std::int64_t li = -1, lj = -1;
    msl_isqrt_decode(num_pairs - 1, N, li, lj);
    CAPTURE(N, li, lj);
    CHECK(li == N - 2);
    CHECK(lj == N - 1);
  }
}

// =========================================================================
//  Degenerate N. The low clamp used to run BEFORE
//  the high clamp, so for N < 2 the high clamp `row = N - 2` re-introduced a
//  negative row after the low clamp had already removed it; the caller then
//  indexed a series array at -1. The clamps are now ordered high-then-low, and
//  the up-correction is bounded by `row + 1 < N` so the zero-width row of the
//  N == 1 case terminates instead of spinning forever.
// =========================================================================
TEST_CASE("decode_pair is total and non-negative for degenerate N",
          "[decode_pair][edge][regression]")
{
  SECTION("N = 2 is the smallest N with a pair")
  {
    REQUIRE(2 * (2 - 1) / 2 == 1);
    std::int64_t i = -1, j = -1;
    dtwc::detail::decode_pair(0, 2, i, j);
    CHECK(i == 0);
    CHECK(j == 1);
    CHECK(mpi_reference_decode(0, 2) == std::make_pair(i, j));
  }

  SECTION("N = 1 has no pairs; an out-of-contract k must still terminate "
          "with a non-negative row")
  {
    REQUIRE(1 * (1 - 1) / 2 == 0);
    std::int64_t i = -1, j = -1;
    dtwc::detail::decode_pair(0, 1, i, j); // hangs / returns i = -1 unfixed
    CHECK(i >= 0);
  }

  SECTION("N = 0 likewise cannot yield a negative row")
  {
    std::int64_t i = -1, j = -1;
    dtwc::detail::decode_pair(0, 0, i, j);
    CHECK(i >= 0);
  }
}
