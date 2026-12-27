#include "bposd.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "parallel.hpp"
#include "streams.hpp"

// AVX2 is used if the processor has it. GCC on Windows is left out: it does not align the stack for these vectors.
#if (defined(_M_X64) || defined(__x86_64__)) && !defined(__MINGW32__)
#define SCALER_AVX2
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define TARGET_AVX2
#else
#define TARGET_AVX2 __attribute__((target("avx2")))
#endif
#endif

namespace scaler {
namespace {

constexpr uint32_t kLanes = 16;    // shots that are decoded together
constexpr uint64_t kChunk = 1024;  // shots that a thread takes at a time
constexpr uint32_t kSummed = 16;   // the order of the columns comes from the last iterations, at most so many
constexpr int kMost = 32767;       // the largest reliability; in units of 1/64 this is a factor of e^512
constexpr int kPrior = 16383;      // the largest one of an error before any message: p = 1e-111
constexpr int64_t kNone = std::numeric_limits<int64_t>::max();
constexpr int kAgree = 3;  // so many starts must find the lightest solution

// One number for each lane. Masks are -1 or 0.
struct alignas(32) Row {
    int16_t v[kLanes];
};

bool has_avx2() {
#if !defined(SCALER_AVX2)
    return false;
#elif defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool saved = (r[2] >> 27 & 1) && (_xgetbv(0) & 6) == 6;  // the system keeps the registers
    __cpuidex(r, 7, 0);
    return saved && (r[1] >> 5 & 1);
#else
    return __builtin_cpu_supports("avx2");
#endif
}

}  // namespace

BpOsd::BpOsd(uint32_t detectors, uint32_t observables, const BitSets& errors, std::span<const double> probability,
             Options options)
    : detectors_(detectors), observables_(observables), columns_(static_cast<uint32_t>(errors.size())), options_(std::move(options)) {
    if (probability.size() != columns_) throw std::invalid_argument("every error needs a probability");
    if (options_.scale.empty() || std::ranges::count(options_.iterations, 0u))
        throw std::invalid_argument("at least one iteration and one start");
    if (options_.iterations.size() != options_.scale.size())
        throw std::invalid_argument("every start needs a number of iterations and a scale");
    for (const double a : options_.scale)
        if (!(a >= 0 && a <= 1)) throw std::invalid_argument("the scale of the messages must be between 0 and 1");
    if (options_.osd == Osd::kExhaustive && options_.order > 20)
        throw std::invalid_argument("the exhaustive search tries 2^order sets of errors: order must be at most 20");
    options_.avx2 = options_.avx2 && has_avx2();

    column_start_.push_back(0);
    flip_start_.push_back(0);
    check_start_.resize(detectors + size_t{1});
    first_start_.resize(detectors + size_t{1});
    uint32_t last = 0;  // the first detector of the error before
    for (uint32_t j = 0; j < columns_; j++) {
        for (uint64_t i = errors.start[j]; i < errors.start[j + 1]; i++) {
            const uint32_t b = errors.bits[i];
            if (b >= uint64_t{detectors} + observables || (i > errors.start[j] && b <= errors.bits[i - 1]))
                throw std::invalid_argument("the detectors and observables of an error must exist and be in ascending order");
            if (b < detectors) column_checks_.push_back(b), check_start_[b + 1]++;
            else flips_.push_back(b - detectors);
        }
        if (column_checks_.size() == column_start_.back()) throw std::invalid_argument("every error must flip a detector");
        const uint32_t first = column_checks_[column_start_.back()];
        if (first < last) throw std::invalid_argument("the errors must be sorted by their first detector");
        first_start_[(last = first) + 1]++;
        column_start_.push_back(static_cast<uint32_t>(column_checks_.size()));
        flip_start_.push_back(static_cast<uint32_t>(flips_.size()));
        const double p = probability[j];
        if (!(p > 0 && p <= 0.5)) throw std::invalid_argument("every probability must be positive and at most 1/2");
        const double w = std::log1p(-p) - std::log(p);  // the quotient (1 - p) / p may be too large for a double
        const int prior = static_cast<int>(std::min<long>(kPrior, std::lround(w * 64)));
        prior_.push_back(static_cast<int16_t>(prior));
        limit_.push_back(static_cast<int16_t>((kMost - prior) / static_cast<int>(column_start_[j + 1] - column_start_[j])));
        weight_.push_back(static_cast<int32_t>(std::lround(w * 0x1p20)));
    }
    if (detectors) widest_ = *std::max_element(check_start_.begin(), check_start_.end());
    checks_with_columns_ = static_cast<uint32_t>(std::ranges::count_if(check_start_, [](uint32_t n) { return n > 0; }));
    std::partial_sum(check_start_.begin(), check_start_.end(), check_start_.begin());
    std::partial_sum(first_start_.begin(), first_start_.end(), first_start_.begin());
    check_columns_.resize(column_checks_.size());
    std::vector<uint32_t> at = check_start_;
    for (uint32_t j = 0; j < columns_; j++)
        for (uint32_t i = column_start_[j]; i < column_start_[j + 1]; i++) check_columns_[at[column_checks_[i]]++] = j;

    // The first start takes the checks as they come, each other one takes them in a random order of its own.
    for (uint64_t s = 0; s < options_.scale.size(); s++) {
        std::vector<uint32_t> order(detectors);
        std::iota(order.begin(), order.end(), 0);
        const auto random = [&](uint32_t c) { return mix((s << 32 | c) + 0x9e3779b97f4a7c15); };
        if (s) std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return random(a) < random(b); });
        order_.push_back(std::move(order));
    }
}

// Belief propagation (min-sum) for 16 syndromes, one in each lane.
struct BpOsd::Lanes {
    const BpOsd& d;
    std::vector<Row> posterior, sum;  // of a column: the log-likelihood ratio, and its sum over the last iterations
    std::vector<Row> syndrome;        // of a check: -1 if it fired
    std::vector<Row> message;         // from a check to each of its columns
    std::vector<Row> others;          // for the check at hand: the posteriors of its columns without its own messages
    std::vector<Row> next;            // the new posteriors, if all checks send their messages at once

    explicit Lanes(const BpOsd& d)
        : d(d), posterior(d.columns_), sum(d.columns_), syndrome(d.detectors_), message(d.check_columns_.size()), others(d.widest_),
          next(d.options_.parallel ? d.columns_ : 0) {}

    // Prepares the lanes in `fresh` for new syndromes, which are zero at first.
    void clear(const Row& fresh) {
        for (uint32_t j = 0; j < d.columns_; j++)
            for (uint32_t l = 0; l < kLanes; l++) posterior[j].v[l] = fresh.v[l] ? d.prior_[j] : posterior[j].v[l];
        for (Row& s : syndrome)
            for (uint32_t l = 0; l < kLanes; l++) s.v[l] &= ~fresh.v[l];
    }

    // One iteration, check by check: each check takes its old messages out of the posteriors and adds new ones. The message to a
    // column has the smallest reliability among the other columns, times scale / 2^15, and the sign that explains the check if
    // the other columns are as they look. In fresh lanes there are no old messages. If all checks send at once, they all see the old
    // posteriors, and the new ones are the prior plus all new messages.
    //
    // No message to a column is larger than its limit, so that the prior and all its messages together never exceed kMost. Without this
    // rule the posterior would be cut off, and to take an old message out of it would leave something wrong: beliefs that grow from one
    // iteration to the next then turn into nonsense.
    void sweep(const std::vector<uint32_t>& order, const Row& scale, const Row& fresh) {
        const bool parallel = d.options_.parallel;
        for (uint32_t j = 0; j < next.size(); j++) std::ranges::fill(next[j].v, d.prior_[j]);
        for (const uint32_t c : order) {
            const uint32_t begin = d.check_start_[c], n = d.check_start_[c + 1] - begin;
            const uint32_t* column = d.check_columns_.data() + begin;
            int16_t least[kLanes], second[kLanes], sign[kLanes];
            for (uint32_t l = 0; l < kLanes; l++) least[l] = second[l] = kMost, sign[l] = syndrome[c].v[l];
            for (uint32_t e = 0; e < n; e++) {
                const int16_t *old = message[begin + e].v, *p = posterior[column[e]].v;
                int16_t* x = others[e].v;
                for (uint32_t l = 0; l < kLanes; l++) {
                    x[l] = static_cast<int16_t>(p[l] - (old[l] & ~fresh.v[l]));
                    const int16_t u = static_cast<int16_t>(std::abs(x[l]));
                    sign[l] ^= x[l];
                    second[l] = std::min(second[l], std::max(least[l], u));
                    least[l] = std::min(least[l], u);
                }
            }
            for (uint32_t e = 0; e < n; e++) {
                int16_t *r = message[begin + e].v, *p = (parallel ? next : posterior)[column[e]].v;
                const int16_t* x = others[e].v;
                const int limit = d.limit_[column[e]];
                for (uint32_t l = 0; l < kLanes; l++) {
                    const int m = std::abs(x[l]) == least[l] ? second[l] : least[l];
                    const int size = std::min(m * static_cast<uint16_t>(scale.v[l]) >> 15, limit);
                    r[l] = static_cast<int16_t>((x[l] ^ sign[l]) < 0 ? -size : size);
                    p[l] = static_cast<int16_t>((parallel ? p[l] : x[l]) + r[l]);
                }
            }
        }
        if (parallel) posterior.swap(next);
    }

    // The lanes among `active` in which the columns with a negative posterior do not explain the syndrome.
    uint32_t unexplained(uint32_t active) const {
        uint32_t bad = 0;
        for (uint32_t c = 0; c < d.detectors_ && (bad & active) != active; c++) {
            Row x = syndrome[c];
            for (uint32_t e = d.check_start_[c]; e < d.check_start_[c + 1]; e++)
                for (uint32_t l = 0; l < kLanes; l++) x.v[l] ^= posterior[d.check_columns_[e]].v[l];
            bad |= signs(x);
        }
        return bad & active;
    }

    // Calls found(column, lanes) for every column with a negative posterior in some of `lanes`.
    template <class F>
    void negative(uint32_t lanes, const F& found) const {
        for (uint32_t j = 0; j < d.columns_; j++)
            if (const uint32_t on = signs(posterior[j]) & lanes) found(j, on);
    }

    // Adds the posteriors / 16 to the sums, which start anew in the lanes in `first`.
    void add_up(const Row& first) {
        for (uint32_t j = 0; j < d.columns_; j++)
            for (uint32_t l = 0; l < kLanes; l++)
                sum[j].v[l] = static_cast<int16_t>((sum[j].v[l] & ~first.v[l]) + (posterior[j].v[l] >> 4));
    }

    // The number of keys up to `high`, which is less than 32767. The keys are followed by 32767, up to a multiple of 16.
    static size_t count(const int16_t* key, size_t n, int high) {
        size_t found = 0;
        for (size_t j = 0; j < n; j++) found += key[j] <= high;
        return found;
    }

    // Writes (key + 2^15) << 32 | column for the columns with low <= key <= high, and returns how many there are.
    static size_t pick(const int16_t* key, size_t n, int low, int high, uint64_t* to) {
        size_t found = 0;
        for (size_t j = 0; j < n; j++) {
            to[found] = uint64_t(key[j] + 32768) << 32 | j;
            found += (key[j] >= low) & (key[j] <= high);
        }
        return found;
    }

    // Bit l: lane l is negative.
    static uint32_t signs(const Row& x) {
        uint32_t bits = 0;
        for (uint32_t l = 0; l < kLanes; l++) bits |= uint32_t{x.v[l] < 0} << l;
        return bits;
    }
};

#ifdef SCALER_AVX2
// The same functions with AVX2. They give the same numbers.
struct BpOsd::LanesAvx2 : Lanes {
    using Lanes::Lanes;
    static __m256i TARGET_AVX2 load(const Row& r) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(r.v)); }
    static void TARGET_AVX2 store(Row& r, __m256i x) { _mm256_store_si256(reinterpret_cast<__m256i*>(r.v), x); }

    void TARGET_AVX2 clear(const Row& fresh) {
        const __m256i f = load(fresh);
        for (uint32_t j = 0; j < d.columns_; j++)
            store(posterior[j], _mm256_blendv_epi8(load(posterior[j]), _mm256_set1_epi16(d.prior_[j]), f));
        for (Row& s : syndrome) store(s, _mm256_andnot_si256(f, load(s)));
    }

    void TARGET_AVX2 sweep(const std::vector<uint32_t>& order, const Row& scale, const Row& fresh) {
        const __m256i one = _mm256_set1_epi16(1), a = load(scale), f = load(fresh);
        const bool parallel = d.options_.parallel;
        for (uint32_t j = 0; j < next.size(); j++) store(next[j], _mm256_set1_epi16(d.prior_[j]));
        Row *q = others.data(), *p = posterior.data(), *to = parallel ? next.data() : p;
        for (const uint32_t c : order) {
            const uint32_t begin = d.check_start_[c], n = d.check_start_[c + 1] - begin;
            const uint32_t* column = d.check_columns_.data() + begin;
            Row* m = message.data() + begin;
            __m256i least = _mm256_set1_epi16(kMost), second = least, sign = load(syndrome[c]);
            for (uint32_t e = 0; e < n; e++) {
                const __m256i x = _mm256_sub_epi16(load(p[column[e]]), _mm256_andnot_si256(f, load(m[e])));
                const __m256i u = _mm256_abs_epi16(x);
                store(q[e], x);
                sign = _mm256_xor_si256(sign, x);
                second = _mm256_min_epi16(second, _mm256_max_epi16(least, u));
                least = _mm256_min_epi16(least, u);
            }
            // The two possible sizes of a message, 2 m * scale / 2^16, the second one as a difference to the first.
            const __m256i size = _mm256_mulhi_epu16(_mm256_add_epi16(least, least), a);
            const __m256i change = _mm256_xor_si256(size, _mm256_mulhi_epu16(_mm256_add_epi16(second, second), a));
            for (uint32_t e = 0; e < n; e++) {
                const __m256i x = load(q[e]), own = _mm256_cmpeq_epi16(_mm256_abs_epi16(x), least);
                const __m256i most = _mm256_min_epi16(_mm256_xor_si256(size, _mm256_and_si256(change, own)), _mm256_set1_epi16(d.limit_[column[e]]));
                const __m256i r = _mm256_sign_epi16(most, _mm256_or_si256(_mm256_xor_si256(x, sign), one));
                store(m[e], r);
                store(to[column[e]], _mm256_add_epi16(parallel ? load(to[column[e]]) : x, r));
            }
        }
        if (parallel) posterior.swap(next);
    }

    uint32_t TARGET_AVX2 unexplained(uint32_t active) const {
        uint32_t bad = 0;
        for (uint32_t c = 0; c < d.detectors_ && (bad & active) != active; c++) {
            __m256i x = load(syndrome[c]);
            for (uint32_t e = d.check_start_[c]; e < d.check_start_[c + 1]; e++)
                x = _mm256_xor_si256(x, load(posterior[d.check_columns_[e]]));
            bad |= signs(x);
        }
        return bad & active;
    }

    template <class F>
    void TARGET_AVX2 negative(uint32_t lanes, const F& found) const {
        for (uint32_t j = 0; j < d.columns_; j++)
            if (const uint32_t on = signs(load(posterior[j])) & lanes) found(j, on);
    }

    void TARGET_AVX2 add_up(const Row& first) {
        const __m256i f = load(first);
        for (uint32_t j = 0; j < d.columns_; j++)
            store(sum[j], _mm256_add_epi16(_mm256_andnot_si256(f, load(sum[j])), _mm256_srai_epi16(load(posterior[j]), 4)));
    }

    static size_t TARGET_AVX2 count(const int16_t* key, size_t n, int high) {
        const __m256i b = _mm256_set1_epi16(static_cast<int16_t>(high)), one = _mm256_set1_epi16(1);
        __m256i found = _mm256_setzero_si256();
        for (size_t j = 0; j < n; j += kLanes) {
            const __m256i above = _mm256_cmpgt_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(key + j)), b);
            found = _mm256_add_epi32(found, _mm256_madd_epi16(_mm256_add_epi16(above, one), one));
        }
        alignas(32) uint32_t each[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(each), found);
        return std::accumulate(each, each + 8, size_t{0});
    }

    static size_t TARGET_AVX2 pick(const int16_t* key, size_t n, int low, int high, uint64_t* to) {
        const __m256i a = _mm256_set1_epi16(static_cast<int16_t>(low)), b = _mm256_set1_epi16(static_cast<int16_t>(high));
        size_t found = 0;
        for (size_t j = 0; j < n; j += kLanes) {
            const __m256i k = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(key + j));
            uint32_t on = ~signs(_mm256_or_si256(_mm256_cmpgt_epi16(a, k), _mm256_cmpgt_epi16(k, b))) & (n - j < kLanes ? (1u << (n - j)) - 1 : 0xffff);
            for (; on; on &= on - 1) {
                const size_t i = j + std::countr_zero(on);
                to[found++] = uint64_t(key[i] + 32768) << 32 | i;
            }
        }
        return found;
    }

    static uint32_t TARGET_AVX2 signs(__m256i x) {
        const __m128i bytes = _mm_packs_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
        return static_cast<uint32_t>(_mm_movemask_epi8(bytes));
    }
};
#endif

// The columns in ascending order of their sums in one lane, equal ones by number. They are sorted in blocks, because few of them
// are needed as a rule.
template <class L>
class Ascending {
  public:
    // `size`: how many columns the first block should have. This only decides how long it takes.
    void start(const std::vector<Row>& sum, uint32_t lane, size_t size) {
        n_ = sum.size();
        key_.assign((n_ + kLanes - 1) / kLanes * kLanes, 32767);
        block_.resize(key_.size());
        for (size_t j = 0; j < n_; j++) key_[j] = sum[j].v[lane];
        at_ = end_ = given_ = 0;
        low_ = -32768;
        size_ = size;
    }
    // The next column, or -1 if there is none.
    int64_t next() {
        if (at_ == end_ && !sort_block()) return -1;
        return static_cast<uint32_t>(block_[at_++]);
    }

  private:
    // The next block has all columns with a sum from low_ to `high`, which are at least size_ columns, unless fewer are left, and at
    // most twice as many, unless too many sums are equal.
    bool sort_block() {
        if (given_ == n_) return false;
        int high = 32767;
        for (int low = low_; low < high;) {
            const int middle = (low + high) >> 1;
            const size_t found = L::count(key_.data(), n_, middle) - given_;
            if (found < size_) {
                low = middle + 1;
            } else {
                high = middle;
                if (found <= 2 * size_) break;
            }
        }
        at_ = 0;
        end_ = L::pick(key_.data(), n_, low_, high, block_.data());
        std::sort(block_.begin(), block_.begin() + static_cast<std::ptrdiff_t>(end_));
        given_ += end_;
        low_ = high + 1;
        size_ *= 2;
        return true;
    }

    std::vector<int16_t> key_;     // the sums
    std::vector<uint64_t> block_;  // (sum + 2^15) << 32 | column
    size_t n_ = 0, at_ = 0, end_ = 0, given_ = 0, size_ = 0;
    int low_ = 0;
};

// Ordered statistics decoding of one syndrome. The columns are taken in ascending order of their sums until the syndrome is a
// combination of them, and options_.further pivots more. A column that is no combination of earlier ones is a "pivot", and the
// syndrome is a combination of the pivots in one way only. This solution is then improved: every other column that is a combination of pivots is a "candidate",
// which can be flipped together with the pivots in its combination.
template <class L>
struct BpOsd::Search {
    const BpOsd& d;
    std::vector<uint32_t> solution;  // the columns of the last result

    explicit Search(const BpOsd& d) : d(d), row(d.detectors_, kNoRow), open_part(d.detectors_, kOutside), is_pivot(d.columns_) { widen(4); }

    // The order of the columns comes from one lane of the sums. Returns false if the syndrome is no combination of all columns.
    bool run(const uint8_t* det, const std::vector<Row>& sum, uint32_t lane) {
        if (!eliminate(det, sum, lane)) return false;
        find_candidates();
        if (d.options_.osd != Osd::kSearch) arrange(sum, lane);
        improve();
        solution.clear();
        for (uint32_t r = 0; r < pivot.size(); r++)
            if (fired[r / 64] >> (r % 64) & 1) solution.push_back(pivot[r]);
        for (uint32_t c = 0; c < candidate.size(); c++)
            if (flipped[c]) solution.push_back(candidate[c]);
        return true;
    }

  private:
    static constexpr uint32_t kNoRow = ~0u, kOpen = ~0u;
    static constexpr uint64_t kOutside = uint64_t{1} << 63;

    // The checks get rows in the order in which they occur. T is a matrix over the rows: T * (pivot of row r) = unit vector r, and
    // a combination of pivots is 0 in the rows without a pivot, the "open" ones. Column k of T starts at t[k * words]. The open
    // rows are needed as rows, too: row r starts at u[r * words].
    std::vector<uint32_t> row;           // of a check, or kNoRow
    std::vector<uint32_t> check, pivot;  // of a row; the pivot of an open row is kOpen
    uint32_t words = 0;                  // T has room for 64 * words rows
    std::vector<uint64_t> t, u, open;
    std::vector<uint64_t> fired, x;      // T * syndrome, T * column
    std::vector<uint64_t> open_part;     // of the column of T for a check: a sum of its words in the open rows, or kOutside
    std::vector<char> is_pivot;          // of a column
    Ascending<L> columns;

    // Candidate c is a column with a combination of pivots, in the words from combination[c * used()] on. In sparse form: the rows
    // of each candidate, and the candidates of each row.
    std::vector<uint32_t> candidate, best;
    std::vector<uint64_t> combination;
    std::vector<uint32_t> row_start, rows, user_start, users;
    std::vector<char> flipped;
    std::vector<int64_t> gain, cost;     // what the flip of a candidate, or of the pivot of a row, adds to the weight

    // Words are counted in blocks of four, which makes the short loops over them fast.
    uint32_t used() const { return static_cast<uint32_t>(check.size() + 255) / 256 * 4; }
    std::span<const uint32_t> checks(uint32_t j) const {
        return {d.column_checks_.data() + d.column_start_[j], d.column_checks_.data() + d.column_start_[j + 1]};
    }
    static void add_to(uint64_t* a, const uint64_t* b, size_t n) {
        for (size_t w = 0; w < n; w += 4) a[w] ^= b[w], a[w + 1] ^= b[w + 1], a[w + 2] ^= b[w + 2], a[w + 3] ^= b[w + 3];
    }
    // Calls f for every bit that is set.
    template <class F>
    static void each_bit(const uint64_t* a, size_t n, const F& f) {
        for (size_t w = 0; w < n; w++)
            for (uint64_t y = a[w]; y; y &= y - 1) f(static_cast<uint32_t>(64 * w + std::countr_zero(y)));
    }

    void widen(uint32_t wide) {
        for (auto* m : {&t, &u}) {
            std::vector<uint64_t> wider(size_t{64} * wide * wide);
            for (size_t k = 0; k < size_t{64} * words; k++) std::copy_n(&(*m)[k * words], words, &wider[k * wide]);
            *m = std::move(wider);
        }
        words = wide;
        for (auto* v : {&open, &fired, &x}) v->resize(wide);
    }

    // out = T * column j, whose checks all have rows.
    void transform(uint32_t j, uint64_t* out) const {
        std::fill_n(out, used(), 0);
        for (const uint32_t c : checks(j)) add_to(out, &t[size_t{row[c]} * words], used());
    }

    bool eliminate(const uint8_t* det, const std::vector<Row>& sum, uint32_t lane) {
        for (uint32_t r = 0; r < check.size(); r++) {  // forget the last syndrome
            row[check[r]] = kNoRow;
            open_part[check[r]] = kOutside;
            if (pivot[r] != kOpen) is_pivot[pivot[r]] = 0;
        }
        check.clear();
        pivot.clear();
        std::fill(open.begin(), open.end(), 0);
        std::fill(fired.begin(), fired.end(), 0);
        uint32_t waiting = 0;  // fired checks without a row
        for (uint32_t b = 0; b < (d.detectors_ + 7) / 8; b++) waiting += std::popcount(det[b]);
        if (d.columns_ == 0) return waiting == 0;
        columns.start(sum, lane, waiting + 16);  // as many columns as fired checks are enough as a rule
        for (uint32_t further = 0;;) {
            uint64_t left = waiting, any = check.size() < d.checks_with_columns_;
            for (uint32_t w = 0; w < used(); w++) left |= fired[w] & open[w], any |= open[w];
            if (left == 0 && (any == 0 || further == d.options_.further)) return true;
            const int64_t j = columns.next();
            if (j < 0) return left == 0;
            if (add(static_cast<uint32_t>(j), det, waiting) && left == 0) further++;
        }
    }

    // Returns whether the column is a pivot.
    bool add(uint32_t j, const uint8_t* det, uint32_t& waiting) {
        for (const uint32_t c : checks(j)) {
            if (row[c] != kNoRow) continue;
            const uint32_t r = row[c] = static_cast<uint32_t>(check.size());
            if (r == 64 * words) widen(2 * words);
            const uint64_t bit = uint64_t{1} << (r % 64);
            for (auto* m : {&t, &u}) {
                std::fill_n(&(*m)[size_t{r} * words], words, 0);
                (*m)[size_t{r} * words + r / 64] = bit;
            }
            open[r / 64] |= bit;
            if (det[c / 8] >> (c % 8) & 1) fired[r / 64] |= bit, waiting--;
            check.push_back(c);
            pivot.push_back(kOpen);
        }
        transform(j, x.data());
        const uint32_t n = used();
        uint32_t last = n;
        while (last > 0 && (x[last - 1] & open[last - 1]) == 0) last--;
        if (last == 0) return false;  // a combination of pivots
        // Column j is the pivot of the last open row p in x, because young rows are the emptiest. Row p is added to all other rows in x.
        const uint32_t p = 64 * last - 1 - static_cast<uint32_t>(std::countl_zero(x[last - 1] & open[last - 1]));
        const uint64_t bit = uint64_t{1} << (p % 64);
        x[p / 64] ^= bit;
        open[p / 64] ^= bit;
        if (fired[p / 64] & bit) add_to(fired.data(), x.data(), n);
        const uint64_t* added = &u[size_t{p} * words];
        each_bit(added, n, [&](uint32_t k) { add_to(&t[size_t{k} * words], x.data(), n); });
        for (uint32_t w = 0; w < last; w++) {
            const uint64_t y = x[w] & open[w];
            each_bit(&y, 1, [&](uint32_t r) { add_to(&u[(size_t{64} * w + r) * words], added, n); });
        }
        pivot[p] = j;
        is_pivot[j] = 1;
        return true;
    }

    void find_candidates() {
        const size_t n = used();
        for (uint32_t r = 0; r < check.size(); r++) {
            uint64_t sum = 0;
            for (size_t w = 0; w < n; w++) sum ^= std::rotl(t[size_t{r} * words + w] & open[w], static_cast<int>(7 * w % 64));
            open_part[check[r]] = sum & ~kOutside;
        }
        candidate.clear();
        combination.clear();
        for (uint32_t c = 0; c < d.detectors_; c++) {
            if (row[c] == kNoRow) continue;
            for (uint32_t j = d.first_start_[c]; j < d.first_start_[c + 1]; j++) {
                uint64_t sum = 0, any = 0;
                for (const uint32_t e : checks(j)) sum ^= open_part[e], any |= open_part[e];
                if (sum | (any & kOutside) || is_pivot[j]) continue;
                const size_t from = combination.size();
                combination.resize(from + n);
                transform(j, &combination[from]);
                uint64_t outside = 0;  // the sums of the words can agree by chance
                for (size_t w = 0; w < n; w++) outside |= combination[from + w] & open[w];
                if (outside) combination.resize(from);
                else candidate.push_back(j);
            }
        }
    }

    // Puts the candidates in the order of the beliefs.
    void arrange(const std::vector<Row>& sum, uint32_t lane) {
        const size_t n = candidate.size(), width = used();
        best.resize(n);
        std::iota(best.begin(), best.end(), 0);
        std::ranges::sort(best, {}, [&](uint32_t c) { return std::pair(sum[candidate[c]].v[lane], candidate[c]); });
        const std::vector<uint32_t> columns_before = candidate;
        const std::vector<uint64_t> before = combination;
        for (size_t c = 0; c < n; c++) {
            candidate[c] = columns_before[best[c]];
            std::copy_n(&before[best[c] * width], width, &combination[c * width]);
        }
    }

    // Makes the solution lighter, see `Osd`.
    void improve() {
        const uint32_t n = static_cast<uint32_t>(candidate.size());
        const size_t width = used();
        cost.assign(pivot.size(), 0);
        for (uint32_t r = 0; r < pivot.size(); r++)
            if (pivot[r] != kOpen) cost[r] = fired[r / 64] >> (r % 64) & 1 ? -d.weight_[pivot[r]] : d.weight_[pivot[r]];
        flipped.assign(n, 0);
        gain.resize(n);
        rows.clear();
        row_start.assign(1, 0);
        user_start.assign(pivot.size() + 1, 0);
        for (uint32_t c = 0; c < n; c++) {
            int64_t g = d.weight_[candidate[c]];
            each_bit(&combination[c * width], width, [&](uint32_t r) {
                g += cost[r];
                user_start[r]++;
                rows.push_back(r);
            });
            gain[c] = g;
            row_start.push_back(static_cast<uint32_t>(rows.size()));
        }
        std::partial_sum(user_start.begin(), user_start.end(), user_start.begin());
        users.resize(rows.size());
        for (uint32_t c = n; c-- > 0;)
            for (uint32_t i = row_start[c]; i < row_start[c + 1]; i++) users[--user_start[rows[i]]] = c;

        const auto flip = [&](uint32_t f) {
            const int64_t g = gain[f];
            for (uint32_t i = row_start[f]; i < row_start[f + 1]; i++) {
                const uint32_t r = rows[i];
                cost[r] = -cost[r];
                for (uint32_t k = user_start[r]; k < user_start[r + 1]; k++) gain[users[k]] += 2 * cost[r];
            }
            gain[f] = -g;
            flipped[f] ^= 1;
            add_to(fired.data(), &combination[f * width], width);
        };
        const auto flip_both = [&](uint32_t a, uint32_t b) {  // the gain: pivots in both combinations stay as they are
            int64_t g = gain[a] + gain[b];
            for (size_t w = 0; w < width; w++)
                for (uint64_t y = combination[a * width + w] & combination[b * width + w]; y; y &= y - 1)
                    g -= 2 * cost[64 * w + std::countr_zero(y)];
            return g;
        };
        const auto better = [&](uint32_t a, uint32_t b) { return gain[a] != gain[b] ? gain[a] < gain[b] : a < b; };
        const uint32_t few = std::min(n, d.options_.order);
        if (d.options_.osd == Osd::kExhaustive) return try_all(few, flip);
        const bool once = d.options_.osd == Osd::kCombinations;
        best.resize(n);
        std::iota(best.begin(), best.end(), 0);
        while (n) {
            uint32_t a = 0, b = n;
            for (uint32_t c = 1; c < n; c++)
                if (gain[c] < gain[a]) a = c;
            int64_t least = std::min<int64_t>(gain[a], 0);
            if (least == 0 || once) {
                if (!once) {
                    std::iota(best.begin(), best.end(), 0);
                    std::partial_sort(best.begin(), best.begin() + few, best.end(), better);
                }
                for (uint32_t i = 1; i < few; i++)
                    for (uint32_t k = 0; k < i; k++)
                        if (const int64_t g = flip_both(best[k], best[i]); g < least) least = g, a = best[k], b = best[i];
            }
            if (least == 0) return;
            flip(a);
            if (b < n) flip(b);
            if (once) return;
        }
    }

    // All sets of the first `few` candidates, each with one flip more or less than the one before.
    template <class F>
    void try_all(uint32_t few, const F& flip) {
        uint32_t set = 0, lightest = 0;
        int64_t sum = 0, least = 0;
        for (uint32_t k = 1; k < 1u << few; k++) {
            const auto c = static_cast<uint32_t>(std::countr_zero(k));
            sum += gain[c];
            flip(c);
            set ^= 1u << c;
            if (sum < least) least = sum, lightest = set;
        }
        for (uint32_t left = set ^ lightest; left; left &= left - 1) flip(static_cast<uint32_t>(std::countr_zero(left)));
    }
};

// What one thread needs to decode chunks of shots.
template <class L>
struct BpOsd::Worker {
    const BpOsd& d;
    L bp;
    Search<L> osd;
    std::vector<int64_t> weight;          // of the best solution of each shot
    std::vector<uint8_t> agreed;          // how many starts have found one like it
    std::vector<uint8_t> flipped;         // the observables of the solution at hand
    std::vector<uint32_t> todo, next;     // the shots for this start, and for the next one
    std::vector<uint32_t> found[kLanes];  // the solution in a lane

    explicit Worker(const BpOsd& d) : d(d), bp(d), osd(d), flipped((d.observables_ + 7) / 8) {}

    // Returns the first shot that no errors explain, or `shots`.
    //
    // Ordered statistics decoding gets the sums of the last posteriors, which oscillate, or only the last ones if all checks send
    // their messages at once: this is what others do, and the reason for this schedule is to repeat their numbers.
    //
    // All shots go through the first start. If belief propagation finds a solution there, it counts. The other shots go through
    // further starts until kAgree of them have found the lightest solution, or one that is as light and flips the same
    // observables. (The weight alone says little if many errors are equally likely.) A lane that is done takes the next shot.
    uint64_t run(const uint8_t* det, uint8_t* obs, uint64_t shots) {
        const size_t det_bytes = (d.detectors_ + 7) / 8, obs_bytes = (d.observables_ + 7) / 8;
        uint64_t failed = shots;
        std::fill_n(obs, shots * obs_bytes, uint8_t{0});
        weight.assign(shots, kNone);
        agreed.assign(shots, 0);
        todo.clear();
        for (uint32_t i = 0; i < shots; i++)
            if (std::any_of(det + i * det_bytes, det + (i + 1) * det_bytes, [](uint8_t b) { return b != 0; })) todo.push_back(i);
            else weight[i] = 0;

        // Keeps the solution of shot i if it is the lightest one so far. Returns whether the shot needs another start.
        const auto record = [&](uint32_t i, const std::vector<uint32_t>& columns) {
            int64_t w = 0;
            for (const uint32_t j : columns) w += d.weight_[j];
            if (w > weight[i]) return true;
            std::ranges::fill(flipped, uint8_t{0});
            for (const uint32_t j : columns)
                for (uint32_t e = d.flip_start_[j]; e < d.flip_start_[j + 1]; e++) flipped[d.flips_[e] / 8] ^= 1 << (d.flips_[e] % 8);
            const std::span<uint8_t> best(obs + i * obs_bytes, obs_bytes);
            if (w < weight[i]) {
                weight[i] = w;
                agreed[i] = 0;
                std::ranges::copy(flipped, best.begin());
            }
            return !std::ranges::equal(flipped, best) || ++agreed[i] < kAgree;
        };

        for (uint32_t start = 0; start < d.order_.size() && !todo.empty(); start++) {
            const uint32_t last = d.options_.iterations[start], summed = last > kSummed ? last - kSummed + 1 : 1;
            next.clear();
            size_t at = 0;
            uint32_t active = 0, shot[kLanes], step[kLanes] = {};
            while (at < todo.size() || active) {
                Row fresh{}, first{}, scale{};
                const uint32_t old = active;
                for (uint32_t l = 0; l < kLanes && at < todo.size(); l++)
                    if (!(active >> l & 1)) shot[l] = todo[at++], step[l] = 0, fresh.v[l] = -1, active |= 1u << l;
                if (active != old) bp.clear(fresh);
                for (uint32_t lanes = active & ~old; lanes; lanes &= lanes - 1) {
                    const uint32_t l = std::countr_zero(lanes);
                    for (uint32_t b = 0; b < det_bytes; b++)
                        for (uint8_t u = det[shot[l] * det_bytes + b]; u; u &= u - 1) bp.syndrome[8 * b + std::countr_zero(u)].v[l] = -1;
                }
                bool sum = false;
                for (uint32_t l = 0; l < kLanes; l++) {
                    step[l]++;
                    const double a = d.options_.scale[start] > 0 ? d.options_.scale[start] : 1 - std::ldexp(1.0, -static_cast<int>(std::min(step[l], 60u)));
                    scale.v[l] = static_cast<int16_t>(static_cast<uint16_t>(std::lround(a * 32768)));
                    first.v[l] = step[l] == summed ? -1 : 0;
                    sum |= step[l] >= summed;
                }
                bp.sweep(d.order_[start], scale, fresh);
                if (sum && !d.options_.parallel) bp.add_up(first);
                const uint32_t bad = bp.unexplained(active), good = active & ~bad;
                if (good)
                    bp.negative(good, [&](uint32_t j, uint32_t lanes) {
                        for (; lanes; lanes &= lanes - 1) found[std::countr_zero(lanes)].push_back(j);
                    });
                active = bad;
                for (uint32_t l = 0; l < kLanes; l++) {
                    if (good >> l & 1) {
                        if (record(shot[l], found[l]) && start > 0) next.push_back(shot[l]);
                        found[l].clear();
                    } else if ((bad >> l & 1) && step[l] == last) {
                        active ^= 1u << l;
                        if (d.options_.osd == Osd::kNone) next.push_back(shot[l]);
                        else if (!osd.run(det + shot[l] * det_bytes, d.options_.parallel ? bp.posterior : bp.sum, l)) failed = std::min<uint64_t>(failed, shot[l]);
                        else if (record(shot[l], osd.solution)) next.push_back(shot[l]);
                    }
                }
            }
            std::swap(todo, next);
        }
        if (d.options_.osd == Osd::kNone)
            for (uint32_t i = 0; i < shots && failed == shots; i++)
                if (weight[i] == kNone) failed = i;
        return failed;
    }
};

template <class L>
void BpOsd::run(const uint8_t* det, uint8_t* obs, uint64_t shots, unsigned threads, int64_t* weight) const {
    const size_t det_bytes = (detectors_ + 7) / 8, obs_bytes = (observables_ + 7) / 8;
    std::atomic<uint64_t> failed{shots};  // the first one, so that the message does not depend on the threads
    const auto chunk = [&](Worker<L>& worker, uint64_t i) {
        const uint64_t begin = i * kChunk, n = std::min(kChunk, shots - begin);
        const uint64_t bad = worker.run(det + begin * det_bytes, obs + begin * obs_bytes, n);
        if (weight) std::ranges::transform(worker.weight, weight + begin, [](int64_t w) { return w == kNone ? -1 : w; });
        if (bad == n) return;
        for (uint64_t old = failed; begin + bad < old && !failed.compare_exchange_weak(old, begin + bad);) {
        }
    };
    parallel_for((shots + kChunk - 1) / kChunk, threads, [&] { return Worker<L>(*this); }, chunk);
    if (failed < shots && !weight)
        throw std::invalid_argument((options_.osd == Osd::kNone ? "belief propagation finds no errors that explain the detectors of shot "
                                                                : "no errors of the model explain the detectors of shot ") +
                                    std::to_string(failed));
}

void BpOsd::decode(const uint8_t* det, uint8_t* obs, uint64_t shots, unsigned threads, int64_t* weight) const {
    const size_t det_bytes = (detectors_ + 7) / 8;
    if (detectors_ % 8)
        for (uint64_t i = 0; i < shots; i++)
            if (det[(i + 1) * det_bytes - 1] >> (detectors_ % 8))
                throw std::invalid_argument("shot " + std::to_string(i) + " has bits after the last detector");
#ifdef SCALER_AVX2
    if (options_.avx2) return run<LanesAvx2>(det, obs, shots, threads, weight);
#endif
    run<Lanes>(det, obs, shots, threads, weight);
}

}  // namespace scaler
