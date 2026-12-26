#include "walks.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "parallel.hpp"
#include "streams.hpp"

#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define SCALER_SSE2
#endif

namespace scaler {
namespace {

constexpr auto kWalks = static_cast<Stream>(64);  // a kind of random stream of its own
constexpr int32_t kNoWalk = -20000;               // steps; no way has more than kNone / 8
constexpr int32_t kLane = 32;                     // so many entries of a row are added up at a time
constexpr size_t kCache = 1 << 16;                // numbers that a processor has at hand

uint64_t next_word(uint64_t* s) {  // xoshiro256++
    const uint64_t result = std::rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = std::rotl(s[3], 45);
    return result;
}

double uniform(uint64_t* s) { return static_cast<double>(next_word(s) >> 11) * 0x1p-53; }

// 2^e, or 0 if it is too small
double power_of_two(int32_t e) { return e < -1022 ? 0.0 : std::bit_cast<double>(static_cast<uint64_t>(e + 1023) << 52); }
float part_of_one(int32_t e) { return e < -126 ? 0.0f : std::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23); }  // for e <= 0

// A processor needs a hundred times as long for numbers below 1e-38, and here they do not matter: no chain with so small a
// part of a sum is ever drawn. While this object exists, its thread takes them for 0.
class NoDenormals {
#ifdef SCALER_SSE2
 public:
    NoDenormals() : before_(_mm_getcsr()) { _mm_setcsr(before_ | 0x8040); }
    ~NoDenormals() { _mm_setcsr(before_); }
    NoDenormals(const NoDenormals&) = delete;
    NoDenormals& operator=(const NoDenormals&) = delete;

 private:
    unsigned before_;
#endif
};

// Cuts memory into arrays, one after the other. Without memory it only adds up what they need.
class Cutter {
 public:
    explicit Cutter(std::byte* memory) : memory_(memory) {}
    template <class T>
    void operator()(T*& array, size_t size) {
        array = memory_ ? reinterpret_cast<T*>(memory_ + used) : nullptr;
        used += (size * sizeof(T) + 63) & ~size_t{63};
    }
    size_t used = 0;

 private:
    std::byte* memory_;
};

// A row of a table, moved to where it is added, and the factor by which it counts.
struct Term {
    const float* row;
    float factor;
};

// sum[0 .. kLane - 1] += entries first .. first + kLane - 1 of all rows
void add_rows(const Term* term, const Term* end, int32_t first, float* sum) {
#ifdef SCALER_SSE2
    __m128 s[kLane / 4];
    for (int32_t j = 0; j < kLane / 4; j++) s[j] = _mm_loadu_ps(sum + 4 * j);
    for (; term != end; term++) {
        const float* row = term->row + first;
        const __m128 factor = _mm_set1_ps(term->factor);
        for (int32_t j = 0; j < kLane / 4; j++) s[j] = _mm_add_ps(s[j], _mm_mul_ps(factor, _mm_loadu_ps(row + 4 * j)));
    }
    for (int32_t j = 0; j < kLane / 4; j++) _mm_storeu_ps(sum + 4 * j, s[j]);
#else
    for (; term != end; term++)
        for (int32_t j = 0; j < kLane; j++) sum[j] += term->factor * term->row[first + j];
#endif
}

// The numbers i in first .. last - 1 with (way[i] >> shift) - slack[i] <= most. Returns how many there are.
size_t within(const uint16_t* way, int shift, const int16_t* slack, int32_t most, uint32_t first, uint32_t last, uint32_t* found) {
    uint32_t* out = found;
#ifdef SCALER_SSE2
    const __m128i by = _mm_cvtsi32_si128(shift), bound = _mm_set1_epi16(static_cast<int16_t>(most));
    const auto beyond = [&](uint32_t i) {
        const __m128i steps = _mm_srl_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(way + i)), by);
        return _mm_cmpgt_epi16(_mm_sub_epi16(steps, _mm_loadu_si128(reinterpret_cast<const __m128i*>(slack + i))), bound);
    };
    for (; first + 16 <= last; first += 16)
        for (uint32_t hits = 0xffff ^ static_cast<uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(beyond(first), beyond(first + 8)))); hits; hits &= hits - 1)
            *out++ = first + static_cast<uint32_t>(std::countr_zero(hits));
#endif
    for (; first < last; first++) {
        *out = first;
        out += (way[first] >> shift) - slack[first] <= most;
    }
    return static_cast<size_t>(out - found);
}

// most[i] = max(most[i], value - way[i])
void raise(int16_t* most, const int16_t* way, int16_t value, size_t size) {
    size_t i = 0;
#ifdef SCALER_SSE2
    const __m128i from = _mm_set1_epi16(value);
    for (; i + 8 <= size; i += 8) {
        const __m128i here = _mm_subs_epi16(from, _mm_loadu_si128(reinterpret_cast<const __m128i*>(way + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(most + i), _mm_max_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(most + i)), here));
    }
#endif
    for (; i < size; i++) most[i] = std::max(most[i], static_cast<int16_t>(std::max(value - way[i], -32768)));
}

// The smallest i >= first with value[i] - way[i] > bound, or `size`
size_t next_above(const int16_t* value, const int16_t* way, int32_t bound, size_t first, size_t size) {
    size_t i = first;
#ifdef SCALER_SSE2
    const __m128i most = _mm_set1_epi16(static_cast<int16_t>(bound));
    for (; i + 8 <= size; i += 8) {
        const __m128i here = _mm_subs_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(value + i)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(way + i)));
        if (const auto hits = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpgt_epi16(here, most)))) return i + static_cast<size_t>(std::countr_zero(hits)) / 2;
    }
#endif
    while (i < size && value[i] - way[i] <= bound) i++;
    return i;
}

// A walk can pass a fault with the ends u and v and parity a in four ways:
//     0: from (u, 0) to (v, a)     1: from (u, 1) to (v, 1 - a)     2: from (v, 1 - a) to (u, 1)     3: from (v, a) to (u, 0)
// Way c ^ 1 is the same at the other parity, c ^ 2 is way c read backwards (then the parity counts from the other end),
// and way c ends where way c ^ 3 begins.
struct Passed {
    uint32_t event, u, v, parity;
    int32_t gain;
    uint32_t begin(size_t c) const { return end(c ^ 3); }
    uint32_t end(size_t c) const { return c == 0 ? 2 * v + parity : c == 1 ? 2 * v + (parity ^ 1) : c == 2 ? 2 * u + 1 : 2 * u; }
};

// The ways from the ends of one fault to the beginnings of another one, and back, in a matrix with rows of `size` numbers:
// to[4 * c + d] for way d of the second one after way c of the first, back[4 * d + c] for the reverse. Given are those from
// the ends of ways 0 and 2 of the first. Where one of the two faults can be left out for sure, the way gets the length kNone.
void link(const uint16_t* given, int32_t gain, int32_t next_gain, int16_t* to, int16_t* back, size_t size) {
    // If it is no loss to go right to where the second one ends, or right from where the first one begins, one of them is
    // not needed, wherever the walk comes from and goes to.
    constexpr int32_t kTie = Ways::kTie;
#ifdef SCALER_SSE2
    const auto turn = [](__m128i x) { return _mm_shufflehi_epi16(_mm_shufflelo_epi16(x, _MM_SHUFFLE(0, 1, 2, 3)), _MM_SHUFFLE(0, 1, 2, 3)); };  // d ^ 3
    const auto flip = [](__m128i x) { return _mm_shufflehi_epi16(_mm_shufflelo_epi16(x, _MM_SHUFFLE(2, 3, 0, 1)), _MM_SHUFFLE(2, 3, 0, 1)); };  // d ^ 1
    const auto store = [](int16_t* at, __m128i x) { _mm_storel_epi64(reinterpret_cast<__m128i*>(at), x); };
    const auto high = [](__m128i x) { return _mm_unpackhi_epi64(x, x); };
    __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(given));
    const __m128i past = _mm_cmplt_epi16(_mm_sub_epi16(turn(w), w), _mm_set1_epi16(static_cast<int16_t>(kTie - next_gain)));
    const __m128i without = _mm_cmplt_epi16(_mm_sub_epi16(flip(_mm_shuffle_epi32(w, _MM_SHUFFLE(1, 0, 3, 2))), w), _mm_set1_epi16(static_cast<int16_t>(kTie - gain)));
    w = _mm_or_si128(w, _mm_srli_epi16(_mm_or_si128(past, without), 1));
    const __m128i flipped = flip(w), turned = turn(w), swapped = turn(flipped);  // d ^ 1, d ^ 3, d ^ 2
    store(to, w), store(to + size, flipped), store(to + 2 * size, high(w)), store(to + 3 * size, high(flipped));
    const __m128i first = _mm_unpackhi_epi16(swapped, turned), last = _mm_unpacklo_epi16(swapped, turned);
    const __m128i upper = _mm_unpacklo_epi32(first, last), lower = _mm_unpackhi_epi32(first, last);
    store(back, upper), store(back + size, high(upper)), store(back + 2 * size, lower), store(back + 3 * size, high(lower));
#else
    for (const size_t c : {0, 2})
        for (const size_t d : {0, 1, 2, 3}) {
            const int32_t w = given[2 * c + d];
            const bool useless = given[2 * c + (d ^ 3)] - w < kTie - next_gain || given[2 * (c ^ 2) + (d ^ 1)] - w < kTie - gain;
            to[c * size + d] = to[(c ^ 1) * size + (d ^ 1)] = back[(d ^ 2) * size + (c ^ 2)] = back[(d ^ 3) * size + (c ^ 3)] = static_cast<int16_t>(useless ? Ways::kNone : w);
        }
#endif
}

// Gives a row the unit in which its largest entry is between 1 and 2.
void normalise(float* row, int32_t size, int32_t& power) {
    const float most = *std::max_element(row, row + size);
    if (!(most > 0)) return;
    const int32_t e = std::ilogb(most);
    const float factor = std::ldexp(1.0f, -e);
    for (int32_t b = 0; b < size; b++) row[b] *= factor;
    power += e;
}

// Finds the shortest chains in one list of events after the other, always in the same memory. See Ways::shortest.
class Finder {
 public:
    Finder(const Ways& ways, std::span<const uint32_t> starts) : ways_(ways), starts_(starts), all_(starts.size()), walk_(ways.header().longest + size_t{1}), places_(ways.header().longest) {
        for (const uint32_t start : starts)
            if (start >= ways.header().nodes) throw std::invalid_argument("the start is not in the graph");
    }
    // Chains with fewer than `number` faults are not counted: the first one ends the search. Returns its steps.
    uint64_t operator()(std::span<const uint32_t> events, uint64_t most, uint32_t& length, int64_t& number);

 private:
    // The passages of a list are numbered 4 * fault + c. No sum of gains reaches kNone, so a way of this length ends every
    // chain, also where a sum of 16 bits stops at its lower limit.
    struct From {                                 // walks from one start
        std::vector<int16_t> begin, home;         // from the start to every passage, and from there to the end; true lengths
        std::vector<int16_t> enter, leave;        // the same, but kNone where the first or last fault can be left out
        std::vector<std::vector<int16_t>> later;  // [r][i]: the largest slack that comes with passage i and at most r more faults
        std::vector<int16_t> onward;              // [i ^ 2]: what of this comes after passage i
        std::vector<uint32_t> grown;              // the passages for which it has grown with the last r
        int32_t loop;                             // from the start to the end without a fault
    };
    struct Step {
        size_t passage, next;
        int32_t slack;
    };
    const Ways& ways_;
    std::span<const uint32_t> starts_;
    std::vector<Passed> faults_;
    std::vector<uint16_t> between_;
    std::vector<int16_t> way_, before_;  // way[i][j]: from the end of passage i to the beginning of j
    std::vector<From> all_;
    std::vector<Step> walk_;
    std::vector<Ways::Place> places_;
    std::vector<char> used_;
};

uint64_t Finder::operator()(std::span<const uint32_t> events, uint64_t most, uint32_t& length, int64_t& number) {
    const size_t n = events.size();
    const int32_t tolerance = ways_.header().tolerance;
    const uint32_t longest = std::min({length, ways_.header().longest, static_cast<uint32_t>(n)});
    const int64_t counted = std::exchange(number, 0);
    length = 0;
    used_.assign(n, 0);
    faults_.clear();
    for (uint32_t e = 0; e < n; e++)
        if (events[e] < ways_.header().columns)  // the others are on no chain
            for (const uint32_t i : ways_.of(events[e])) {
                const Ways::Passage& p = ways_.passages()[i];
                faults_.push_back({e, p.tail, p.head >> 1, p.head & 1, p.gain});
            }
    const size_t size = 4 * faults_.size();
    uint64_t steps = 30 + size * size / 90 + starts_.size() * size / 16;
    if (!size || !longest || steps > most || size > 4096) return 1 + n / 16;  // nothing was done but to collect the faults

    // First all distances between the ends of two faults, at both parities. They are far apart in memory, and without
    // decisions in between many of them are fetched at the same time.
    between_.resize(size * size / 4);
    uint16_t* out = between_.data();
    for (size_t i = 0; i < faults_.size(); i++) {
        const Passed& p = faults_[i];
        const uint16_t *u = ways_.row(p.u), *v = ways_.row(p.v);
        for (size_t j = i + 1; j < faults_.size(); j++, out += 8) {
            const Passed& q = faults_[j];
            const uint16_t *vu = v + 2 * q.u, *vv = v + 2 * q.v, *uu = u + 2 * q.u, *uv = u + 2 * q.v;
            const uint32_t a = p.parity, b = a ^ q.parity, c = q.parity;
            out[0] = vu[a], out[1] = vu[a ^ 1], out[2] = vv[b ^ 1], out[3] = vv[b];
            out[4] = uu[1], out[5] = uu[0], out[6] = uv[c], out[7] = uv[c ^ 1];
        }
    }
    way_.assign(size * size, static_cast<int16_t>(Ways::kNone));
    const uint16_t* given = between_.data();
    for (size_t i = 0; i < faults_.size(); i++)
        for (size_t j = i + 1; j < faults_.size(); j++, given += 8)
            if (faults_[i].event != faults_[j].event)
                link(given, faults_[i].gain, faults_[j].gain, &way_[(4 * i) * size + 4 * j], &way_[(4 * j) * size + 4 * i], size);
    const uint32_t gate = ways_.gate();
    const auto outside = [&](uint32_t state) { return (state & ~1u) == gate; };
    for (size_t i = 0; i < size; i++)  // no walk goes on from the hub, and none comes back to it for one more fault
        if (outside(faults_[i / 4].end(i % 4)))
            for (size_t j = 0; j < size; j++) way_[i * size + j] = way_[(j ^ 2) * size + (i ^ 2)] = static_cast<int16_t>(Ways::kNone);
    for (size_t s = 0; s < starts_.size(); s++) {
        From& f = all_[s];
        const uint16_t* to = ways_.row(starts_[s]);
        f.loop = to[2 * starts_[s] + 1];
        f.grown.clear();
        for (auto* x : {&f.begin, &f.home, &f.enter, &f.leave, &f.onward}) x->resize(size);
        for (size_t i = 0; i < size; i++) {
            const uint32_t begin = faults_[i / 4].begin(i % 4), end = faults_[i / 4].end(i % 4);
            const bool never = begin == gate + 1 || end == gate || ways_.barred(begin) || ways_.barred(end);
            f.begin[i] = static_cast<int16_t>(never ? Ways::kNone : to[begin]);
            f.home[i] = static_cast<int16_t>(never ? Ways::kNone : to[end ^ 1]);
        }
        for (size_t i = 0; i < size; i++) {
            // Is it no loss to go home right from where the last fault begins, or from the start right to where the first one ends?
            const uint32_t begin = faults_[i / 4].begin(i % 4), end = faults_[i / 4].end(i % 4);
            f.leave[i] = to[begin ^ 1] - f.home[i] < Ways::kTie - faults_[i / 4].gain ? static_cast<int16_t>(Ways::kNone) : f.home[i];
            f.enter[i] = to[end] - f.begin[i] < Ways::kTie - faults_[i / 4].gain ? static_cast<int16_t>(Ways::kNone) : f.begin[i];
            f.onward[i ^ 2] = static_cast<int16_t>(-f.leave[i]);
        }
    }

    // The direct way between two nodes, whatever the parity: from the end of passage i, or from its beginning, to the beginning of j.
    const auto direct = [&](size_t i, bool end, size_t j) {
        size_t p = i / 4, q = j / 4;
        bool head = (i % 4 < 2) == end, to_head = j % 4 >= 2;
        if (p > q) std::swap(p, q), std::swap(head, to_head);
        const uint16_t* at = &between_[8 * (p * (2 * faults_.size() - p - 1) / 2 + q - p - 1) + (head ? 0 : 4) + (to_head ? 2 : 0)];
        return int32_t{std::min(at[0], at[1])};
    };
    const auto search = [&](const From& f, uint32_t start, uint32_t m) {  // how many chains of m faults there are, as far as `steps` allow
        int64_t found = 0;
        uint32_t d = 0;  // so many faults are on the walk
        walk_[0] = {0, 0, 0};
        while (true) {
            Step& at = walk_[d];
            const int16_t* ways = d ? way_.data() + at.passage * size : f.enter.data();
            const size_t j = next_above(f.later[m - d - 1].data(), ways, -tolerance - at.slack - 1, at.next, size);
            if (j == size || steps > most || (found && m < counted)) {  // nothing more from here
                if (d == 0) return found;
                used_[faults_[at.passage / 4].event] = 0;
                d--;
                continue;
            }
            at.next = j + 1;
            steps++;
            const Passed& q = faults_[j / 4];
            if (used_[q.event]) continue;
            const int32_t slack = at.slack - ways[j];
            // Without the fault before this one the walk would come here from the one before that. Is it worth its way?
            const auto past = [&](size_t i) { return ways_.way(faults_[i / 4].end(i % 4), q.begin(j % 4)); };
            if (d && slack - walk_[d - 1].slack + (d > 1 ? past(walk_[d - 1].passage) : f.begin[j]) <= Ways::kTie) continue;
            // What `sound` can tell by now: no direct way from an earlier fault to this one is better, and no part of the walk
            // has more slack than the whole can have, apart from the direct way between its ends.
            const int32_t whole = slack + f.later[m - d - 1][j] + tolerance;
            bool good = true;
            for (uint32_t i = 1; i <= d && good; i++)
                good = slack - walk_[i].slack + direct(walk_[i].passage, true, j) >= -tolerance &&
                       slack + q.gain - walk_[i].slack + faults_[walk_[i].passage / 4].gain <= whole + direct(walk_[i].passage, false, j ^ 3);
            if (!good) continue;
            if (d + 1 == m) {
                if (slack + q.gain - f.home[j] - at.slack + (d ? f.home[at.passage] : f.loop) <= Ways::kTie) continue;
                walk_[m] = {j, 0, slack + q.gain};
                for (uint32_t i = 0; i < m; i++) {
                    const Passed& p = faults_[walk_[i + 1].passage / 4];
                    const size_t c = walk_[i + 1].passage % 4;
                    places_[i] = {p.begin(c), p.end(c), walk_[i + 1].slack - p.gain, walk_[i + 1].slack};
                }
                steps += m;
                found += ways_.sound({places_.data(), m}, start);
                continue;
            }
            used_[q.event] = 1;
            walk_[++d] = {j, 0, slack + q.gain};
        }
    };
    // First the chains of one fault, then those of two, and so on: the first ones that are found are the shortest.
    for (uint32_t m = 1; m <= longest && !number && steps <= most; m++) {
        for (size_t s = 0; s < all_.size(); s++) {
            From& f = all_[s];
            before_ = f.onward;
            if (m == 1) std::fill(before_.begin(), before_.end(), static_cast<int16_t>(-32768));
            else for (const uint32_t j : f.grown) raise(f.onward.data(), way_.data() + (j ^ 2) * size, f.later[m - 2][j], size);
            steps += f.grown.size() * size / 512;
            f.grown.clear();
            if (f.later.size() < m) f.later.emplace_back();
            std::vector<int16_t>& later = f.later[m - 1];
            later.resize(size);
            int32_t slack = -Ways::kNone;
            for (uint32_t i = 0; i < size; i++) {
                later[i] = static_cast<int16_t>(faults_[i / 4].gain + f.onward[i ^ 2]);
                slack = std::max(slack, later[i] - f.enter[i]);
                if (f.onward[i ^ 2] > before_[i ^ 2]) f.grown.push_back(i);
            }
            if (slack >= -tolerance && !(number && m < counted)) number += search(f, starts_[s], m);
        }
        if (number) length = m;
    }
    if (steps > most) length = 0;
    return steps;
}

}  // namespace

Graph::Graph(uint32_t nodes_, std::span<const uint32_t> first, std::span<const uint32_t> second,
             std::span<const uint32_t> weight, std::span<const uint8_t> parity)
    : nodes(nodes_), start(size_t{nodes_} + 1) {
    const size_t size = first.size();
    if (second.size() != size || weight.size() != size || parity.size() != size)
        throw std::invalid_argument("every edge needs two nodes, a weight and a parity");
    for (size_t e = 0; e < size; e++) {
        if (first[e] >= nodes || second[e] >= nodes || parity[e] > 1) throw std::invalid_argument("an edge leads out of the graph");
        start[first[e] + 1]++, start[second[e] + 1]++;
        heaviest = std::max(heaviest, weight[e]);
        lightest = std::min(lightest, weight[e]);
    }
    if (heaviest >= 1u << 24) throw std::invalid_argument("weights must be below 2^24");
    std::partial_sum(start.begin(), start.end(), start.begin());
    edges.resize(2 * size);
    std::vector<uint32_t> next(start.begin(), start.end() - 1);
    for (size_t e = 0; e < size; e++) {
        edges[next[first[e]]++] = {2 * second[e] + parity[e], weight[e]};
        edges[next[second[e]]++] = {2 * first[e] + parity[e], weight[e]};
    }
}

Search::Search(const Graph& graph, uint32_t hub) : graph_(graph), hub_(hub), way_(2 * size_t{graph.nodes}) {
    // A bucket holds the states whose distances have the same d >> shift. If it is not wider than the lightest edge, all
    // its states are final when their turn comes. There are enough buckets for the heaviest edge, and at most about 1000.
    const int lightest = graph.edges.empty() || graph.lightest == 0 ? 0 : std::bit_width(graph.lightest) - 1;
    shift_ = std::max(lightest, static_cast<int>(std::bit_width(graph.heaviest)) - 10);
    buckets_.resize(std::bit_ceil((size_t{graph.heaviest} >> shift_) + 2));
}

const std::vector<uint32_t>& Search::from(uint32_t node, uint32_t limit) {
    limit = std::min(limit, kFar - (1u << 24));  // no overflow below
    std::fill(way_.begin(), way_.end(), kFar);
    way_[2 * node] = 0;
    buckets_[0].push_back(2 * node);
    size_t waiting = 1;
    for (uint32_t b = 0; waiting; b++) {
        auto& bucket = buckets_[b & (buckets_.size() - 1)];
        for (size_t i = 0; i < bucket.size(); i++) {  // it can grow meanwhile
            const uint32_t s = bucket[i], d = way_[s];
            if (d >> shift_ != b || (s >> 1 == hub_ && s != 2 * node)) continue;  // a shorter way was found meanwhile, or it ends here
            for (uint32_t e = graph_.start[s >> 1]; e < graph_.start[(s >> 1) + 1]; e++) {
                const uint32_t to = graph_.edges[e].to ^ (s & 1), there = d + graph_.edges[e].weight, before = way_[to];
                if (there >= before || there > limit) continue;
                way_[to] = there;
                if (before >> shift_ == there >> shift_ && there >> shift_ != b) continue;  // it waits there already
                buckets_[(there >> shift_) & (buckets_.size() - 1)].push_back(to);
                waiting++;
            }
        }
        waiting -= bucket.size();
        bucket.clear();
    }
    return way_;
}

void explain(const Graph& graph, std::span<const uint32_t> tail, std::span<const uint32_t> head, uint32_t* weight,
             uint8_t* parity) {
    if (head.size() != tail.size()) throw std::invalid_argument("every fault needs two nodes");
    Search search(graph);
    std::vector<uint32_t> order(tail.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) { return tail[i] < tail[j]; });
    // Nearly all faults are edges themselves, or two of them, so a short search will do.
    for (const uint32_t limit : {2 * graph.heaviest + graph.heaviest / 50, kFar}) {
        std::vector<uint32_t> left;
        for (size_t i = 0; i < order.size();) {
            const uint32_t from = tail[order[i]];
            const auto& way = search.from(from, limit);
            for (; i < order.size() && tail[order[i]] == from; i++) {
                const uint32_t f = order[i], even = way[2 * head[f]], odd = way[2 * head[f] + 1];
                weight[f] = std::min(even, odd);
                parity[f] = odd < even;
                if (weight[f] == kFar) left.push_back(f);
            }
        }
        order = std::move(left);
    }
}

void next_layer(const Graph& graph, const Faults& faults, std::vector<int64_t>& value) {
    std::vector<int64_t> after(value.size(), kNever);
    for (size_t i = 0; i < faults.tail.size(); i++)
        for (const uint32_t a : {0u, 1u}) {
            const uint32_t u = 2 * faults.tail[i] + a, v = 2 * faults.head[i] + (a ^ faults.parity[i]);
            if (value[u] > kNever) after[v] = std::max(after[v], value[u] + faults.gain[i]);
            if (value[v] > kNever) after[u] = std::max(after[u], value[v] + faults.gain[i]);
        }
    // From there along edges: a search that starts everywhere, with the largest slack first.
    std::priority_queue<std::pair<int64_t, uint32_t>> queue;
    for (uint32_t s = 0; s < after.size(); s++)
        if (after[s] > value[s]) queue.emplace(after[s], s);
        else after[s] = value[s];
    while (!queue.empty()) {
        const auto [slack, s] = queue.top();
        queue.pop();
        if (slack < after[s]) continue;
        for (uint32_t e = graph.start[s >> 1]; e < graph.start[(s >> 1) + 1]; e++) {
            const uint32_t to = graph.edges[e].to ^ (s & 1);
            const int64_t there = slack - graph.edges[e].weight;
            if (there > after[to]) after[to] = there, queue.emplace(there, to);
        }
    }
    value = std::move(after);
}

Ways::Ways(const Graph& graph, const Faults& faults, uint32_t hub, std::span<const uint8_t> side, uint32_t longest, uint32_t fine, const Allocate& allocate, unsigned threads) {
    const size_t size = faults.tail.size();
    for (const size_t other : {faults.column.size(), faults.head.size(), faults.gain.size(), faults.parity.size(), faults.share.size()})
        if (other != size) throw std::invalid_argument("the arrays of the faults differ in length");
    if (graph.nodes > 32768) throw std::invalid_argument("a table of all distances is for at most 32768 nodes");
    if (!longest || !fine) throw std::invalid_argument("chains have at least one fault, and an edge at least one step");
    if (hub < graph.nodes && side.size() != graph.nodes) throw std::invalid_argument("expected one side for every node");
    uint32_t heaviest = 0;
    for (size_t i = 0; i < size; i++) {
        if (faults.tail[i] >= graph.nodes || faults.head[i] >= graph.nodes || faults.parity[i] > 1 || faults.gain[i] == kFar)
            throw std::invalid_argument("a fault leads out of the graph");
        sizes_.columns = std::max<uint64_t>(sizes_.columns, faults.column[i] + 1);
        heaviest = std::max(heaviest, faults.gain[i]);
    }
    // Rounding shifts every weight by half a quantum. A chain has at most `longest` faults and one way more. A fault
    // between two of its neighbours may be dropped although it is worth up to kTie. One more is for the rounding of
    // the decoder. The ways of a chain weigh at most as much as its faults, which must fit into 16 bits.
    sizes_.passages = 2 * size, sizes_.nodes = graph.nodes, sizes_.longest = longest, sizes_.tolerance = static_cast<int32_t>(3 * longest + 2);
    sizes_.gate = hub < graph.nodes ? 2 * hub : kFar - 1;
    const double step = std::max(1.0, static_cast<double>(graph.heaviest) / fine), most = longest * (std::ceil(heaviest / step) + 1);
    int32_t shift = 12;
    while (shift >= 3 && std::ldexp(most, shift) + sizes_.tolerance >= kNone) shift--;
    if (shift < 3) throw std::invalid_argument("chains of so many faults are too long for the tables");
    sizes_.shift = shift;
    const double scale = std::ldexp(1 / step, shift);
    const auto limit = static_cast<uint32_t>(std::min((std::ldexp(most, shift) + sizes_.tolerance + 1) / scale, 4e9));
    const auto quanta = [&](uint32_t weight) { return static_cast<int32_t>(weight * scale + 0.5); };

    sizes_.bytes = lay_out(nullptr);
    std::byte* memory = allocate(sizes_.bytes);
    lay_out(memory);
    *header_ = sizes_;

    for (uint32_t s = 0; s < states(); s++) barred_[s] = hub < graph.nodes && s >> 1 != hub && (s & 1) != side[s >> 1];
    std::fill_n(leave_, graph.nodes + 1, 0);
    std::fill_n(of_start_, sizes_.columns + 1, 0);
    for (size_t i = 0; i < size; i++) leave_[faults.tail[i] + 1]++, leave_[faults.head[i] + 1]++, of_start_[faults.column[i] + 1]++;
    std::partial_sum(leave_, leave_ + graph.nodes + 1, leave_);
    std::partial_sum(of_start_, of_start_ + sizes_.columns + 1, of_start_);
    std::vector<uint32_t> next(leave_, leave_ + graph.nodes), next_of(of_start_, of_start_ + sizes_.columns);
    for (size_t i = 0; i < size; i++) {
        const int32_t gain = quanta(faults.gain[i]), rise = (gain + (1 << shift) - 1) >> shift;
        of_[next_of[faults.column[i]]++] = next[faults.tail[i]];
        for (const auto& [u, v] : {std::pair(faults.tail[i], faults.head[i]), std::pair(faults.head[i], faults.tail[i])})
            passages_[next[u]++] = {u, 2 * v + faults.parity[i], faults.column[i], gain, rise, static_cast<float>(faults.share[i])};
    }

    const uint32_t states = this->states();
    parallel_for(graph.nodes, threads, [&] { return std::pair(Search(graph, hub), std::vector<uint32_t>()); }, [&](auto& state, uint64_t u) {
        auto& [search, shells] = state;
        const auto& way = search.from(static_cast<uint32_t>(u), limit);
        uint16_t* row = way_ + u * states;
        shells.assign((kNone >> shift) + 2, 0);
        for (uint32_t s = 0; s < states; s++) {
            row[s] = way[s] > limit ? kNone : static_cast<uint16_t>(std::min<int32_t>(quanta(way[s]), kNone));
            shells[(row[s] >> shift) + 1] += s >> 1 != hub;
        }
        // The nearest states, as long as all those at the same distance fit in.
        std::partial_sum(shells.begin(), shells.end(), shells.begin());
        const uint32_t shell = static_cast<uint32_t>(std::upper_bound(shells.begin(), shells.end() - 1, kNear) - shells.begin()) - 1;
        near_size_[u] = shells[shell];
        for (uint32_t s = 0; s < states; s++)
            if (const uint32_t steps = row[s] >> shift; steps < shell && s >> 1 != hub) near_[u * kNear + shells[steps]++] = {static_cast<uint16_t>(s), static_cast<uint16_t>(steps)};
    });
}

Ways::Ways(std::byte* memory) : sizes_(*reinterpret_cast<const Header*>(memory)) { lay_out(memory); }

uint64_t Ways::shortest(std::span<const uint32_t> starts, std::span<const uint32_t> events, size_t lists, uint64_t most,
                        uint32_t* length, int64_t* number) const {
    if (lists && events.size() % lists) throw std::invalid_argument("the lists must have equal lengths");
    Finder find(*this, starts);
    uint64_t work = 0;
    for (size_t list = 0; list < lists; list++)
        work += find(events.subspan(list * (events.size() / lists), events.size() / lists), most, length[list], number[list]);
    return work;
}

// Let a shot fail. Among the corrections of least weight there is one that forms, together with faults of the shot, a closed odd
// walk that visits no node twice. Cut it at two of its nodes. Then on either side the correction weighs at most as much as
// the faults there and the direct way between the nodes together: otherwise that would be the better correction. Whoever
// puts the walk together from faults and ways knows both sides of every cut, so other walks need not be looked at.
// It is enough to cut at the ends of the ways. That the start is one of the places changes next to nothing, but `extend` and
// the lengths of the rows make use of it, and the answer must be the same here to the last quantum.
bool Ways::sound(std::span<const Place> walk, uint32_t start) const {
    const int32_t tolerance = header_->tolerance, whole = walk.back().after - way(walk.back().end, 2 * start + 1);
    for (size_t j = 0; j <= walk.size(); j++) {  // the side from the end of a fault to the beginning of another one
        const uint16_t* row = this->row(j < walk.size() ? walk[j].begin >> 1 : start);
        const auto direct = [&](uint32_t s) { return std::min(row[s], row[s ^ 1]); };
        const int32_t slack = j < walk.size() ? walk[j].before : whole;
        if (slack + direct(2 * start) < -tolerance) return false;
        for (size_t i = 0; i < j; i++)
            if (slack - walk[i].after + direct(walk[i].end) < -tolerance) return false;
    }
    for (size_t j = 0; j < walk.size(); j++) {  // the other side
        const uint16_t* row = this->row(walk[j].end >> 1);
        for (size_t i = 0; i < j; i++)
            if (whole - walk[j].after + walk[i].before + std::min(row[walk[i].begin], row[walk[i].begin ^ 1]) < -tolerance) return false;
    }
    return true;
}

size_t Ways::lay_out(std::byte* memory) {
    Cutter cut(memory);
    cut(header_, 1);
    cut(way_, 2 * size_t{sizes_.nodes} * sizes_.nodes);
    cut(near_, size_t{sizes_.nodes} * kNear);
    cut(near_size_, sizes_.nodes);
    cut(leave_, size_t{sizes_.nodes} + 1);
    cut(of_start_, sizes_.columns + 1);
    cut(of_, sizes_.passages / 2);
    cut(passages_, sizes_.passages);
    cut(barred_, 2 * size_t{sizes_.nodes});
    return cut.used;
}

namespace {

// Whether a walk that comes from its last fault to the state `to` with this slack would have less without this fault. `before` is the place of the fault before it.
bool needed(const Ways& ways, const Ways::Place& before, int32_t slack, uint32_t to) {
    return slack - before.after + ways.way(before.end, to) > Ways::kTie;
}

}  // namespace

Walks::Walks(const Ways& ways, uint32_t start, uint32_t longest, unsigned threads)
    : ways_(ways), allow_(ways.header().tolerance >> ways.header().shift) {
    const uint32_t states = ways.states(), end = 2 * start + 1, gate = ways.gate();
    const int shift = ways.header().shift;
    if (2 * start >= states) throw std::invalid_argument("the start is not in the graph");
    if (longest > ways.header().longest) throw std::invalid_argument("the distances are not made for chains of so many faults");
    if (gate < states && gate != 2 * start) throw std::invalid_argument("chains must begin at the hub");

    std::vector<std::vector<int16_t>> best(longest + 1, std::vector<int16_t>(states)), there(longest + 1, std::vector<int16_t>(states, kNoWalk));
    for (uint32_t x = 0; x < states; x++) best[0][x] = static_cast<int16_t>(-ways.steps(x, end));
    for (uint32_t k = 1; k <= longest; k++) {
        for (const Ways::Passage& p : ways.passages())
            for (const uint32_t a : {0u, 1u})
                if ((p.head ^ a) != gate && 2 * p.tail + a != gate + 1)
                    there[k][2 * p.tail + a] = std::max<int16_t>(there[k][2 * p.tail + a], static_cast<int16_t>(p.rise + best[k - 1][p.head ^ a]));
        const int16_t leave = gate < states ? std::exchange(there[k][gate], static_cast<int16_t>(kNoWalk)) : int16_t{0};  // only the first fault can begin at the hub
        std::vector<int16_t> turned(states);
        for (uint32_t t = 0; t < states; t++) turned[t] = there[k][t ^ 1];
        parallel_for((states + 127) / 128, threads, [] { return 0; }, [&](int, uint64_t part) {
            for (uint32_t x = static_cast<uint32_t>(128 * part); x < std::min<uint64_t>(states, 128 * part + 128); x++) {
                const uint16_t* row = ways.row(x >> 1);
                const int16_t* value = x & 1 ? turned.data() : there[k].data();
                int16_t most = kNoWalk;
                for (uint32_t t = 0; t < states; t++) {
                    const auto slack = static_cast<int16_t>(value[t] - static_cast<int16_t>(row[t] >> shift));
                    most = most > slack ? most : slack;
                }
                best[k][x] = most;
            }
        });
        if (gate < states) there[k][gate] = leave, best[k][gate] = std::max(best[k][gate], leave), best[k][gate + 1] = kNoWalk;
    }

    // Read backwards, a walk to the end is a walk from the start that arrives at the other parity. So we know with how
    // much slack walks arrive in every state, and how much of it can be left to lose there: the length of the rows.
    // `sound` limits that further: the rest of a chain loses at most as much as the direct way back to the start.
    std::vector<int32_t> arrive(states, kNoWalk), reach(states, kNoWalk);  // right after a fault; or anywhere
    plan_.resize(size_t{longest + 1} * states);
    arrive[2 * start] = 0;
    for (uint32_t k = longest + 1; k-- > 0;) {
        const uint32_t before = longest - k;  // so many faults, or fewer
        for (uint32_t s = 0; s < states; s++) {
            if (before) arrive[s] = std::max<int32_t>(arrive[s], there[before][s ^ 1]);
            reach[s] = std::max<int32_t>(reach[s], best[before][s ^ 1]);
            const int32_t home = (ways.direct(2 * start, s) + ways.header().tolerance) >> shift;
            Cell& c = plan_[size_t{k} * states + s];
            c.best = c.there = kNoWalk, c.close_most = c.open_most = -1;
            if (ways.barred(s)) continue;
            c.best = best[k][s], c.there = there[k][s];
            c.close_most = static_cast<int16_t>(std::max(-1, best[k][s] + std::min(arrive[s] + allow_, home)));
            c.open_most = static_cast<int16_t>(k ? std::max(-1, there[k][s] + reach[s] + allow_) : -1);
        }
    }
    sizes_.start = start, sizes_.longest = longest;
    sizes_.open = kLane;  // before and after every row of `open` there are zeros
    for (Cell& c : plan_) {
        c.open = sizes_.open, c.close = sizes_.close;
        if (c.open_most >= 0) sizes_.open += static_cast<uint64_t>(c.open_most + 1 + kLane);
        sizes_.close += static_cast<uint64_t>(c.close_most + 1);
    }
    sizes_.bytes = lay_out(nullptr);
    header_ = &sizes_, cells_ = plan_.data();
}

void Walks::allocate(const Allocate& allocate) {
    if (plan_.empty()) throw std::logic_error("the tables have their memory already");
    lay_out(allocate(sizes_.bytes));
    *header_ = sizes_;
    std::copy(plan_.begin(), plan_.end(), cells_);
    std::vector<Cell>().swap(plan_);
    clear(0);
    for (uint32_t s = 0; s < ways_.states(); s++)
        if (cells_[s].close_most >= 0) close_[cells_[s].close] = 1;
    total_[0] = slack(0) >= 0;
}

Walks::Walks(const Ways& ways, std::byte* memory)
    : ways_(ways), allow_(ways.header().tolerance >> ways.header().shift), sizes_(*reinterpret_cast<const Header*>(memory)) {
    lay_out(memory);
}

size_t Walks::lay_out(std::byte* memory) {
    const size_t levels = sizes_.longest + size_t{1}, states = ways_.states();
    Cutter cut(memory);
    cut(header_, 1);
    cut(cells_, levels * states);
    cut(total_, levels);
    cut(open_, sizes_.open);
    cut(close_, sizes_.close);
    return cut.used;
}

// Memory is not touched before it is needed: it may never be.
void Walks::clear(uint32_t k) {
    const Cell *first = cells_ + size_t{k} * ways_.states(), *end = cells_ + (header_->longest + size_t{1}) * ways_.states(), *next = first + ways_.states();
    const uint64_t from = k ? first->open - kLane : 0;  // the zeros before the first row belong to it
    std::fill_n(open_ + from, (next == end ? header_->open : next->open) - from, 0.0f);
    std::fill_n(close_ + first->close, (next == end ? header_->close : next->close) - first->close, 0.0f);
}

void Walks::grow(unsigned threads) {
    const uint32_t k = header_->ready + 1;
    if (!close_) throw std::logic_error("the tables have no memory yet");
    if (k > header_->longest) throw std::logic_error("there are no longer chains here");
    clear(k);
    open_rows(k, threads);
    close_rows(k, threads);
    header_->ready = k;
    total_[k] = mass(k, 0);
}

std::vector<double> Walks::work() const {
    constexpr uint32_t kPart = 61;  // one state out of so many tells enough
    const uint32_t states = ways_.states();
    const int shift = ways_.header().shift;
    std::vector<double> work(header_->longest + 1);
    std::vector<uint32_t> found(states + 1);
    std::vector<int16_t> there(states);
    for (uint32_t k = 1; k <= header_->longest; k++) {
        const Cell* cells = cells_ + size_t{k} * states;
        double rows = 0, terms = 0, numbers = 0;
        for (const uint32_t a : {0u, 1u}) {
            for (uint32_t t = 0; t < states; t++) there[t ^ a] = t == ways_.gate() ? static_cast<int16_t>(kNoWalk) : cells[t].there;
            for (uint32_t x = a + 2 * (k % kPart); x < states; x += 2 * kPart) {
                const int32_t most = cells[x].close_most, best = cells[x].best;
                rows++;
                if (most < 0) continue;
                const uint16_t* way = ways_.row(x >> 1);
                const size_t number = within(way, shift, there.data(), most - best, 0, states, found.data());
                terms += static_cast<double>(number);
                for (size_t i = 0; i < number; i++) numbers += most + 1 - (best + (way[found[i]] >> shift) - there[found[i]]);
            }
        }
        work[k] = (states * 0.004 * rows + 0.07 * terms + 0.0015 * numbers) * states / std::max(rows, 1.0);
    }
    return work;
}

void Walks::open_rows(uint32_t k, unsigned threads) {
    const uint32_t states = ways_.states(), gate = ways_.gate();
    parallel_for((states + 63) / 64, threads, [] { return NoDenormals(); }, [&](const NoDenormals&, uint64_t part) {
        for (uint32_t t = static_cast<uint32_t>(64 * part); t < std::min<uint64_t>(states, 64 * part + 64); t++) {
            Cell& here = cells_[size_t{k} * states + t];
            const int32_t most = here.open_most;
            const auto passages = ways_.leaving(t >> 1);
            const auto lost = [&](const Ways::Passage& p) { return (p.head ^ (t & 1)) == gate ? 1 << 20 : here.there - p.rise - cell(k - 1, p.head ^ (t & 1)).best; };
            here.open_power = -(1 << 20);
            if (most < 0) continue;
            for (const Ways::Passage& p : passages)
                if (lost(p) <= most) here.open_power = std::max(here.open_power, cell(k - 1, p.head ^ (t & 1)).close_power);
            float* row = open_ + here.open;
            for (const Ways::Passage& p : passages) {
                const Cell& next = cell(k - 1, p.head ^ (t & 1));
                const int32_t loss = lost(p);
                const float* add = close_ + next.close;
                const float factor = p.share * part_of_one(next.close_power - here.open_power);
                for (int32_t b = loss; b <= std::min(most, loss + next.close_most); b++) row[b] += factor * add[b - loss];
            }
            normalise(row, most + 1, here.open_power);
        }
    });
}

void Walks::close_rows(uint32_t k, unsigned threads) {
    const uint32_t states = ways_.states(), nodes = states / 2, gate = ways_.gate();
    const int shift = ways_.header().shift;
    Cell* cells = cells_ + size_t{k} * states;
    // What the loops below need to know about a state t, at place t ^ a for walks at parity a: the ways are in this order.
    struct Row {
        const float* open;
        int32_t power;
    };
    std::vector<int16_t> slack[2] = {std::vector<int16_t>(states), std::vector<int16_t>(states)};
    std::vector<Row> rows[2] = {std::vector<Row>(states), std::vector<Row>(states)};
    for (uint32_t t = 0; t < states; t++) {
        slack[0][t] = slack[1][t ^ 1] = cells[t].there;
        rows[0][t] = rows[1][t ^ 1] = {open_ + cells[t].open, cells[t].open_power};
    }
    const std::vector<int16_t> from_gate = slack[0];
    if (gate < states) slack[0][gate] = slack[1][gate ^ 1] = kNoWalk;
    std::vector<uint32_t> blocks{0};  // of states whose rows fit into the cache
    for (uint32_t v = 0; v < nodes; v++)
        if (cells[2 * v + 1].open - cells[blocks.back()].open > kCache) blocks.push_back(2 * v + 2);
    if (blocks.back() < states) blocks.push_back(states);

    const Cell& longest = *std::max_element(cells, cells + states, [](const Cell& p, const Cell& q) { return p.close_most < q.close_most; });
    const auto groups = static_cast<size_t>(longest.close_most / kLane + 1);
    struct Workspace {
        std::vector<uint32_t> found;
        std::vector<Term> terms;  // [group][i]: those that begin to add something in this group of kLane entries
        std::vector<Term*> ends;
        NoDenormals guard;
    };
    const auto make = [&] { return Workspace{std::vector<uint32_t>(states + 1), std::vector<Term>(groups * states), std::vector<Term*>(groups), {}}; };
    parallel_for((states + 63) / 64, threads, make, [&](Workspace& w, uint64_t part) {
        const uint32_t first = static_cast<uint32_t>(64 * part), last = static_cast<uint32_t>(std::min<uint64_t>(states, 64 * part + 64));
        uint32_t* found = w.found.data();
        Term* terms = w.terms.data();
        Term** ends = w.ends.data();
        for (uint32_t x = first; x < last; x++) cells[x].close_power = -(1 << 20);
        for (size_t block = 0; block + 1 < blocks.size(); block++)
            for (uint32_t x = first; x < last; x++) {
                const int32_t most = cells[x].close_most, best = cells[x].best;
                if (most < 0) continue;
                const uint16_t* way = ways_.row(x >> 1);
                const int16_t* there = x == gate ? from_gate.data() : slack[x & 1].data();
                const Row* from = rows[x & 1].data();
                const size_t number = within(way, shift, there, most - best, blocks[block], blocks[block + 1], found);
                int32_t power = cells[x].close_power;
                for (size_t i = 0; i < number; i++) power = std::max(power, from[found[i]].power);
                float* row = close_ + cells[x].close;
                if (power > cells[x].close_power) {
                    const float factor = part_of_one(cells[x].close_power - power);
                    for (int32_t b = 0; b <= most; b++) row[b] *= factor;
                    cells[x].close_power = power;
                }
                for (size_t group = 0; group < groups; group++) ends[group] = terms + group * states;
                for (size_t i = 0; i < number; i++) {
                    const uint32_t t = found[i];
                    const int32_t loss = best + (way[t] >> shift) - there[t];
                    *ends[static_cast<size_t>(loss) / kLane]++ = {from[t].open - loss, part_of_one(from[t].power - power)};
                }
                for (int32_t b = 0; b <= most; b += kLane) {
                    float sum[kLane] = {};
                    for (size_t group = 0; group <= static_cast<size_t>(b / kLane); group++) add_rows(terms + group * states, ends[group], b, sum);
                    const int32_t end = std::min(kLane, most + 1 - b);
                    for (int32_t j = 0; j < end; j++) row[b + j] += sum[j];
                }
            }
        for (uint32_t x = first; x < last; x++)
            if (cells[x].close_most >= 0) normalise(close_ + cells[x].close, cells[x].close_most + 1, cells[x].close_power);
    });
}

double Walks::close(uint32_t k, uint32_t state, int32_t loss) const {
    const Cell& c = cell(k, state);
    return close_[c.close + loss] * power_of_two(c.close_power);
}

double Walks::mass(uint32_t faults, double power) const {
    if (faults < 1 || faults > header_->ready) throw std::invalid_argument("there are no tables for chains of so many faults");
    double sum = 0;
    for (int32_t loss = 0; loss <= slack(faults); loss++)
        if (const double c = close(faults, 2 * header_->start, loss); c > 0) sum += faults > 1 ? std::pow(c, 1 - power) : c;
    return sum;
}

Walks::Tries Walks::tries(uint64_t seed, uint64_t stream, uint32_t faults, uint64_t size, double power) const {
    Tries tries{power, std::vector<int32_t>(size), std::vector<double>(ways_.states()), {}, {}, 0};
    seed_state(seed, kWalks, stream, tries.rng);
    double sum = 0;
    for (int32_t loss = 0; loss <= slack(faults); loss++) {
        const double c = close(faults, 2 * header_->start, loss);
        tries.sums.push_back(sum += c <= 0 ? 0 : faults > 1 ? std::pow(c, 1 - power) : c);
    }
    for (int32_t& loss : tries.losses)
        loss = static_cast<int32_t>(std::upper_bound(tries.sums.begin(), tries.sums.end() - 1, uniform(tries.rng) * sum) - tries.sums.begin());
    std::sort(tries.losses.begin(), tries.losses.end());
    return tries;
}

// Makes ready for the first fault of the i-th try.
void Walks::begin(Tries& tries, uint64_t i, Path& path, uint32_t faults) const {
    const int32_t loss = tries.losses[i];
    if (i && loss == tries.losses[i - 1]) return;
    const uint32_t first = 2 * header_->start;
    path.places[0] = {first, first, 0, 0};
    path.left[0] = loss;
    path.value[0] = faults > 1 ? std::pow(close(faults, first, loss), -tries.power) : 1.0;
    double sum = 0;
    for (uint32_t t = 0; t < ways_.states(); t++) {
        const Cell& to = cell(faults, t);
        if (const int32_t rest = loss - cell(faults, first).best - ways_.steps(first, t) + to.there; rest >= 0) sum += open_[to.open + rest] * power_of_two(to.open_power);
        tries.begin[t] = sum;
    }
    tries.work += ways_.states() / 64;
}

// Adds one more fault to a walk with m of `faults` faults. False if no chain can come of it.
bool Walks::extend(Tries& tries, Path& path, uint32_t m, uint32_t faults) const {
    const uint32_t states = ways_.states(), first = 2 * header_->start, x = path.places[m].end, a = x & 1, gate = ways_.gate();
    const int shift = ways_.header().shift;
    const int32_t tolerance = ways_.header().tolerance, base = path.left[m] - cell(faults - m, x).best;
    const Cell* cells = cells_ + size_t{faults - m} * states;
    // Where the next fault begins: nearly always close by.
    uint32_t t = states;
    int32_t rest = 0;
    tries.work += 5;
    if (m == 0) {
        t = static_cast<uint32_t>(std::upper_bound(tries.begin.begin(), tries.begin.end() - 1, uniform(tries.rng) * tries.begin.back()) - tries.begin.begin());
        rest = base - ways_.steps(x, t) + cells[t].there;
    } else {
        const int32_t power = cells[x].close_power;
        double u = uniform(tries.rng) * close_[cells[x].close + path.left[m]];
        const auto near = ways_.near(x >> 1);
        size_t i = 0;
        for (; i < near.size(); i++) {
            const Cell& to = cells[near[i].state ^ a];
            const int32_t r = base - near[i].steps + to.there;
            if (r < 0) continue;
            const double part = open_[to.open + r] * power_of_two(to.open_power - power);
            if (u < part) {
                t = near[i].state ^ a, rest = r;
                break;
            }
            u -= part;
        }
        tries.work += i / 4;
        if (t == states) {
            const uint16_t* way = ways_.row(x >> 1);
            const int32_t before = near.empty() ? -1 : near.back().steps;
            for (uint32_t s = 0; s < states; s++) {
                const int32_t steps = way[s ^ a] >> shift, r = base - steps + cells[s].there;
                if (steps <= before || r < 0 || s == gate) continue;
                const double part = open_[cells[s].open + r] * power_of_two(cells[s].open_power - power);
                if (part > 0) t = s, rest = r;  // the last one, if rounding leaves something of u
                if (u < part) break;
                u -= part;
            }
            tries.work += states / 64;
            if (t == states) return false;
        }
    }
    const std::span<const Ways::Place> places(path.places.data(), m + size_t{1});
    const uint16_t* row = ways_.row(t >> 1);
    const auto direct = [&](uint32_t s) { return std::min(row[s], row[s ^ 1]); };
    const int32_t before = places[m].after - row[x ^ (t & 1)];
    if (m && !needed(ways_, places[m - 1], before, t)) return false;
    for (const Ways::Place& p : places)
        if (before - p.after + direct(p.end) < -tolerance) return false;

    // Which fault it is.
    const auto options = ways_.leaving(t >> 1);
    const auto after = [&](const Ways::Passage& p) { return rest - cells[t].there + p.rise + cell(faults - m - 1, p.head ^ (t & 1)).best; };
    double sum = 0;
    std::vector<double>& sums = tries.sums;
    sums.clear();
    for (const Ways::Passage& p : options) {
        const Cell& next = cell(faults - m - 1, p.head ^ (t & 1));
        if (const int32_t r = after(p); r >= 0 && r <= next.close_most && (p.head ^ (t & 1)) != gate) sum += double{p.share} * close_[next.close + r] * power_of_two(next.close_power - cells[t].open_power);
        sums.push_back(sum);
    }
    if (!(sum > 0)) return false;
    const Ways::Passage& p = options[static_cast<size_t>(std::upper_bound(sums.begin(), sums.end() - 1, uniform(tries.rng) * sum) - sums.begin())];
    Ways::Place& next = path.places[m + 1];
    next = {t, p.head ^ (t & 1), before, before + p.gain};
    if (next.after - places[m].after + ways_.way(x, next.end) < Ways::kTie) return false;  // it leads back along the way to it
    path.left[m + 1] = after(p);
    path.columns[m] = p.column;
    // The slack of the whole walk is at most this, because the steps are rounded in its favour.
    const int32_t most = next.after + (cell(faults - m - 1, next.end).best - path.left[m + 1]) * (1 << shift);
    row = ways_.row(next.end >> 1);
    if (most < -tolerance || next.after > most + direct(first) + tolerance) return false;
    for (uint32_t i = 1; i <= m; i++)
        if (next.after - path.places[i].before > most + direct(path.places[i].begin) + tolerance) return false;
    if (m + 1 < faults) {
        path.value[m + 1] = m + 2 < faults ? std::pow(close(faults - m - 1, next.end, path.left[m + 1]), -tries.power) : 1.0;
        return true;
    }
    const int32_t whole = next.after - ways_.way(next.end, first + 1);
    return whole >= -tolerance && needed(ways_, places[m], whole, first + 1) && ways_.sound({path.places.data() + 1, faults}, header_->start);
}

uint64_t Walks::draw(uint64_t seed, uint32_t faults, uint64_t size, double power, std::span<const double> branch, std::span<const uint32_t> starts, uint64_t most, uint64_t patience, uint64_t judge,
                     std::vector<uint32_t>& chains, std::vector<uint32_t>& from, std::vector<double>& times, uint64_t& arrived) const {
    if (branch.size() + 1 != faults) throw std::invalid_argument("expected one number for every fault but the last");
    if (!patience) throw std::invalid_argument("without any patience no try finds a chain");
    if (!(mass(faults, power) > 0)) return 0;
    Tries tries = this->tries(seed, 0, faults, size, power);
    Finder find(ways_, starts);
    Path path(faults);
    std::vector<uint32_t> todo(faults);  // [m]: how often the walk of the first m faults will still go on
    for (uint64_t i = 0; i < size; i++) {
        begin(tries, i, path, faults);
        todo[0] = 1;
        double count = 1;
        bool here = false;
        uint64_t until = tries.work + patience;
        for (uint32_t m = 0;;) {
            if (!todo[m]) {
                if (m-- == 0) break;
                continue;
            }
            if (tries.work >= until) {
                for (uint32_t j = 0; j <= m; j++) todo[j] = todo[j] / 2 + (todo[j] % 2 && uniform(tries.rng) < 0.5);
                count *= 2;
                until = tries.work + patience;
                continue;
            }
            todo[m]--;
            if (!extend(tries, path, m, faults)) continue;
            if (m + 1 == faults) {
                arrived += !std::exchange(here, true);
                uint32_t shorter = m;
                int64_t number = faults;  // one is enough
                tries.work += find(path.columns, most, shorter, number);
                if (shorter) continue;
                chains.insert(chains.end(), path.columns.begin(), path.columns.end());
                from.push_back(static_cast<uint32_t>(i));
                times.push_back(count);
                until -= std::min(until, judge);
                continue;
            }
            m++;
            todo[m] = static_cast<uint32_t>(std::min(branch[m - 1] * path.value[m] / path.value[m - 1] + uniform(tries.rng), 1e9));
        }
    }
    return tries.work;
}

std::vector<double> Walks::survive(uint64_t seed, uint32_t faults, uint32_t size, double power) const {
    std::vector<double> factor(2 * size_t{faults});
    if (!(mass(faults, power) > 0) || !size) return factor;
    Tries tries = this->tries(seed, 1, faults, size, power);
    std::vector<Path> now(1, Path(faults)), next;
    std::vector<double> sums{1};  // over all walks up to each one, of the factors by which their numbers grow
    for (uint32_t m = 0; m < faults && !now.empty(); m++) {
        const double all = sums.back(), first = uniform(tries.rng);
        const std::vector<double> before = std::exchange(sums, {});
        next.clear();
        factor[m] = 0;
        for (uint32_t i = 0; i < size; i++) {
            if (m == 0) begin(tries, i, now[0], faults);
            Path path = now[static_cast<size_t>(std::upper_bound(before.begin(), before.end() - 1, (i + first) / size * all) - before.begin())];
            if (!extend(tries, path, m, faults)) continue;
            const double more = m + 1 < faults ? path.value[m + 1] / path.value[m] : 1.0;
            sums.push_back(factor[m] += more);
            factor[faults + m] += more * more;
            next.push_back(std::move(path));
        }
        factor[m] /= size, factor[faults + m] /= size;
        now.swap(next);
    }
    return factor;
}

bool Walks::sets(uint32_t n, uint64_t limit, std::vector<uint32_t>& found) const {
    if (n < 1 || n > header_->longest) throw std::invalid_argument("there are no tables for chains of so many faults");
    const uint32_t states = ways_.states(), first = 2 * header_->start, gate = ways_.gate();
    const int32_t budget = cell(n, first).best + allow_;
    if (budget < 0) return true;
    struct Option {
        int32_t loss;  // in steps
        uint32_t from, passage;
    };
    std::unordered_map<uint64_t, std::vector<Option>> options;  // all ways to go on from a state with k faults to come
    std::vector<uint32_t> path(n);
    uint64_t work = 0;
    const auto go = [&](const auto& self, uint32_t m, uint32_t x, int32_t left, int32_t slack) -> bool {
        const uint32_t k = n - m;
        if (k == 0) {
            if (slack - ways_.way(x, first + 1) >= -ways_.header().tolerance) {
                found.insert(found.end(), path.begin(), path.end());
                work++;
            }
            return work <= limit;
        }
        auto [entry, fresh] = options.try_emplace(uint64_t{k} * states + x);
        std::vector<Option>& list = entry->second;  // stays where it is when others come
        if (fresh) {
            const auto passages = ways_.passages();
            for (uint32_t i = 0; i < passages.size(); i++)
                for (const uint32_t a : {0u, 1u}) {
                    const uint32_t t = 2 * passages[i].tail + a;
                    if ((passages[i].head ^ a) == gate || t == gate + 1 || (t == gate && x != gate)) continue;
                    const int32_t loss = cell(k, x).best + ways_.steps(x, t) - passages[i].rise - cell(k - 1, passages[i].head ^ a).best;
                    if (loss <= budget) list.push_back({loss, t, i});
                }
            std::sort(list.begin(), list.end(), [](const Option& p, const Option& q) { return p.loss < q.loss; });
            work += passages.size() / 10000;
        }
        for (const Option& o : list) {
            if (o.loss > left) break;
            const Ways::Passage& p = ways_.passages()[o.passage];
            if (std::find(path.begin(), path.begin() + m, p.column) != path.begin() + m) continue;
            path[m] = p.column;
            if (!self(self, m + 1, p.head ^ (o.from & 1), left - o.loss, slack - ways_.way(x, o.from) + p.gain)) return false;
        }
        return true;
    };
    return go(go, 0, first, budget, 0);
}

}  // namespace scaler
