#include "sampler.hpp"

#include <array>
#include <cstring>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "parallel.hpp"
#include "streams.hpp"

#if defined(_MSC_VER)
#define SCALER_FN static __forceinline
#else
#define SCALER_FN static inline __attribute__((always_inline))
#endif
#include "scaler_kernel.h"

namespace scaler {
namespace {

// Columns as the words that they touch and the bits to flip in each, back to back.
struct Masks {
    std::vector<size_t> start{0};
    std::vector<uint32_t> word;
    std::vector<uint64_t> bits;

    size_t size() const { return start.size() - 1; }
    uint32_t words(size_t c) const { return static_cast<uint32_t>(start[c + 1] - start[c]); }
    void end_column() { start.push_back(word.size()); }
    void add(const FaultTable& t, const Layout& l, const uint32_t* first, const uint32_t* last) {
        std::vector<uint32_t> sorted;
        if (!std::is_sorted(first, last)) {
            sorted.assign(first, last);
            std::sort(sorted.begin(), sorted.end());
            first = sorted.data(), last = first + sorted.size();
        }
        for (; first != last; ++first) {
            if (*first >= t.detectors + t.observables) throw std::invalid_argument("output bit out of range");
            const uint32_t bit = *first < t.detectors ? *first : 8 * l.det_bytes + (*first - t.detectors);
            if (word.size() == start.back() || word.back() != bit / 64) word.push_back(bit / 64), bits.push_back(0);
            bits.back() ^= uint64_t{1} << (bit % 64);
            if (bits.back() == 0) word.pop_back(), bits.pop_back();  // a bit that occurs twice
        }
        end_column();
    }
    void add(const FaultTable& t, const Layout& l, const BitSets& s, size_t i) {
        add(t, l, s.bits.data() + s.start[i], s.bits.data() + s.start[i + 1]);
    }
};

// Put some of the columns side by side, padding short ones with empty masks. Word w is called place(w).
template <class Place>
Packed pack(const Masks& m, std::span<const uint32_t> columns, const Place& place) {
    Packed p;
    for (const uint32_t c : columns) p.stride = std::max(p.stride, m.words(c));
    p.wd.assign(columns.size() * p.stride, 0);
    p.mk.assign(columns.size() * p.stride, 0);
    for (size_t i = 0; i < columns.size(); i++) {
        const size_t from = m.start[columns[i]], n = m.words(columns[i]);
        std::transform(m.word.begin() + from, m.word.begin() + from + n, p.wd.begin() + i * p.stride, place);
        std::copy_n(m.bits.begin() + from, n, p.mk.begin() + i * p.stride);
    }
    return p;
}

Packed pack(const Masks& m) {
    std::vector<uint32_t> all(m.size());
    std::iota(all.begin(), all.end(), 0);
    return pack(m, all, std::identity{});
}

const FaultTable& check(const FaultTable& t) {
    const size_t n = t.columns.size();
    if (t.rate.size() != n || t.group.size() != n) throw std::invalid_argument("fault table arrays differ in length");
    for (const BitSets* s : {&t.columns, &t.coins}) {
        if (s->start.empty() || s->start.front() != 0 || s->start.back() != s->bits.size())
            throw std::invalid_argument("malformed bit sets");
        for (size_t i = 0; i < s->size(); i++)
            if (s->start[i] > s->start[i + 1]) throw std::invalid_argument("malformed bit sets");
    }
    for (size_t c = 0; c < n; c++) {
        if (!(t.rate[c] >= 0) || std::isinf(t.rate[c])) throw std::invalid_argument("rates must be finite and >= 0");
        if (t.group[c] > t.groups) throw std::invalid_argument("group number out of range");
    }
    return t;
}

// Call the scatter and apply kernels with a stride that the compiler knows, so that it unrolls them.
template <class F>
void with_stride(uint32_t stride, const F& f) {
    switch (stride) {
        case 1: return f(std::integral_constant<uint64_t, 1>{});
        case 2: return f(std::integral_constant<uint64_t, 2>{});
        case 3: return f(std::integral_constant<uint64_t, 3>{});
        case 4: return f(std::integral_constant<uint64_t, 4>{});
        default: return f(static_cast<uint64_t>(stride));
    }
}

void apply(const uint32_t* count, const uint32_t* event, const Packed& p, uint64_t* rows, uint64_t shots,
           uint64_t words) {
    with_stride(p.stride, [&](auto stride) {
        scaler_apply(count, event, p.wd.data(), p.mk.data(), rows, shots, words, stride);
    });
}

}  // namespace

// ---------------------------------------------------------------------------------------------------

Background::Background(const FaultTable& t, const Layout& l) : words_(l.words) {
    Masks constant;
    constant.add(t, l, t.constant.data(), t.constant.data() + t.constant.size());
    if (!constant.word.empty()) constant_.assign(words_, 0);
    for (size_t j = 0; j < constant.word.size(); j++) constant_[constant.word[j]] = constant.bits[j];
    // XORing a random subset of the coins gives a uniform element of their span, so a basis suffices.
    // `basis` maps the lowest bit of each basis vector to the vector.
    std::map<std::pair<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>> basis;
    Masks coins;
    for (size_t i = 0; i < t.coins.size(); i++) {
        coins.add(t, l, t.coins, i);
        std::map<uint32_t, uint64_t> v;
        for (size_t j = coins.start[i]; j < coins.start[i + 1]; j++) v[coins.word[j]] = coins.bits[j];
        while (!v.empty()) {
            const auto [w, m] = *v.begin();
            auto [it, inserted] = basis.try_emplace({w, m & (~m + 1)}, v);
            if (inserted) break;
            for (auto [bw, bm] : it->second)
                if ((v[bw] ^= bm) == 0) v.erase(bw);
        }
    }
    // One table per 8 basis vectors, holding all of their 256 combinations.
    std::vector<std::map<uint32_t, uint64_t>> vectors;
    for (auto& [pivot, v] : basis) vectors.push_back(std::move(v));
    for (size_t i = 0; i < vectors.size(); i += 8) {
        const size_t m = std::min<size_t>(8, vectors.size() - i);
        Masks columns;
        for (size_t c = 0; c < size_t{1} << m; c++) {
            std::map<uint32_t, uint64_t> sum;
            for (size_t b = 0; b < m; b++)
                if (c >> b & 1)
                    for (auto [w, mask] : vectors[i + b]) sum[w] ^= mask;
            for (auto [w, mask] : sum)
                if (mask) columns.word.push_back(w), columns.bits.push_back(mask);
            columns.end_column();
        }
        coins_.push_back({alias_from(std::vector<double>(columns.size(), 1.0)), pack(columns)});
    }
}

void Background::add(uint64_t st[4], uint64_t shots, uint64_t* rows) const {
    if (!coins_.empty()) {
        const std::vector<uint32_t> one(shots, 1);
        std::vector<uint32_t> event(shots);
        for (const Coins& c : coins_) {
            scaler_draw(st, c.pick.slots.data(), event.data(), c.pick.shift, 0, shots);
            apply(one.data(), event.data(), c.columns, rows, shots, words_);
        }
    }
    if (!constant_.empty())
        for (uint64_t i = 0; i < shots; i++)
            for (uint32_t w = 0; w < words_; w++) rows[i * words_ + w] ^= constant_[w];
}

// ---------------------------------------------------------------------------------------------------

constexpr uint64_t kLongChunk = 4096;
constexpr uint64_t kBlockColumns = 2048;
// A random word chooses the shot with its bits from 40 on, and the column with its top bits and its low 40 bits.
static_assert(kLongChunk * kBlockColumns <= uint64_t{1} << 24);
constexpr uint32_t kStep = 16;  // words of a long row that are finished together, roughly

struct Sampler::Scratch {
    std::vector<uint64_t> window, rows;
    std::vector<uint32_t> count, event;
    std::vector<uint64_t> stamp;
    uint64_t epoch = 0;
};

Sampler::Sampler(const FaultTable& t) : layout_(check(t).detectors, t.observables), background_(t, layout_) {
    // Every step has a copy of the words behind the first `body_` in its window: they hold the observables,
    // which columns from everywhere flip.
    body_ = layout_.det_bytes / 8;
    Masks masks;
    std::vector<std::array<uint32_t, 3>> single;  // first word, number of words, column
    std::vector<uint32_t> grouped;
    uint32_t span = 0;  // distance between the first and the last word before body_
    for (uint32_t c = 0; c < t.columns.size(); c++) {
        masks.add(t, layout_, t.columns, c);
        if (t.rate[c] == 0) continue;
        if (t.group[c]) grouped.push_back(c);  // even if empty: it can come first in its group
        else if (masks.words(c)) {
            const auto begin = masks.word.begin() + masks.start[c], end = std::lower_bound(begin, masks.word.end(), body_);
            single.push_back({begin == end ? 0 : *begin, masks.words(c), c});
            if (begin != end) span = std::max(span, end[-1] - *begin);
        }
    }
    std::sort(single.begin(), single.end());
    // The columns that begin in word w or later.
    const auto from = [&](uint32_t w) {
        return std::lower_bound(single.begin(), single.end(), w, [](const auto& x, uint32_t v) { return x[0] < v; });
    };
    // Whether the columns that begin in words a .. a+n-1 are those that begin in b .. b+n-1, moved by a-b.
    const auto equal = [&](uint32_t a, uint32_t b, uint32_t n) {
        return std::equal(from(a), from(a + n), from(b), from(b + n), [&](const auto& x, const auto& y) {
            const size_t i = masks.start[x[2]], j = masks.start[y[2]];
            const auto moved = [&](uint32_t v, uint32_t w) { return v < body_ && w < body_ ? v - a == w - b : v == w; };
            return x[1] == y[1] && t.rate[x[2]] == t.rate[y[2]] &&
                   std::equal(&masks.bits[i], &masks.bits[i] + x[1], &masks.bits[j]) &&
                   std::equal(&masks.word[i], &masks.word[i] + x[1], &masks.word[j], moved);
        });
    };

    // Short rows are filled in one step. For long rows a step has about 16 words. If the circuit repeats itself
    // after some words, it has a multiple of that period, and most steps have the same tables, which stay in the
    // cache. Otherwise the tables of every step have to be loaded, which should be worth it: a longer chunk.
    step_ = std::max(1u, body_), width_ = body_;
    if (3 * (kStep + span) <= layout_.words && grouped.empty() && background_.empty()) {
        uint32_t period = 1;
        while (period <= 2 * kStep && !equal(body_ / 2, body_ / 2 + period, kStep)) period++;
        if (period > 2 * kStep) period = 1, chunk_ = kLongChunk;
        step_ = (kStep + period - 1) / period * period;
        width_ = step_ + span;
    }
    // The window should fit into the L2 cache.
    while (chunk_ > 64 && chunk_ * window() * 8 > (1 << 20)) chunk_ /= 2;

    for (uint32_t w = 0; w == 0 || w < body_; w += step_) {
        if (w && equal(w - step_, w, step_)) {
            steps_.push_back(steps_.back());
            continue;
        }
        const size_t first = blocks_.size();
        std::vector<std::array<uint32_t, 3>> here(from(w), from(w + step_));
        std::stable_sort(here.begin(), here.end(), [](const auto& x, const auto& y) { return x[1] < y[1]; });
        // Blocks of columns that touch the same number of words, and nearby words, so that they stay in the cache.
        for (size_t i = 0; i < here.size();) {
            std::vector<uint32_t> columns;
            std::vector<double> rate;
            const uint32_t stride = here[i][1];
            for (; i < here.size() && columns.size() < kBlockColumns && here[i][1] == stride; i++) {
                columns.push_back(here[i][2]);
                rate.push_back(t.rate[here[i][2]]);
            }
            const double total = std::accumulate(rate.begin(), rate.end(), 0.0);
            blocks_.push_back({poisson_table(total * static_cast<double>(chunk_)), alias_from(rate),
                               pack(masks, columns, [&](uint32_t v) { return v < body_ ? v - w : v - body_ + width_; })});
        }
        steps_.push_back({first, blocks_.size()});
    }

    if (!grouped.empty()) {
        std::vector<double> rate;
        for (const uint32_t c : grouped) {
            rate.push_back(t.rate[c]);
            grouped_.group.push_back(t.group[c]);
        }
        masks.end_column();  // the null column
        grouped.push_back(static_cast<uint32_t>(masks.size() - 1));
        grouped_.count = poisson_table(std::accumulate(rate.begin(), rate.end(), 0.0));
        grouped_.event = alias_from(rate);
        grouped_.columns = pack(masks, grouped, std::identity{});
        grouped_.groups = t.groups;
    }
}

void Sampler::draw(const Step& step, uint64_t st[4], uint64_t* rows) const {
    const uint64_t words = window(), mask = chunk_ - 1;
    for (size_t b = step.first; b < step.last; b++) {
        const Block& k = blocks_[b];
        with_stride(k.columns.stride, [&](auto stride) {
            scaler_scatter(st, k.count.slots.data(), k.event.slots.data(), k.columns.wd.data(), k.columns.mk.data(),
                           rows, k.count.shift, k.count.lo, k.event.shift, mask, words, stride);
        });
    }
}

// Draw a chunk and hand it out in pieces: put(w, n, p) gets words w .. w+n-1 of all shots, those of shot i at
// p + i * window(). A long row would need a new part of the cache for every block of columns. Therefore only a
// window of it exists at a time. A step draws the columns that begin in its first step_ words, which are final
// then: later columns do not reach back. The rest of the window moves to the front.
template <class Put>
void Sampler::chunk(uint64_t seed, uint64_t index, Scratch& s, const Put& put) const {
    const uint64_t words = window();
    s.window.assign(chunk_ * words + 1, 0);  // copy_rows may read one word too many
    uint64_t* const rows = s.window.data();
    uint64_t st[4];
    seed_state(seed, Stream::kSampler, index, st);
    for (size_t i = 0; i < steps_.size(); i++) {
        draw(steps_[i], st, rows);
        if (i + 1 == steps_.size()) break;
        put(i * step_, step_, rows);
        for (uint64_t* row = rows; row != rows + chunk_ * words; row += words) {
            std::copy(row + step_, row + width_, row);
            std::fill(row + width_ - step_, row + width_, 0);
        }
    }
    // Groups and the background touch the whole row. If there are any, there is only one step.
    if (grouped_.groups) {
        const Groups& g = grouped_;
        s.count.resize(chunk_);
        s.stamp.resize(g.groups + size_t{1}, 0);
        scaler_draw(st, g.count.slots.data(), s.count.data(), g.count.shift, g.count.lo, chunk_);
        uint64_t total = 0;
        scaler_sum(s.count.data(), &total, chunk_);
        s.event.resize(total);
        scaler_draw(st, g.event.slots.data(), s.event.data(), g.event.shift, 0, total);
        scaler_dedupe(s.count.data(), g.group.data(), s.stamp.data(), s.event.data(), chunk_, s.epoch,
                      g.group.size());
        s.epoch += chunk_;
        apply(s.count.data(), s.event.data(), g.columns, rows, chunk_, words);
    }
    background_.add(st, chunk_, rows);
    const uint64_t done = (steps_.size() - 1) * step_, left = body_ - done;
    if (left == width_) return put(done, words, rows);
    put(done, left, rows);
    put(body_, words - width_, rows + width_);
}

template <class Emit>
void Sampler::for_chunks(uint64_t seed, uint64_t first, uint64_t shots, unsigned threads, const Emit& emit) const {
    if (first % chunk_) throw std::invalid_argument("the first shot must be a multiple of chunk_shots");
    parallel_for(
        (shots + chunk_ - 1) / chunk_, threads, [] { return Scratch{}; },
        [&](Scratch& s, uint64_t i) {
            const uint64_t begin = i * chunk_, count = std::min(chunk_, shots - begin);
            emit(s, i, begin, count, [&](const auto& put) { chunk(seed, first / chunk_ + i, s, put); });
        });
}

// Copy n bytes from the start of each row; `from` and `to` are the distances between rows. A call of memcpy per
// row would cost more than the sampling itself for small circuits, so this writes whole words, if the rows are
// dense each over the tail of the one before. Only the last rows must not write beyond the end. Reads up to 7
// bytes behind the last row.
static void copy_rows(const uint64_t* rows, uint64_t offset, uint64_t from, uint64_t n, uint64_t count, uint8_t* out, uint64_t to) {
    if (n == 0) return;
    const uint8_t* in = reinterpret_cast<const uint8_t*>(rows) + offset;
    const uint64_t words = (n + 7) / 8, reach = (8 * words + n - 1) / n;  // reach * n >= 8 * words
    const uint64_t whole = n % 8 == 0 ? count : to == n && count >= reach ? count - reach + 1 : 0;
    const auto copy = [&](auto w) {
        for (uint64_t i = 0; i < whole; i++) std::memcpy(out + i * to, in + i * from, 8 * w);
    };
    switch (words) {
        case 1: copy(std::integral_constant<uint64_t, 1>{}); break;
        case 2: copy(std::integral_constant<uint64_t, 2>{}); break;
        case 3: copy(std::integral_constant<uint64_t, 3>{}); break;
        case 4: copy(std::integral_constant<uint64_t, 4>{}); break;
        default: copy(words);
    }
    for (uint64_t i = whole; i < count; i++) std::memcpy(out + i * to, in + i * from, n);
}

void Sampler::rows(uint64_t seed, uint64_t first, uint64_t shots, uint64_t* out, unsigned threads) const {
    const uint64_t words = layout_.words;
    for_chunks(seed, first, shots, threads, [&](Scratch&, uint64_t, uint64_t begin, uint64_t count, auto draw) {
        draw([&](uint64_t w, uint64_t n, const uint64_t* p) {
            copy_rows(p, 0, 8 * window(), 8 * n, count, reinterpret_cast<uint8_t*>(out + begin * words + w), 8 * words);
        });
    });
}

void Sampler::bytes(uint64_t seed, uint64_t first, uint64_t shots, uint8_t* det, uint8_t* obs, unsigned threads) const {
    const uint64_t d = layout_.det_bytes, o = layout_.obs_bytes;
    for_chunks(seed, first, shots, threads, [&](Scratch&, uint64_t, uint64_t begin, uint64_t count, auto draw) {
        draw([&](uint64_t w, uint64_t n, const uint64_t* p) {  // bytes 8w .. 8(w+n)-1 of the rows
            if (8 * w < d) copy_rows(p, 0, 8 * window(), std::min(8 * n, d - 8 * w), count, det + begin * d + 8 * w, d);
            if (8 * (w + n) > d) copy_rows(p, d - 8 * w, 8 * window(), o, count, obs + begin * o, o);
        });
    });
}

std::vector<uint64_t> Sampler::nonzero_rows(uint64_t seed, uint64_t first, uint64_t shots, unsigned threads) const {
    const uint64_t words = layout_.words;
    std::vector<std::vector<uint64_t>> parts((shots + chunk_ - 1) / chunk_);
    for_chunks(seed, first, shots, threads, [&](Scratch& s, uint64_t i, uint64_t, uint64_t count, auto draw) {
        s.rows.resize(count * words);
        draw([&](uint64_t w, uint64_t n, const uint64_t* p) {
            copy_rows(p, 0, 8 * window(), 8 * n, count, reinterpret_cast<uint8_t*>(s.rows.data() + w), 8 * words);
        });
        uint64_t* keep = s.rows.data();  // rows that are not zero move to the front, without branches
        for (const uint64_t *row = keep, *end = row + count * words; row != end; row += words) {
            uint64_t any = 0;
            for (uint64_t w = 0; w < words; w++) any |= keep[w] = row[w];
            keep += any ? words : 0;
        }
        parts[i].assign(s.rows.data(), keep);
    });
    std::vector<uint64_t> all;
    size_t total = 0;
    for (const auto& p : parts) total += p.size();
    all.reserve(total);
    for (const auto& p : parts) all.insert(all.end(), p.begin(), p.end());
    return all;
}

// ---------------------------------------------------------------------------------------------------

LogRatios::LogRatios(std::span<const double> rate, std::span<const double> draw_rate) {
    if (draw_rate.size() != rate.size()) throw std::invalid_argument("one draw rate per column is needed");
    for (size_t c = 0; c < rate.size(); c++) {
        if (!(draw_rate[c] >= 0) || std::isinf(draw_rate[c]))
            throw std::invalid_argument("draw rates must be finite and >= 0");
        if (rate[c] > 0 && draw_rate[c] == 0)
            throw std::invalid_argument("a column with a positive rate needs a positive draw rate");
        double ratio = 0;  // if the column is never drawn
        // The weight of a column that the table never produces is 0, and so is exp(-2^16) in double.
        if (draw_rate[c] > 0) ratio = rate[c] > 0 ? std::log(rate[c]) - std::log(draw_rate[c]) : -0x1p16;
        const int64_t fixed = std::llrint(std::ldexp(ratio, 32));
        ratio_.push_back(static_cast<uint64_t>(fixed));
        largest_ = std::max(largest_, static_cast<uint64_t>(std::abs(fixed)));
    }
}

void LogRatios::sum(std::span<const uint32_t> counts, const uint32_t* event, double* out) const {
    for (const uint32_t n : counts)  // the kernel adds modulo 2^64
        if (n && largest_ > static_cast<uint64_t>(INT64_MAX) / n)
            throw std::invalid_argument("too many events in a shot for its weight");
    std::vector<uint64_t> sum(counts.size());
    scaler_weigh(counts.data(), event, ratio_.data(), sum.data(), counts.size());
    for (size_t i = 0; i < sum.size(); i++) out[i] = static_cast<double>(static_cast<int64_t>(sum[i])) * 0x1p-32;
}

// ---------------------------------------------------------------------------------------------------

EventSampler::EventSampler(const FaultTable& t, std::span<const double> draw_rate)
    : layout_(check(t).detectors, t.observables), group_(t.group), groups_(t.groups), background_(t, layout_) {
    if (draw_rate.empty()) draw_rate = t.rate;
    log_ratios_ = LogRatios(t.rate, draw_rate);
    null_ = static_cast<uint32_t>(t.columns.size());
    Masks columns;
    for (size_t c = 0; c < t.columns.size(); c++) {
        columns.add(t, layout_, t.columns, c);
        total_rate_ += t.rate[c];
        total_draw_rate_ += draw_rate[c];
    }
    columns.end_column();  // the null column, which may also occur among the events given to `render`
    group_.push_back(0);
    columns_ = pack(columns);
    if (total_draw_rate_ > 0) event_ = alias_from(draw_rate);
}

void EventSampler::run(uint64_t seed, std::span<const uint32_t> counts, const uint32_t* given, uint32_t* events,
                       double* log_ratio, uint64_t* rows, unsigned threads) const {
    const uint64_t shots = counts.size(), words = layout_.words;
    std::vector<uint64_t> begin((shots + kMaxChunk - 1) / kMaxChunk + 1, 0);  // first event of each chunk
    for (uint64_t i = 0; i < shots; i++) begin[i / kMaxChunk + 1] += counts[i];
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    if (!given && begin.back() > 0 && !(total_draw_rate_ > 0))
        throw std::invalid_argument("the fault table has no columns to draw events from");

    struct Scratch {
        std::vector<uint32_t> event;
        std::vector<uint64_t> stamp;
        uint64_t epoch = 0;
    };
    parallel_for(
        begin.size() - 1, threads, [] { return Scratch{}; },
        [&](Scratch& s, uint64_t i) {
            const uint64_t from = i * kMaxChunk, n = std::min(kMaxChunk, shots - from), total = begin[i + 1] - begin[i];
            const uint32_t* count = counts.data() + from;
            uint64_t st[4];
            seed_state(seed, given ? Stream::kRender : Stream::kEvents, i, st);
            s.event.resize(total);
            if (given) std::copy_n(given + begin[i], total, s.event.begin());
            else if (total) scaler_draw(st, event_.slots.data(), s.event.data(), event_.shift, 0, total);
            if (events) std::copy_n(s.event.begin(), total, events + begin[i]);
            if (log_ratio) log_ratios_.sum({count, n}, s.event.data(), log_ratio + from);
            if (!rows) return;
            if (groups_) {
                s.stamp.resize(groups_ + size_t{1}, 0);
                scaler_dedupe(count, group_.data(), s.stamp.data(), s.event.data(), n, s.epoch, null_);
                s.epoch += n;
            }
            uint64_t* out = rows + from * words;
            std::memset(out, 0, n * words * sizeof(uint64_t));
            apply(count, s.event.data(), columns_, out, n, words);
            background_.add(st, n, out);
        });
}

void EventSampler::sample(uint64_t seed, std::span<const uint32_t> counts, uint32_t* events, double* log_ratio,
                          uint64_t* rows, unsigned threads) const {
    run(seed, counts, nullptr, events, log_ratio, rows, threads);
}

void EventSampler::render(uint64_t seed, std::span<const uint32_t> counts, std::span<const uint32_t> events,
                          uint64_t* rows, unsigned threads) const {
    uint64_t total = 0;
    for (uint32_t c : counts) total += c;
    if (total != events.size()) throw std::invalid_argument("the counts do not add up to the number of events");
    for (uint32_t e : events)
        if (e > null_) throw std::invalid_argument("event out of range");
    run(seed, counts, events.data(), nullptr, nullptr, rows, threads);
}

std::vector<uint32_t> poisson_counts(double mean, uint64_t shots, uint64_t seed) {
    const Alias table = poisson_table(mean);
    std::vector<uint32_t> n(shots);
    uint64_t st[4];
    seed_state(seed, Stream::kCounts, 0, st);
    scaler_draw(st, table.slots.data(), n.data(), table.shift, table.lo, shots);
    return n;
}

}  // namespace scaler
