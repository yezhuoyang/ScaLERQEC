// Samplers for the law described by a FaultTable. All random choices are made inside the kernels of
// scaler_kernel.h, which are printed from verified Lean terms; this file only arranges their tables.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "alias.hpp"
#include "faults.hpp"

namespace scaler {

// Shots are drawn in chunks. A chunk's random stream depends only on the seed and the chunk's index,
// so results do not depend on the number of threads.
inline constexpr uint64_t kMaxChunk = 1024;  // except for long rows, see Sampler::Sampler

// A shot is a row of 64-bit words: detector i is bit i, observable j is bit 8 * det_bytes + j. The same rows are read as bytes.
static_assert(std::endian::native == std::endian::little);
struct Layout {
    uint32_t det_bytes = 0, obs_bytes = 0, words = 1;
    Layout() = default;
    Layout(uint32_t detectors, uint32_t observables) {
        if (uint64_t{detectors} + observables > uint64_t{1} << 31)
            throw std::invalid_argument("too many detectors and observables");
        det_bytes = (detectors + 7) / 8;
        obs_bytes = (observables + 7) / 8;
        words = std::max<uint32_t>(1, (det_bytes + obs_bytes + 7) / 8);
    }
};

// Columns in kernel form: column c XORs mk[c*stride + j] into word wd[c*stride + j] of the row.
struct Packed {
    uint32_t stride = 0;
    std::vector<uint32_t> wd;
    std::vector<uint64_t> mk;
};

// What all samplers share: coins and constant flips, which do not depend on the fault events.
class Background {
  public:
    Background(const FaultTable& table, const Layout& layout);
    void add(uint64_t st[4], uint64_t shots, uint64_t* rows) const;
    bool empty() const { return coins_.empty() && constant_.empty(); }

  private:
    struct Coins {
        Alias pick;
        Packed columns;
    };
    uint32_t words_;
    std::vector<Coins> coins_;
    std::vector<uint64_t> constant_;  // empty, or one row
};

// Plain Monte Carlo.
class Sampler {
  public:
    explicit Sampler(const FaultTable& table);
    const Layout& layout() const { return layout_; }
    uint64_t chunk_shots() const { return chunk_; }
    size_t blocks() const { return blocks_.size(); }
    size_t steps() const { return steps_.size(); }

    // Shots first .. first + shots - 1 of the stream `seed`; `first` is a multiple of chunk_shots().
    void rows(uint64_t seed, uint64_t first, uint64_t shots, uint64_t* out, unsigned threads) const;
    // The same shots, as separate bit-packed detector and observable arrays.
    void bytes(uint64_t seed, uint64_t first, uint64_t shots, uint8_t* det, uint8_t* obs, unsigned threads) const;
    // The same shots, but only the rows that are not zero, in order.
    std::vector<uint64_t> nonzero_rows(uint64_t seed, uint64_t first, uint64_t shots, unsigned threads) const;

  private:
    struct Block {
        Alias count, event;
        Packed columns;
    };
    struct Groups {
        Alias count, event;
        Packed columns;
        std::vector<uint32_t> group;
        uint32_t groups = 0;
    };
    struct Step {
        size_t first, last;  // its blocks
    };
    struct Scratch;
    uint32_t window() const { return width_ + layout_.words - body_; }
    void draw(const Step& step, uint64_t st[4], uint64_t* rows) const;
    template <class Put>
    void chunk(uint64_t seed, uint64_t index, Scratch& scratch, const Put& put) const;
    template <class Emit>
    void for_chunks(uint64_t seed, uint64_t first, uint64_t shots, unsigned threads, const Emit& emit) const;

    Layout layout_;
    uint64_t chunk_ = kMaxChunk;
    uint32_t body_, step_, width_;  // in words, see `chunk`
    std::vector<Block> blocks_;
    std::vector<Step> steps_;
    Groups grouped_;
    Background background_;
};

// The logarithm of rate / draw rate for every column, and the sums of it over the events of a shot.
class LogRatios {
  public:
    LogRatios() = default;
    LogRatios(std::span<const double> rate, std::span<const double> draw_rate);
    // Shot i has counts[i] of the events, and its sum goes to out[i].
    void sum(std::span<const uint32_t> counts, const uint32_t* event, double* out) const;

  private:
    std::vector<uint64_t> ratio_;  // fixed point, 32 fractional bits, two's complement
    uint64_t largest_ = 0;         // the largest absolute value among them
};

// Sampling with explicit fault events: shot i has counts[i] events, drawn independently with
// probabilities proportional to `rate`. With counts ~ Poisson(sum of rates) this is again the law of
// the table with those rates.
class EventSampler {
  public:
    // `draw_rate` replaces the table's own rates in the draws; empty means the table's rates.
    explicit EventSampler(const FaultTable& table, std::span<const double> draw_rate = {});
    const Layout& layout() const { return layout_; }
    double total_rate() const { return total_rate_; }
    double total_draw_rate() const { return total_draw_rate_; }

    // Draws the events of all shots. The random words depend on the seed, not on the counts, so that shots of two calls
    // are independent only if their seeds differ. Any output may be null:
    //   events:    the columns drawn, shot after shot (sum of counts entries);
    //   log_ratio: per shot, the sum over its events of log(table rate / draw rate);
    //   rows:      the shots.
    void sample(uint64_t seed, std::span<const uint32_t> counts, uint32_t* events, double* log_ratio,
                uint64_t* rows, unsigned threads) const;
    // The shots with exactly the given events. Coins are drawn from the stream `seed`.
    void render(uint64_t seed, std::span<const uint32_t> counts, std::span<const uint32_t> events, uint64_t* rows,
                unsigned threads) const;

  private:
    void run(uint64_t seed, std::span<const uint32_t> counts, const uint32_t* given, uint32_t* events,
             double* log_ratio, uint64_t* rows, unsigned threads) const;

    Layout layout_;
    double total_rate_ = 0, total_draw_rate_ = 0;
    uint32_t null_ = 0;  // number of columns; also the index of an extra, empty column
    Alias event_;
    Packed columns_;
    std::vector<uint32_t> group_;
    uint32_t groups_ = 0;
    LogRatios log_ratios_;
    Background background_;
};

// Independent Poisson(mean) counts.
std::vector<uint32_t> poisson_counts(double mean, uint64_t shots, uint64_t seed);

}  // namespace scaler
