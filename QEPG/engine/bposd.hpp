// Belief propagation with ordered statistics decoding (BP+OSD) for any set of errors, 16 shots at a time.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "faults.hpp"

namespace scaler {

// All arithmetic is in integers. So the prediction for a syndrome depends on nothing but the syndrome: not on the processor,
// the number of threads or the other shots.
class BpOsd {
  public:
    // What makes the first solution of ordered statistics decoding lighter:
    //   kSearch: flips of one error, or of two among the best ones, as long as this works;
    //   kCombinations: at most one such flip (OSD-CS). Two are taken among the first errors in the order of the beliefs;
    //   kExhaustive: the best set of flips among the first errors in this order (OSD-E). With order = 0, it is OSD-0.
    // kNone: there is no such decoding, and a shot that belief propagation does not explain has no answer.
    enum class Osd : uint32_t { kSearch, kCombinations, kExhaustive, kNone };

    struct Options {
        std::vector<uint32_t> iterations;  // of belief propagation, at most, for each start
        std::vector<double> scale;         // factor of the messages, for each start; 0 means 1 - 2^-k in iteration k
        uint32_t order = 20;               // the search flips single errors, and pairs among so many
        uint32_t further = 0;              // pivots that are added after the syndrome is explained, at most; they make more errors candidates
        bool parallel = false;             // all checks send their messages at once, instead of one after another
        Osd osd = Osd::kSearch;
        bool avx2 = true;                  // false: do without AVX2 even if the processor has it
    };

    // Error j flips the output bits errors.bits[errors.start[j]] ..., in ascending order and with probability[j] <= 1/2:
    // bit i < detectors is detector i, bit detectors + k is observable k. The errors are sorted by their first detector.
    BpOsd(uint32_t detectors, uint32_t observables, const BitSets& errors, std::span<const double> probability, Options options);

    // Predicts the observables for bit-packed syndromes. Throws std::invalid_argument if no errors explain one of them.
    // With `weight`, it writes there the weight of the errors that it found for each shot, the sum of log((1 - p) / p) in units of 2^-20,
    // or -1 if no errors explain the syndrome, and does not throw.
    void decode(const uint8_t* det, uint8_t* obs, uint64_t shots, unsigned threads, int64_t* weight = nullptr) const;

    uint32_t detectors() const { return detectors_; }
    uint32_t observables() const { return observables_; }

  private:
    struct Lanes;
    struct LanesAvx2;
    template <class L>
    struct Search;
    template <class L>
    struct Worker;
    template <class L>
    void run(const uint8_t* det, uint8_t* obs, uint64_t shots, unsigned threads, int64_t* weight) const;

    uint32_t detectors_, observables_, columns_;
    Options options_;
    // In sparse form: the errors ("columns") of each detector ("check"), and the checks and the observables of each column.
    std::vector<uint32_t> check_start_, check_columns_;
    std::vector<uint32_t> column_start_, column_checks_;
    std::vector<uint32_t> flip_start_, flips_;
    std::vector<uint32_t> first_start_;         // the columns first_start_[c] <= j < first_start_[c + 1] have c as their first check
    uint32_t widest_ = 0;                       // the most columns of a check
    uint32_t checks_with_columns_ = 0;
    std::vector<int16_t> prior_;                // log((1 - p) / p) of each column in units of 1/64
    std::vector<int16_t> limit_;                // of each column: the largest message to it
    std::vector<int32_t> weight_;               // the same in units of 2^-20
    std::vector<std::vector<uint32_t>> order_;  // of the checks, for each start
};

}  // namespace scaler
