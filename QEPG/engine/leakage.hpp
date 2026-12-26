// Exact sampling of Clifford circuits in which qubits leak out of the computational space.
//
// What leaks, and when it comes back, is a classical process that never depends on the quantum state.
// Given that process, a shot is the noiseless circuit with a few changes: gates that were skipped
// because an operand was leaked, and qubits that were set to |0> or |1> when they came back. Nearly
// always the effect of these changes is a set of coins and flips that is known in advance for every
// place of the circuit, so that a shot costs a few table lookups. leakage.cpp explains when that is
// exact, and what happens otherwise.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "alias.hpp"
#include "sampler.hpp"

namespace scaler {

// Pauli operators i^phase X^x Z^z on many qubits: for every segment (see below) the images of X and of Z.
struct Images {
    size_t words = 1;            // of x, and of z
    std::vector<uint64_t> bits;  // x and z of the image of X, then of the image of Z
    std::vector<uint8_t> phase;  // of the image of X, then of the image of Z
};

// What LEVEL_TRANSITION[name] does to a leaked qubit: with these probabilities it returns as |0> or as
// |1>; otherwise it stays leaked. Qubits that are not leaked are left alone.
struct Repump {
    double to_zero = 0, to_one = 0;
};

// The primary events of a shot are the Pauli errors and the leaks: independent Poisson processes, or
// exclusive groups of them, as in FaultTable. Everything else that is random (where a leaked qubit
// returns, what it does to its partners, how it reads out) is drawn given the events, and each of these
// numbers belongs to a place in the circuit. Seeds, rows and `first` are as in Sampler.
//
// Output bits are relative to the noiseless shot in which every random result is 0 (before an inversion by
// '!'), one after the other as they are written. Which shot it is matters only for outputs that are random
// without noise. For these, Stim's reference sample can be another one: it takes the targets of an MX or MY
// in the order of the qubits.
class LeakageSampler {
  public:
    static constexpr uint32_t kNobody = UINT32_MAX;
    struct Origin {         // of a primary event
        uint32_t line;      // of the circuit
        uint32_t qubit[2];  // the first two; kNobody if there is none
        uint8_t pauli[2];   // on these qubits: 1 X, 2 Z, 3 Y, 0 none
    };
    struct Law {
        std::vector<uint64_t> rows;
        int path = 0;  // 0: no leak, 1: the static rule, 2: the general algorithm
    };

    // `leaked_one` is the probability that a leaked qubit reads 1 (before an inversion by '!'). `draw_rate`
    // replaces the rates in sample_events; empty means the true rates.
    LeakageSampler(std::string_view text, const std::map<std::string, Repump>& repumps, double leaked_one = 0.5,
                   std::span<const double> draw_rate = {});

    const Layout& layout() const { return layout_; }
    uint64_t chunk_shots() const { return chunk_; }
    double total_rate() const { return total_rate_; }
    double total_draw_rate() const { return total_draw_rate_; }

    // The primary events: first the leaks, then the errors, each in the order of the circuit.
    uint32_t leaks() const { return leaks_; }
    const std::vector<double>& rate() const { return rate_; }
    const std::vector<uint32_t>& group() const { return group_; }
    const std::vector<Origin>& origin() const { return origin_; }
    uint32_t choices() const { return choices_; }  // see law()

    // Plain Monte Carlo.
    void bytes(uint64_t seed, uint64_t first, uint64_t shots, uint8_t* det, uint8_t* obs, unsigned threads) const;
    // Shot i has counts[i] primary events. The outputs are those of EventSampler::sample, and none may be null. The rows are
    // those of render() with the seeds shot_seeds(seed, counts.size()). Two calls with the same seed are not independent,
    // whatever the counts.
    void sample_events(uint64_t seed, std::span<const uint32_t> counts, uint32_t* events, double* log_ratio,
                       uint64_t* rows, unsigned threads) const;
    // Shot i has exactly the given events; everything else is a function of them and of seeds[i].
    void render(std::span<const uint32_t> counts, std::span<const uint32_t> events, std::span<const uint64_t> seeds,
                uint64_t* rows, unsigned threads) const;
    static std::vector<uint64_t> shot_seeds(uint64_t seed, uint64_t shots);

    // For tests: the law of a shot with the given events and the given classical choices. The shot is
    // the first of `rows` XOR a uniformly random element of the span of the others. choices[i] belongs
    // to the i-th LEVEL_TRANSITION target (0 stays leaked, 1 returns as |0>, 2 as |1>),
    // LEAKAGE_INTERACTION pair (1 X, 2 Y, 3 Z, 0 nothing; plus 4 if the partner leaks as well) or,
    // unless leaked_one is 1/2, measured qubit (what it reads), in the order of the circuit; it matters
    // only if the shot gets there. `general` forces the general algorithm.
    Law law(std::span<const uint32_t> events, std::span<const uint8_t> choices, bool general) const;

  private:
    // A cell is a Pauli operator on one qubit during one segment of its time line: 4 * segment + Pauli
    // (1 X, 2 Z, 3 Y). Segments end where a qubit is coupled to something else, measured or reset.
    // Measurement results count as qubits, with one segment each.
    struct Part {  // of an event: a Pauli error on up to two cells (0: none), or a leak
        uint32_t time = 0;
        uint32_t qubit = kNobody, other = kNobody;  // it does not happen if one of these is leaked
        uint32_t next = 0;                          // in parts_, the next part of the event, if there is one
        uint32_t column = 0;                        // the outputs that it flips
        std::array<uint32_t, 2> cell{};             // for a leak: the first site that the qubit comes to
    };
    struct Site {  // something that happens to a qubit if it is leaked at that time
        enum Kind : uint8_t { kReset, kRepump, kReadout, kBiasedReadout, kHerald, kGate, kProduct, kPartner };
        enum Rule : uint8_t { kNothing, kFixed, kCoins };
        uint32_t time;
        Kind kind;
        Rule rule = kNothing;         // what it does in the static rule
        uint8_t gate = 0;             // kGate: index into scaler_gates
        bool negative = false;        // the operator is minus the product of cell[0] and, for kGate, cell[1]
        bool alone = false;           // kGate: the operator acts on the leaked operand alone
        bool value = false;           // kFixed: whether the multiplier is -1 without noise. kCoins: whether it is minus the coin
        uint32_t run = 0;             // kCoins: the first site of its run, whose coin decides
        uint32_t since = 0;           // kFixed: errors before this time do not change the value
        uint32_t other = kNobody;     // the partner; for kProduct an index into products_
        std::array<uint32_t, 4> cell{};
        uint32_t choice = 0, odds = 0;
        std::array<uint64_t, 2> sketch{};  // of the multipliers
    };
    struct Product {  // a gate SPP or SPP_DAG
        std::vector<uint32_t> qubits, cells;
        bool negative = false;
    };
    struct Gauge {  // an output that is random without noise
        uint32_t bit;                   // in a row
        std::vector<uint32_t> records;  // the cells of Z on its measurement results
        bool reference = false;         // its value in the noiseless reference shot
    };
    struct Scratch;
    struct Builder;

    template <class Source>
    void shot(const uint32_t* events, uint32_t count, bool general, Source& random, Scratch& s, uint64_t* row) const;
    template <class Source>
    void follow_leaks(Source& random, Scratch& s) const;
    template <class Source>
    void static_rule(Source& random, Scratch& s) const;
    template <class Source>
    void general_rule(Source& random, Scratch& s, uint64_t* row) const;
    template <class Source>
    void add_gauge_coins(Source& random, Scratch& s) const;
    template <class MakeSource>
    void render_chunk(const uint32_t* counts, uint64_t shots, bool general, const MakeSource& source, Scratch& s,
                      uint64_t* rows) const;
    void check_events(std::span<const uint32_t> events) const;

    Layout layout_;
    uint64_t chunk_ = kMaxChunk;

    std::vector<double> rate_;
    std::vector<uint32_t> group_;
    std::vector<Origin> origin_;
    uint32_t leaks_ = 0, groups_ = 0, choices_ = 0;
    std::vector<Part> parts_;  // the first part of every event, then one that does nothing, then all others
    std::vector<Part> certain_leaks_, certain_flips_;  // happen in every shot
    uint32_t certain_column_ = 0;
    double total_rate_ = 0, total_draw_rate_ = 0;
    Alias count_, event_, draw_event_;
    LogRatios log_ratios_;

    std::vector<Site> sites_;           // qubit by qubit, in the order of time, with a last one at the end of time
    std::vector<uint32_t> site_start_;  // per qubit, and the end
    std::vector<Product> products_;
    std::vector<std::array<double, 4>> odds_;

    Packed columns_;                // column 0 is empty
    std::vector<uint32_t> column_;  // per cell
    Images images_;                 // at the start of the circuit, on its virtual qubits

    std::vector<Gauge> gauges_;
    std::vector<uint32_t> gauge_columns_;  // the static rule adds a random subset of these
};

}  // namespace scaler
