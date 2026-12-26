// Exact sampling of circuits of Clifford gates and a few T gates or other rotations, with
// measurements, feedback, noise and leakage.
//
// The state is U (|phi> (x) |0...0>). U is a Clifford operation, stored as the images U^-1 P U of the
// physical Paulis P; phi is the state vector of the k "active" ones among the virtual qubits that U
// acts on. Clifford gates and Pauli errors change only U. A rotation about P acts on phi as the
// rotation about U^-1 P U, and makes one more qubit active if that flips a dormant one. It waits until
// a measurement depends on it. A measurement is either a fair coin that does not touch phi, or it makes
// one active qubit dormant again.
//
// Without leakage all of this except the signs of the Paulis, the random outcomes and phi is the same
// in every shot. So it is done once, and a shot is a few table lookups and the operations on phi. Most
// shots do not even need phi: the probabilities of its outcomes are known from earlier shots.
//
// The measurements need not be made in the order of the circuit. Those that commute are made in the order
// that keeps the fewest qubits active. If that is not enough, all results are copied to more qubits, and
// these are measured at the end, where all measurements commute ("deferred" measurements).
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sampler.hpp"

namespace scaler {

// Output bits are raw parities of measurement results, not flips: without noise the results of such
// circuits are random, so there is nothing to compare them with.
class NearCliffordSampler {
  public:
    // Levels of a qubit: 0 and 1, leaked from 0, leaked from 1, lost.
    static constexpr uint32_t kLevels = 5;

    struct Options {
        // LEVEL_TRANSITION[name]: transitions[name][to][from] is the probability to jump from one level
        // to another. The rest of each column is the probability that nothing happens.
        std::map<std::string, std::vector<std::vector<double>>> transitions;
        std::array<double, 3> leaked_readout{0.5, 0.5, 0.5};  // probability to read 1 in the levels 2, 3, 4
        bool reset_restores_lost = false;
        uint32_t max_active = 20;  // a circuit that needs more active qubits is refused
        // Defer all measurements to the end of the circuit? By default this is tried if more than 6 active qubits,
        // or more than max_active, are needed otherwise and the circuit is not long, and done if it takes fewer.
        // The law of the results is the same, but a noise event may then change results before it. Not possible with
        // leakage.
        std::optional<bool> defer;
        // A shot is abandoned as soon as one of these results or detectors is 1. Its row then has all
        // of these bits set, and no other bits.
        std::vector<uint32_t> postselect_records, postselect_detectors;
        std::vector<double> draw_rate;  // replaces the rates in sample_events; empty means the true rates
    };

    // A primary noise event. The number of events in a shot is Poisson distributed with mean total_rate().
    struct Event {
        double rate = 0;
        uint32_t group = 0;  // only the first event of each group > 0 counts
        uint32_t place = 0;  // equal for events that stem from the same target of the same instruction
        uint32_t line = 0;   // of the circuit
    };

    NearCliffordSampler(std::string_view circuit, const Options& options);
    ~NearCliffordSampler();

    // Detectors and observables lie in a row as in Sampler. Result m is bit record_offset() + m.
    const Layout& layout() const { return layout_; }
    uint32_t record_offset() const { return 8 * (layout_.det_bytes + layout_.obs_bytes); }
    uint32_t records() const { return records_; }
    uint32_t detectors() const { return detectors_; }
    uint32_t observables() const { return observables_; }

    uint64_t chunk_shots() const { return chunk_; }
    double total_rate() const { return total_rate_; }
    double total_draw_rate() const { return total_draw_rate_; }
    const std::vector<Event>& events() const;
    std::string describe(uint32_t event) const;  // such as "X3*Z4"
    // The largest number of active qubits in a shot without leakage; -1 if a shot can never be compiled.
    int active_qubits() const;
    // Whether a qubit jumps from 0 and from 1 with different probabilities. Such jumps are no events: their probabilities are
    // the same for every number of events.
    bool uneven_jumps() const;

    // Plain Monte Carlo. `first` is a multiple of chunk_shots().
    void bytes(uint64_t seed, uint64_t first, uint64_t shots, uint8_t* rec, uint8_t* det, uint8_t* obs,
               unsigned threads) const;
    // Shot i has counts[i] primary events. Outputs as in EventSampler::sample. The rows are those of
    // render() with the seeds shot_seeds(seed, 0, counts.size()). Two calls with the same seed are not independent,
    // whatever the counts.
    void sample_events(uint64_t seed, std::span<const uint32_t> counts, uint32_t* events, double* log_ratio,
                       uint64_t* rows, unsigned threads) const;
    // Shot i has exactly the given events. Everything else is a function of them and of seeds[i], where
    // every choice belongs to a place in the circuit. `general` simulates every shot gate by gate, as
    // shots with leakage are; the rows are the same.
    void render(std::span<const uint32_t> counts, std::span<const uint32_t> events, std::span<const uint64_t> seeds,
                uint64_t* rows, unsigned threads, bool general = false) const;
    static std::vector<uint64_t> shot_seeds(uint64_t seed, uint64_t first, uint64_t shots);

    // Shot i has exactly the given events. What is the probability that row bit bits[k] is values[i * bits.size() + k] for all k? The
    // measurements that decide these bits get the results that are wanted, one after the other, and the probabilities of these results
    // are multiplied. All other random results are functions of seeds[i]. So this is the exact probability if it does not depend on
    // them, as in circuits in which random signs of stabilizers are corrected or do not matter, and otherwise it is on average.
    // (Bits: detectors, observables from bit 8 * layout().det_bytes on, results from bit record_offset() on.) A sampler
    // with postselection gives up a shot too early for this.
    std::vector<double> chance(std::span<const uint32_t> counts, std::span<const uint32_t> events, std::span<const uint64_t> seeds,
                               std::span<const uint32_t> bits, std::span<const uint8_t> values, unsigned threads) const;

    // All possible rows of a shot with exactly the given events, and their probabilities. n random choices can lead to
    // 2^n courses of the shot: more than `limit` of them are refused (std::length_error).
    struct Law {
        std::vector<uint64_t> rows;
        std::vector<double> probability;
    };
    Law law(std::span<const uint32_t> events, bool general = false, uint64_t limit = UINT64_MAX) const;

    // What errors flip when they move through the Clifford gates of the circuit, whatever its other gates make of them. These others
    // are rotations exp(-i pi angle P / 2) about a Pauli product P. A column is a list of row bits (of detectors and observables only), and of numbers
    // record_offset() + k for the rotations k that the error meets as an operator that anticommutes with their P. Then the rotation
    // turns it into a superposition of itself and of its product with P. First the columns of all events, then those of the errors P after every
    // rotation. Not for circuits with leakage.
    struct Paths {
        std::vector<uint64_t> start{0};
        std::vector<uint32_t> bits;
        std::vector<uint32_t> place;  // of every rotation, among those of the events
        std::vector<double> angle;    // of every rotation
    };
    Paths paths() const;

  private:
    struct Impl;
    std::unique_ptr<const Impl> impl_;
    Layout layout_;
    uint32_t records_ = 0, detectors_ = 0, observables_ = 0;
    uint64_t chunk_ = kMaxChunk;
    double total_rate_ = 0, total_draw_rate_ = 0;
};

}  // namespace scaler
