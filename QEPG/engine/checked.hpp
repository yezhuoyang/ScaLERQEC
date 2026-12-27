// Minimum-weight matching whose answers are proved one by one.
#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "matching.hpp"
#include "riscv.hpp"

namespace scaler {

// Edge i joins from[i] and to[i], or from[i] and the boundary if to[i] = detectors. It has the given weight below 2^31, and flips the
// observables whose bits are set in flips[i].
struct MatchingGraph {
    uint32_t detectors, observables;
    std::span<const uint32_t> from, to, weight, flips;
};

// The tables of a matching graph in the memory of a program, from the address `start` on: `image` in Certified.lean. The syndrome and
// the proposal come after them.
class MatchingTables {
  public:
    MatchingTables(const MatchingGraph& graph, size_t start);

    // The address after the tables, and after a syndrome and a proposal.
    size_t words() const { return start_ + tables_.size(); }
    size_t end(std::span<const uint32_t> fired, std::span<const uint32_t> proposal) const { return words() + 1 + fired.size() + proposal.size(); }

    void write(std::vector<uint32_t>& memory) const;  // the tables, for the empty syndrome
    void fill(std::vector<uint32_t>& memory, std::span<const uint32_t> fired, std::span<const uint32_t> proposal) const;
    // Undo what the program has done to them. If it has accepted, most of it is undone already.
    void restore(std::vector<uint32_t>& memory, bool accepted) const;

    // The two places with twice the weight of an edge.
    std::array<size_t, 2> places(uint32_t edge) const { return {start_ + 8 + 4 * size_t{edge} + 2, words() - edges_ + edge}; }

  private:
    size_t start_, detectors_, edges_, fired_;  // fired_: where the table of the syndrome starts
    std::vector<uint32_t> tables_;
};


// `Matching` proposes errors, together with hills that prove that no other errors weigh less. A program for `Processor` judges the
// proposal, and only what it accepts is an answer. The program is proved in the Lean library DecoderProof: Checker.lean has the program,
// and `certified_runs` and `certified_minWeight` in Certified.lean say that its answers have minimum weight, whatever is proposed.
class CheckedMatching {
  public:
    CheckedMatching(const MatchingGraph& graph, std::span<const uint32_t> code);

    // Decodes bit-packed syndromes. The answer for a shot is only valid if its verdict is `Processor::accepted`. `steps` gets the
    // number of instructions of the program.
    void decode(const uint8_t* det, uint8_t* obs, uint8_t* verdict, uint64_t* steps, uint64_t shots, unsigned threads) const;

    // What `Matching` proposes for a syndrome, in the words that the program reads: the number of hills; for each hill the number of its
    // detectors, its top, and each detector with its height; the number of edges, and the edges.
    std::vector<uint32_t> propose(const uint8_t* det) const;

    // The whole memory at the start of the program.
    std::vector<uint32_t> image(const uint8_t* det, std::span<const uint32_t> proposal) const;

    uint32_t detectors() const { return detectors_; }
    uint32_t observables() const { return observables_; }

    static constexpr uint32_t longest = 1u << 24;  // words of a proposal, at most: `long` in Certified.lean

  private:
    struct Worker;
    uint32_t detectors_, observables_;
    Matching matching_;
    MatchingTables tables_;
    Processor processor_;
};

// If the errors of the first pass contain the edge `cause`, the edge `edge` costs at most `weight` in the second pass.
struct MatchingRule {
    uint32_t cause, edge, weight;
};

// The rules, sorted by their causes: those for the edge e are first[e] <= k < first[e + 1].
struct MatchingRules {
    MatchingRules(std::vector<MatchingRule> rules, size_t edges);
    std::vector<MatchingRule> list;
    std::vector<uint32_t> first;
};

// Matching in two passes, with new weights for the second one. One program judges both proposals and changes the weights in between:
// `twice` in Correlated.lean, where `corrected_runs` and `corrected_twoPass` are about its answers.
class CheckedCorrelated {
  public:
    CheckedCorrelated(const MatchingGraph& graph, std::vector<MatchingRule> rules, std::span<const uint32_t> code);

    // As in `CheckedMatching`, with a proposal for each pass.
    void decode(const uint8_t* det, uint8_t* obs, uint8_t* verdict, uint64_t* steps, uint64_t shots, unsigned threads) const;
    std::array<std::vector<uint32_t>, 2> propose(const uint8_t* det) const;
    std::vector<uint32_t> image(const uint8_t* det, const std::array<std::vector<uint32_t>, 2>& proposals) const;

    uint32_t detectors() const { return detectors_; }
    uint32_t observables() const { return observables_; }
    uint32_t longest() const { return longest_; }  // words of a proposal, at most: `long` in Correlated.lean

  private:
    struct Worker;
    uint32_t detectors_, observables_, longest_;
    std::vector<int64_t> weight_;  // twice the weight of each edge
    MatchingRules rules_;
    Matching matching_;
    MatchingTables one_, two_;
    Processor processor_;
    std::vector<uint32_t> memory_;  // all tables, for the empty syndrome
};

}  // namespace scaler
