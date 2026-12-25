// The fault table: everything the samplers need to know about a noisy Clifford circuit.
#pragma once
#include <cstdint>
#include <vector>

namespace scaler {

// Sets of output bits, stored back to back. Set i is bits[start[i]] .. bits[start[i+1]-1].
struct BitSets {
    std::vector<uint64_t> start{0};
    std::vector<uint32_t> bits;
    size_t size() const { return start.size() - 1; }
};

// The law of one shot's flips, relative to the noiseless circuit. Output bit i < detectors is
// detector i; bit detectors + j is observable j. A shot is the XOR of
//   * `constant`;
//   * each coin set, independently with probability 1/2;
//   * for every column c with group[c] == 0: columns[c], N_c times, with N_c ~ Poisson(rate[c]);
//   * for every group g >= 1: the first event of a Poisson process whose events are the columns of
//     g with their rates (nothing if there is no event).
// All of these are independent. A Poisson event count matters only through its parity, so a fault of
// probability p < 1/2 is the column with rate -log(1 - 2p) / 2.
struct FaultTable {
    uint32_t detectors = 0;
    uint32_t observables = 0;
    BitSets columns;
    std::vector<double> rate;
    std::vector<uint32_t> group;
    uint32_t groups = 0;  // group numbers are 1 .. groups
    BitSets coins;
    std::vector<uint32_t> constant;
};

}  // namespace scaler
