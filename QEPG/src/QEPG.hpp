// What every single fault flips, found by one backward pass over the circuit.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "clifford.hpp"

namespace QEPG {

// A set of outputs, sorted, without duplicates. Detector i is number i, observable j is number detectors + j.
using Outputs = std::vector<uint32_t>;

void flip(Outputs& set, std::span<const uint32_t> other);  // set ^= other

class Graph {
  public:
    // Throws std::invalid_argument if a detector or observable is random even without noise. Then "flipped" has no
    // meaning, and the text usually has a mistake.
    explicit Graph(clifford::Circuit circuit);

    const clifford::Circuit& circuit() const { return circuit_; }

    // The outputs that an X or a Z error at a site flips. A Y error flips those that are in one of the two sets.
    std::span<const uint32_t> flips_x(uint32_t site) const { return row(2 * (circuit_.sites.size() - site) - 2); }
    std::span<const uint32_t> flips_z(uint32_t site) const { return row(2 * (circuit_.sites.size() - site) - 1); }

    // Calls visit(output) for the outputs that the event 4 * site + (1, 2, 3 for X, Y, Z) flips. For Y an output can
    // come twice, which cancels.
    template <class Visit>
    void for_each_flip(uint32_t event, Visit&& visit) const {
        if (event % 4 != 3) for (uint32_t out : flips_x(event / 4)) visit(out);
        if (event % 4 != 1) for (uint32_t out : flips_z(event / 4)) visit(out);
    }

  private:
    std::span<const uint32_t> row(size_t r) const { return {bits_.data() + start_[r], start_[r + 1] - start_[r]}; }

    clifford::Circuit circuit_;
    // Rows in the order of the backward pass: X and Z of the last site, X and Z of the site before it, ...
    std::vector<size_t> start_{0};
    std::vector<uint32_t> bits_;
};

}  // namespace QEPG
