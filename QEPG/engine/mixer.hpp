// The probabilities of all patterns of a few bits, while independent faults flip them one after the other, and while bits come and go.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace scaler {

class Mixer {
public:
    static constexpr unsigned MOST = 40;

    // One pattern without bits, which has probability 1. There will be `expected` bits at the same time: with memory for all of them, nothing is moved when bits come.
    explicit Mixer(unsigned expected = 0);

    unsigned bits() const { return bits_; }
    const std::vector<double>& values() const { return p_; }

    // `count` new highest bits, which are 0.
    void grow(unsigned count);

    // Keep the patterns in which this bit has this value, and forget the bit. The bits above it move down by one.
    void close(unsigned bit, bool value);

    // For every i in turn, a fault flips the bits masks[i] with probability odds[i].
    void mix(std::span<const uint64_t> masks, std::span<const double> odds, unsigned threads);

    // At most one of these faults happens: number i with probability odds[i].
    void choose(std::span<const uint64_t> masks, std::span<const double> odds);

    // Other patterns: values.size() must be a power of two.
    void assign(std::vector<double> values);

    // The same bits, but all probabilities are 0.
    Mixer empty_copy() const;

    // The two belong to the values 0 and 1 of one more bit. A fault flips it and the bits of `mask` with probability `odds`.
    void exchange(Mixer& other, uint64_t mask, double odds);

private:
    void check(std::span<const uint64_t> masks, std::span<const double> odds) const;

    std::vector<double> p_;
    unsigned bits_ = 0;
};

}  // namespace scaler
