// Alias tables with integer weights, in the layout that the kernels read (scaler_kernel.h).
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace scaler {

// A table has 2^k slots, 1 <= k <= 23. One random word picks slot s with its top k bits; the outcome
// is s if the word's low 40 bits are below the slot's threshold, else the slot's alias.
struct Alias {
    std::vector<uint64_t> slots;  // threshold << 24 | alias
    uint32_t shift = 63;          // 64 - k
    uint64_t lo = 0;              // the kernels add this to the outcome
};

inline constexpr uint64_t kSlotWeight = uint64_t{1} << 40;
inline constexpr uint64_t kAliasMask = (uint64_t{1} << 24) - 1;
inline constexpr int kMaxBits = 23;

// Integers proportional to w that sum to exactly 2^(k+40). Positive weights stay positive.
inline std::vector<uint64_t> integer_weights(std::span<const double> w, int k) {
    const double total = std::ldexp(1.0, k + 40);
    double sum = 0;
    for (double x : w) {
        if (!(x >= 0) || std::isinf(x)) throw std::invalid_argument("weights must be finite and non-negative");
        sum += x;
    }
    if (!(sum > 0) || std::isinf(sum)) throw std::invalid_argument("weights must have a positive finite sum");
    std::vector<uint64_t> a(w.size());
    uint64_t used = 0;
    size_t largest = 0;
    for (size_t i = 0; i < w.size(); i++) {
        a[i] = w[i] > 0 ? static_cast<uint64_t>(std::max(1.0, std::nearbyint(w[i] / sum * total))) : 0;
        used += a[i];
        if (a[i] > a[largest]) largest = i;
    }
    const uint64_t rest = (uint64_t{1} << (k + 40)) - used;  // wraps if `used` is too large
    a[largest] += rest;
    if (a[largest] == 0 || a[largest] > (uint64_t{1} << (k + 40))) throw std::runtime_error("cannot round weights");
    return a;
}

// The table in which outcome c has probability a[c] / 2^(k+40), exactly.
inline Alias alias_table(const std::vector<uint64_t>& a, int k) {
    const size_t slots = size_t{1} << k;
    if (k < 1 || k > kMaxBits || a.size() > slots) throw std::invalid_argument("too many outcomes for an alias table");
    std::vector<uint64_t> rest(a);
    rest.resize(slots, 0);
    Alias t;
    t.shift = static_cast<uint32_t>(64 - k);
    t.slots.resize(slots);
    std::vector<uint32_t> small, large;
    for (uint32_t s = 0; s < slots; s++) (rest[s] < kSlotWeight ? small : large).push_back(s);
    while (!small.empty()) {
        if (large.empty()) throw std::logic_error("alias weights do not sum to 2^(k+40)");
        const uint32_t s = small.back(), l = large.back();
        small.pop_back();
        t.slots[s] = rest[s] << 24 | l;
        rest[l] -= kSlotWeight - rest[s];
        if (rest[l] < kSlotWeight) {
            large.pop_back();
            small.push_back(l);
        }
    }
    for (uint32_t l : large) t.slots[l] = l;  // threshold 0: always the alias, which is l itself

    // Check the result instead of trusting the construction: add up what every slot gives.
    std::vector<uint64_t> got(slots, 0);
    for (size_t s = 0; s < slots; s++) {
        const uint64_t threshold = t.slots[s] >> 24;
        got[s] += threshold;
        got[t.slots[s] & kAliasMask] += kSlotWeight - threshold;
    }
    for (size_t s = 0; s < slots; s++)
        if (got[s] != (s < a.size() ? a[s] : 0)) throw std::logic_error("alias table is not exact");
    return t;
}

inline int bits_for(size_t outcomes) { return std::max(1, static_cast<int>(std::bit_width(outcomes - 1))); }

// A table over 0 .. w.size()-1 with probabilities proportional to w.
inline Alias alias_from(std::span<const double> w, int min_bits = 1) {
    const int k = std::max(min_bits, bits_for(std::max<size_t>(w.size(), 1)));
    if (k > kMaxBits) throw std::invalid_argument("too many outcomes for an alias table");
    return alias_table(integer_weights(w, k), k);
}

// Poisson(mean), cut off where the probability has dropped to 1e-18 of its maximum.
inline Alias poisson_table(double mean) {
    if (!(mean >= 0) || mean > 1e9) throw std::invalid_argument("Poisson mean out of range");
    // Walk outwards from the mode, so that rounding errors stay near machine precision.
    const uint64_t mode = static_cast<uint64_t>(mean);
    std::vector<double> up{1.0}, down;
    for (uint64_t n = mode + 1; up.back() > 1e-18; n++) up.push_back(up.back() * mean / static_cast<double>(n));
    double p = 1.0;
    for (uint64_t n = mode; n > 0 && p > 1e-18; n--) down.push_back(p *= static_cast<double>(n) / mean);
    std::vector<double> w(down.rbegin(), down.rend());
    w.insert(w.end(), up.begin(), up.end());
    // At least 2^12 slots, so that probabilities are multiples of 2^-52 or finer.
    Alias t = alias_from(w, 12);
    t.lo = mode - down.size();
    return t;
}

}  // namespace scaler
