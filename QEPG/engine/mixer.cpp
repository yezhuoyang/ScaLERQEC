#include "mixer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>

#include "parallel.hpp"

namespace scaler {

namespace {

constexpr unsigned LOW = 11;   // a block of 2^LOW patterns stays in the first cache
constexpr unsigned SPAN = 4;   // so many blocks, as a power of two, are worked on together
constexpr unsigned LANES = 8;  // neighbors that move together

// a[i] and b[i ^ far ^ S] belong together, for all i < size.
template <unsigned S>
void swap(double* a, double* b, uint64_t size, uint64_t far, double keep, double odd) {
    for (uint64_t i = 0; i < size; i += LANES) {
        double *x = a + i, *y = b + (i ^ far), other[LANES], mine[LANES];
        for (unsigned k = 0; k < LANES; k++) other[k] = y[k ^ S];
        for (unsigned k = 0; k < LANES; k++) mine[k] = keep * other[k] + odd * x[k];
        for (unsigned k = 0; k < LANES; k++) x[k] = keep * x[k] + odd * other[k];
        for (unsigned k = 0; k < LANES; k++) y[k] = mine[k ^ S];
    }
}

using Swap = void (*)(double*, double*, uint64_t, uint64_t, double, double);
constexpr std::array<Swap, LANES> swaps{swap<0>, swap<1>, swap<2>, swap<3>, swap<4>, swap<5>, swap<6>, swap<7>};

// The same inside one array of any size.
void exchange_within(double* a, uint64_t size, uint64_t mask, double keep, double odd) {
    const uint64_t top = std::bit_floor(mask);
    for (uint64_t start = 0; start < size; start += 2 * top)
        for (uint64_t i = start; i < start + top; i++) {
            const double x = a[i], y = a[i ^ mask];
            a[i] = keep * x + odd * y;
            a[i ^ mask] = keep * y + odd * x;
        }
}

// Faults whose masks reach only a small space of blocks, so that every such space can be done on its own.
struct Batch {
    struct Item {
        unsigned blocks;  // which of the blocks of the space belong together, as a combination of the basis
        uint64_t low;
        double odd;
    };
    std::vector<uint64_t> basis;  // reduced: no other vector has the highest bit of one
    std::vector<uint64_t> high;   // of every item
    std::vector<Item> items;

    bool add(uint64_t mask, double odd) {
        const uint64_t whole = mask >> LOW;
        uint64_t rest = whole;
        for (uint64_t v : basis) rest = std::min(rest, rest ^ v);
        if (rest) {
            if (basis.size() == SPAN) return false;
            const uint64_t pivot = std::bit_floor(rest);
            for (uint64_t& v : basis)
                if (v & pivot) v ^= rest;
            basis.push_back(rest);
        }
        high.push_back(whole);
        items.push_back({0, mask & ((uint64_t{1} << LOW) - 1), odd});
        return true;
    }

    void run(double* p, unsigned bits, unsigned threads) {
        // Coordinates in the basis: a vector contains a basis vector exactly if it has its highest bit.
        for (size_t i = 0; i < items.size(); i++)
            for (size_t j = 0; j < basis.size(); j++)
                if (high[i] & std::bit_floor(basis[j])) items[i].blocks |= 1u << j;
        std::vector<uint64_t> pivots;
        for (uint64_t v : basis) pivots.push_back(std::bit_floor(v));
        std::sort(pivots.begin(), pivots.end());
        const unsigned size = 1u << basis.size();
        std::vector<uint64_t> offset(size, 0);
        for (unsigned c = 0; c < size; c++)
            for (size_t j = 0; j < basis.size(); j++)
                if (c >> j & 1) offset[c] ^= basis[j];
        const uint64_t spaces = (uint64_t{1} << (bits - LOW)) >> basis.size();
        const uint64_t grain = std::max<uint64_t>(1, 64 >> basis.size());  // blocks for one thread at a time
        parallel_for((spaces + grain - 1) / grain, threads, [] { return 0; }, [&](int, uint64_t part) {
            for (uint64_t space = part * grain; space < std::min(spaces, (part + 1) * grain); space++) {
                uint64_t first = space;  // with zeros at the pivots
                for (uint64_t pivot : pivots) first = ((first & ~(pivot - 1)) << 1) | (first & (pivot - 1));
                for (const Item& item : items) {
                    const double keep = 1 - item.odd;
                    if (item.blocks == 0) {
                        for (unsigned c = 0; c < size && item.low; c++)
                            exchange_within(p + ((first ^ offset[c]) << LOW), uint64_t{1} << LOW, item.low, keep, item.odd);
                        continue;
                    }
                    const Swap work = swaps[item.low % LANES];
                    for (unsigned c = 0; c < size; c++)
                        if (const unsigned d = c ^ item.blocks; c < d)
                            work(p + ((first ^ offset[c]) << LOW), p + ((first ^ offset[d]) << LOW),
                                 uint64_t{1} << LOW, item.low & ~uint64_t{LANES - 1}, keep, item.odd);
                }
            }
        });
    }
};

}  // namespace

Mixer::Mixer(unsigned expected) {
    if (expected > MOST) throw std::invalid_argument("too many bits");
    p_.reserve(size_t{1} << expected);
    p_.push_back(1.0);
}

void Mixer::check(std::span<const uint64_t> masks, std::span<const double> odds) const {
    if (masks.size() != odds.size()) throw std::invalid_argument("expected one probability for every fault");
    for (uint64_t mask : masks)
        if (mask >> bits_) throw std::invalid_argument("a fault flips a bit that does not exist");
    for (double q : odds)
        if (!(q >= 0 && q <= 1)) throw std::invalid_argument("a probability must be between 0 and 1");
}

void Mixer::grow(unsigned count) {
    if (count > MOST || bits_ + count > MOST) throw std::invalid_argument("too many bits");
    p_.resize(p_.size() << count, 0.0);
    bits_ += count;
}

void Mixer::close(unsigned bit, bool value) {
    if (bit >= bits_) throw std::invalid_argument("there is no such bit");
    const uint64_t run = uint64_t{1} << bit;
    for (uint64_t to = 0, from = value ? run : 0; to < p_.size() / 2; to += run, from += 2 * run)
        std::copy(p_.begin() + from, p_.begin() + from + run, p_.begin() + to);
    p_.resize(p_.size() / 2);
    bits_--;
}

void Mixer::assign(std::vector<double> values) {
    if (!std::has_single_bit(values.size()) || values.size() >> MOST > 1) throw std::invalid_argument("expected one value for every pattern");
    p_ = std::move(values);
    bits_ = static_cast<unsigned>(std::bit_width(p_.size()) - 1);
}

Mixer Mixer::empty_copy() const {
    Mixer other;
    other.assign(std::vector<double>(p_.size(), 0.0));
    return other;
}

void Mixer::exchange(Mixer& other, uint64_t mask, double odds) {
    check({&mask, 1}, {&odds, 1});
    if (other.bits_ != bits_ || &other == this) throw std::invalid_argument("expected two of the same size");
    const double keep = 1 - odds;
    if (p_.size() < LANES) {
        for (uint64_t i = 0; i < p_.size(); i++) {
            const double x = p_[i], y = other.p_[i ^ mask];
            p_[i] = keep * x + odds * y;
            other.p_[i ^ mask] = keep * y + odds * x;
        }
        return;
    }
    const uint64_t far = mask & ~uint64_t{LANES - 1};
    swaps[mask % LANES](p_.data(), other.p_.data(), p_.size(), far, keep, odds);
}

void Mixer::mix(std::span<const uint64_t> masks, std::span<const double> odds, unsigned threads) {
    check(masks, odds);
    if (bits_ < LOW) {
        for (size_t i = 0; i < masks.size(); i++)
            if (masks[i]) exchange_within(p_.data(), p_.size(), masks[i], 1 - odds[i], odds[i]);
        return;
    }
    for (size_t i = 0; i < masks.size();) {
        Batch batch;
        while (i < masks.size() && batch.add(masks[i], odds[i])) i++;
        batch.run(p_.data(), bits_, threads);
    }
}

void Mixer::choose(std::span<const uint64_t> masks, std::span<const double> odds) {
    check(masks, odds);
    double rest = 1;
    for (double q : odds) rest -= q;
    if (rest < -1e-12) throw std::invalid_argument("the probabilities of exclusive faults add up to more than 1");
    std::vector<double> next(p_.size());
    for (size_t x = 0; x < p_.size(); x++) {
        double sum = std::max(rest, 0.0) * p_[x];
        for (size_t i = 0; i < masks.size(); i++) sum += odds[i] * p_[x ^ masks[i]];
        next[x] = sum;
    }
    p_.swap(next);
}

}  // namespace scaler
