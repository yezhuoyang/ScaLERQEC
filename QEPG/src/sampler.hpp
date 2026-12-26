// Random faults. Every shot has its own random stream, so a shot depends only on the seed and on its number, not on the
// shots before it. The samplers are exact and plain; QEPG/engine is the fast one.
#pragma once
#include <cstdint>
#include <vector>

#include "clifford.hpp"

namespace SAMPLE {

// xoshiro256++, started from the seed and the shot by SplitMix64.
class Stream {
  public:
    Stream(uint64_t seed, uint64_t shot);
    uint64_t next();
    double uniform() { return static_cast<double>((next() >> 11) + 1) * 0x1p-53; }  // in (0, 1]
    uint64_t below(uint64_t n);                                                     // 0 .. n - 1, exactly uniform

  private:
    uint64_t s_[4];
};

// A list of events 4 * site + (1, 2, 3 for an X, Y, Z error), as in clifford::Law.
using Events = std::vector<uint32_t>;

// Errors at `weight` different sites: all sets of sites and all errors on them are equally likely.
class FixedWeight {
  public:
    FixedWeight(uint32_t sites, uint64_t weight);  // throws std::invalid_argument if weight > sites
    void draw(Stream& stream, Events& events);

  private:
    std::vector<uint32_t> order_;    // all sites; draw() shuffles its first `weight` places and puts them back
    std::vector<uint64_t> swapped_;  // place i was swapped with place swapped_[i]
};

// The events of a law: every channel is drawn once, independently of the others.
class Independent {
  public:
    explicit Independent(clifford::Law law);
    void draw(Stream& stream, Events& events) const;

  private:
    clifford::Law law_;
    std::vector<double> total_;  // the probability that channel c does something
    double largest_ = 0;         // of these
};

}  // namespace SAMPLE
