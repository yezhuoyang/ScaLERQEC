// The faults of a circuit fall into two sectors, and no shot goes on in which a detector fires. `FiredSets` draws what happens in the first sector. For given
// faults there, `SectorSum` adds up the probabilities of all faults of the second one.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "mixer.hpp"

namespace scaler {

// The first sector has classes of faults. Each of them, independently of the others, fires with some odds and then flips some bits. In every step some new bits
// come, some classes fire or not, and one bit is closed: only shots in which it is 0 go on. This knows how likely it is that n classes fire (the last n: so
// many or more) and that the bits that are never closed have a given pattern at the end, and it draws sets of classes for which this is so.
class FiredSets {
public:
    struct Class {
        uint64_t mask;  // the bits, by their places at this step
        double odds;
        uint32_t number;
    };
    struct Step {
        uint32_t grow = 0;
        std::vector<Class> classes;
        int32_t close = -1;  // place of the bit, or -1
    };

    // `limit`: more memory than so many bytes is refused (std::length_error).
    FiredSets(std::vector<Step> steps, uint32_t most, uint64_t limit);

    uint32_t bits() const { return bits_; }  // that stay
    // For n = 0 ... most and every pattern: number (n << bits) + pattern.
    const std::vector<double>& probability() const { return last_; }
    // Independent sets, each with its true probability given n and the pattern. Set i is a function of the seed and i.
    std::vector<std::vector<uint32_t>> draw(uint32_t n, uint64_t pattern, uint64_t sets, uint64_t seed, unsigned threads) const;

private:
    std::vector<Step> steps_;
    uint32_t most_, bits_ = 0;
    std::vector<std::vector<double>> before_;  // the same numbers before every class
    std::vector<double> last_;
};

// The second sector is a list of steps. In each of them some new bits come, some faults flip bits, and one bit is closed: only shots in which it has a
// given value go on. Bits that are never closed (the observables) stay to the end.
//
// Most faults are always there. Others belong to a class of the first sector: an odd number of the faults of this class happen if the class is one of the
// "fired" ones, and none otherwise. Again others are coins, which are only there if a query names them. A coin may carry tags: the sum is then done
// separately for every parity of the coins with the same tag.
//
// A query differs from the empty one only in a few steps. What comes before and after these is known from the start.
class SectorSum {
public:
    struct Fault {
        uint64_t mask;  // the bits, by their places at this step
        double odds;
        int32_t owner;  // for optional faults: the class, or -1 - the number of the coin
    };
    struct Step {
        uint32_t grow = 0;
        std::vector<Fault> always, optional;
        int32_t close = -1;  // place of the bit, or -1
        uint32_t row = 0;    // its name
    };
    struct Query {
        std::vector<uint32_t> classes;
        std::vector<uint32_t> coins, tags;  // tags[i]: those of coins[i], as a binary number
        std::vector<uint32_t> rows;         // the bits that must be 1 when they are closed
        uint32_t tag_count = 0;
    };

    // still[c]: the odds that an odd number of those faults of class c happen that flip nothing here.
    SectorSum(std::vector<Step> steps, std::vector<double> still, uint32_t rows);

    uint32_t bits() const { return bits_; }  // that stay

    // The probabilities of all patterns of the bits that stay, for every pattern of the tags. Those of the tags come first (are the higher bits).
    std::vector<double> run(const Query& query) const;

    // The most probabilities that `run` has at a time for this query: one for every pattern of the open bits, and that for every parity of the tags and of the
    // open classes that can occur. The memory is 8 bytes for each.
    uint64_t most(const Query& query) const;

private:
    // What is different for a query: steps `from` to `to`, the values of the rows, the classes that fire, and the tags of the coins (-1: not there).
    struct Plan {
        uint32_t from, to;
        std::vector<uint8_t> value, fired;
        std::vector<int32_t> tag_of;
    };
    Plan plan(const Query& query) const;
    void apply(const Step& step, Mixer& p, bool value) const;

    std::vector<Step> steps_;
    std::vector<double> still_;
    std::vector<uint32_t> closing_;  // per row: the step that closes it, or UINT32_MAX
    std::vector<uint32_t> first_, last_;  // per class: the first and the last step with one of its faults
    std::vector<uint32_t> coin_;          // per coin: its step
    std::vector<Mixer> before_;           // the empty query before every step, and after the last one
    std::vector<std::vector<double>> after_;  // per step and pattern of the bits that stay: what a pattern before this step contributes to it
    uint32_t bits_ = 0;
};

}  // namespace scaler
