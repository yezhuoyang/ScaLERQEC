// Minimum-weight matching that hands out a proof of each answer.
#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace scaler {

// A blossom algorithm on the graph itself: one unmatched detector after another grows a region, until the region meets the boundary
// or another region that can be matched. Only the neighbourhood of the detectors that fired is touched.
//
// Next to the errors it returns hills. A hill gives some detectors a height, up to its top. Each detector that fired has the height
// zero or the full height, and the full height belongs to an odd number of them. So every explanation of the syndrome crosses each
// level of the hill. If the hills together rise along no edge by more than its weight, then no explanation weighs less than the sum
// of their tops. The errors that are returned weigh just as much. Nobody has to trust this class: see Hills.lean in the library DecoderProof.
class Matching {
  public:
    struct Answer {
        std::vector<uint32_t> edges;   // that explain the syndrome
        std::vector<uint32_t> start;   // hill i has the entries start[i] <= k < start[i + 1]
        std::vector<int64_t> top;      // of each hill
        std::vector<uint32_t> place;   // of each entry: the detector
        std::vector<int64_t> height;   // and its height
        bool solved = false;           // false: no errors explain the syndrome
    };

    // Edge i joins the detectors from[i] and to[i], or from[i] and the boundary if to[i] = detectors. All weights are even, and none is
    // negative.
    Matching(uint32_t detectors, std::span<const uint32_t> from, std::span<const uint32_t> to, std::span<const int64_t> weight);

    // Working memory for one thread.
    struct Work;
    void solve(std::span<const uint32_t> fired, Work& work, Answer& answer) const;

    void set_weight(uint32_t edge, int64_t weight);

    uint32_t detectors() const { return detectors_; }

  private:
    struct Half {
        uint32_t other;  // the detector at the other end, or detectors_ for the boundary
        uint32_t edge;
        int64_t weight;
    };
    uint32_t detectors_;
    std::vector<uint32_t> first_;
    std::vector<Half> halves_;
    std::vector<std::array<uint32_t, 2>> both_;  // the halves of each edge
    friend struct Work;
};

// Errors that lead from a detector that fired, a, in one region to another one, b, in the next region, or to the boundary.
struct MatchingLink {
    uint32_t a = 0, b = 0;
    std::vector<uint32_t> edges;
};

struct Matching::Work {
    explicit Work(const Matching& matching);

  private:
    friend class Matching;
    enum Label : uint8_t { frozen, outer, inner };
    static constexpr int none = -1, boundary = -2;

    struct Region {
        int64_t radius;
        int blossom;                    // the region that contains this one, or none
        int mate;                       // none, boundary, or a region
        int up;                         // the next region towards the root of the tree
        Label label;
        std::vector<uint32_t> shell;    // the detectors that it reached itself, in this order
        std::vector<int> parts;         // of a blossom, around the cycle
        std::vector<MatchingLink> around;       // from each part to the next one
        MatchingLink by, rise;                  // from here to the mate, and to `up`
    };

    const Matching& graph;
    std::vector<Region> regions;
    size_t used = 0;
    std::vector<int> tree;
    // of each detector: the smallest region that has reached it, the radius of the region then, and from where
    std::vector<int> region;
    std::vector<int64_t> arrival;
    std::vector<uint32_t> before, over;
    std::vector<uint32_t> touched;
    std::vector<uint8_t> chosen;        // of each edge

    int add();
    int top_of(uint32_t detector) const;
    int64_t cover(uint32_t detector) const;
    bool grow(int root);
    void augment(int from, int to, MatchingLink link);
    void join(int from, int to, MatchingLink link);
    void shatter(int blossom);
    int part_with(int blossom, uint32_t detector) const;
    void toggle(const std::vector<uint32_t>& edges);
    MatchingLink link(uint32_t a, uint32_t b, uint32_t edge) const;
    void settle(int region, uint32_t source);
    void pour(int region, uint32_t top, int64_t height, Answer& answer) const;
};

}  // namespace scaler
