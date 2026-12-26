// Chains of faults that can defeat minimum-weight matching. A chain is a closed walk through the decoding graph that
// passes through faults and, between them, along edges, and crosses the observable an odd number of times. Its slack is
// what the faults weigh (each one its lightest explanation) minus what the edges weigh. rare/chains.py shows that a shot
// can fail only if it contains the faults of a chain with slack >= 0; rare/min_weight.py builds shots around such chains.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace scaler {

inline constexpr uint32_t kFar = ~uint32_t{0};        // no way, or none within the limit of a search
inline constexpr int64_t kNever = int64_t{-1} << 60;  // the slack of a walk that does not exist

// An undirected graph whose edges have a weight and a parity (1: the edge crosses the observable). A walk is in state
// 2 * v + a if it is at node v and has crossed the observable a times, modulo 2.
struct Graph {
    struct Edge {
        uint32_t to, weight;  // from state 2 * v it leads to the state `to`, from 2 * v + 1 to the other state of that node
    };
    Graph(uint32_t nodes, std::span<const uint32_t> first, std::span<const uint32_t> second,
          std::span<const uint32_t> weight, std::span<const uint8_t> parity);

    uint32_t nodes, heaviest = 0, lightest = kFar;
    std::vector<uint32_t> start;  // the edges at node v are edges[start[v]] .. edges[start[v + 1] - 1]
    std::vector<Edge> edges;
};

// Shortest ways from one node to all states. If there is a `hub`, ways can begin or end at this node, but do not pass it.
class Search {
 public:
    explicit Search(const Graph& graph, uint32_t hub = kFar);
    const std::vector<uint32_t>& from(uint32_t node, uint32_t limit = kFar);

 private:
    const Graph& graph_;
    uint32_t hub_;
    int shift_;
    std::vector<uint32_t> way_;
    std::vector<std::vector<uint32_t>> buckets_;
};

// Faults as further edges. A fault that touches several separate parts of the graph has one entry in each.
struct Faults {
    std::vector<uint32_t> column, tail, head, gain;  // gain: weight of the lightest explanation
    std::vector<uint8_t> parity;
    std::vector<double> share;  // P(the next event is this fault)
};

// The weight of the lightest way from every tail to its head, and its parity (0 if both weigh the same).
void explain(const Graph& graph, std::span<const uint32_t> tail, std::span<const uint32_t> head, uint32_t* weight,
             uint8_t* parity);

// value[s]: the largest slack with which a walk through at most k faults arrives in state s. Afterwards the same for k + 1.
void next_layer(const Graph& graph, const Faults& faults, std::vector<int64_t>& value);

using Allocate = std::function<std::byte*(size_t bytes)>;  // where the memory of large tables comes from

// The distances between all states, and the faults as passages: what the chains of one observable have in common.
//
// Weights are rounded once, to quanta; nothing after that depends on any other numbers. So "does this chain have
// slack?" and "is this fault needed?" have the same answer when a chain is drawn and when it is found in a shot.
// The tables count slack in steps of 2^shift quanta, a part 1 / fine of the heaviest edge.
//
// Often there is one node that all closed odd walks visit, the boundary: the hub. All chains begin and end there. Every failing
// shot has a chain that visits no node twice (see `sound`), so none has to pass the hub on its way, and here none does. That saves
// the many useless walks that turn aside to a fault at the boundary, however far away it is. Then every other node belongs to one side:
// ways between two of them have the parity side[u] ^ side[v]. A chain leaves the hub towards states 2 * v + side[v] and comes back from
// them, or it does the reverse; read backwards, one is the other. So only the first ones count, and all other states are barred.
class Ways {
 public:
    static constexpr int32_t kNone = 32767;  // quanta: longer than all ways of a chain together
    static constexpr int32_t kTie = 2;       // quanta: what rounding can make of nothing, for a fault between two others
    static constexpr uint32_t kNear = 512;

    struct Passage {
        uint32_t tail, head;  // from this node to this state, if the walk comes with parity 0
        uint32_t column;
        int32_t gain, rise;  // in quanta; in steps, rounded up
        float share;
    };
    struct Near {
        uint16_t state, steps;
    };
    struct Place {              // of a fault on a walk
        uint32_t begin, end;    // states
        int32_t before, after;  // the slack of the walk up to there, in quanta
    };
    struct Header {
        uint64_t passages, columns, bytes;
        uint32_t nodes, longest;   // the largest number of faults
        int32_t shift, tolerance;  // the slack of a chain may be so many quanta below zero, because of rounding
        uint32_t gate;             // walks begin in this state of the hub, and none comes back to it. They end in the next one, the other state of the hub. kFar - 1: there is no hub
    };

    // `hub`: a number that is no node if there is none; `side` is used only if there is one
    Ways(const Graph& graph, const Faults& faults, uint32_t hub, std::span<const uint8_t> side, uint32_t longest, uint32_t fine, const Allocate& allocate, unsigned threads);
    explicit Ways(std::byte* memory);  // that another process has filled

    const Header& header() const { return *header_; }
    uint32_t states() const { return 2 * header_->nodes; }
    uint32_t gate() const { return header_->gate; }
    bool barred(uint32_t state) const { return barred_[state]; }
    const uint16_t* row(uint32_t node) const { return way_ + size_t{node} * states(); }  // to all states, from parity 0
    int32_t way(uint32_t from, uint32_t to) const { return row(from >> 1)[to ^ (from & 1)]; }
    int32_t steps(uint32_t from, uint32_t to) const { return way(from, to) >> header_->shift; }
    int32_t direct(uint32_t from, uint32_t to) const {  // whatever the parity
        const uint16_t* row = this->row(from >> 1);
        return std::min(row[to], row[to ^ 1]);
    }
    bool sound(std::span<const Place> walk, uint32_t start) const;
    std::span<const Near> near(uint32_t node) const { return {near_ + size_t{node} * kNear, near_size_[node]}; }  // nearest first, without those of the hub
    std::span<const Passage> passages() const { return {passages_, static_cast<size_t>(header_->passages)}; }
    std::span<const Passage> leaving(uint32_t node) const { return {passages_ + leave_[node], passages_ + leave_[node + 1]}; }
    std::span<const uint32_t> of(uint32_t column) const { return {of_ + of_start_[column], of_ + of_start_[column + 1]}; }  // its passages, each in one direction

    // The shortest chains among the events of each list: from any of the starts, in all orders. length[list] tells how many
    // faults a chain may have, and is set to the number of faults in the shortest one, or to 0 if there is none; number[list]
    // is set to how many of this length there are, if it is at least what it was before; else the search ends with the first one.
    // A list for which the search takes more than `most` steps counts as one without a chain, and `number` tells how many had been found.
    // For chains that are counted, this depends only on the list and on the starts, not on the numbers that are given.
    // Returns the number of steps, of about 0.1 us each.
    uint64_t shortest(std::span<const uint32_t> starts, std::span<const uint32_t> events, size_t lists, uint64_t most,
                      uint32_t* length, int64_t* number) const;

 private:
    size_t lay_out(std::byte* memory);

    Header sizes_{};
    Header* header_ = &sizes_;
    uint16_t* way_ = nullptr;
    Near* near_ = nullptr;
    uint32_t *near_size_ = nullptr, *leave_ = nullptr, *of_start_ = nullptr;
    uint32_t* of_ = nullptr;  // the passages of every column in one of their two directions
    uint8_t* barred_ = nullptr;
    Passage* passages_ = nullptr;
};

// Tables that draw chains which begin and end at one node.
//
// Let share(p) be the probability that the next event is the fault of passage p, and let close[k](x, b) be the sum over
// all ways to go on from state x through k more faults to the end, of the product of the shares, where b steps of slack
// are lost compared with the best way. open[k](t, b) is the same if a fault begins right at t. One follows from the other:
//     open[k](t, b)  = sum over the passages p at t of  share(p) * close[k - 1](head of p, b - what p loses)
//     close[k](x, b) = sum over all states t of  open[k](t, b - what going to t loses)
// First it is drawn how much a chain loses, and then it grows fault by fault with these sums. This would give every chain of
// m faults the probability (product of its shares) / total[m]. Steps are rounded in favour of the chain, so none with slack
// is missing; those without slack, and those that no shot needs (`sound`), are dropped. As the slack of the whole chain is
// known from the beginning, most of these are dropped early.
class Walks {
 public:
    Walks(const Ways& ways, uint32_t start, uint32_t longest, unsigned threads);  // only plans the tables: `bytes` and `work` say what they cost
    void allocate(const Allocate& allocate);
    Walks(const Ways& ways, std::byte* memory);  // that another process has filled
    void grow(unsigned threads);                 // the tables for chains with one fault more
    std::vector<double> work() const;            // [k]: how many steps of about 0.1 us it takes to make those for k faults, all threads together

    uint32_t longest() const { return header_->longest; }
    uint32_t ready() const { return header_->ready; }  // the largest number of faults for which there are tables
    uint64_t bytes() const { return header_->bytes; }
    std::span<const double> total() const { return {total_, total_ ? header_->ready + size_t{1} : 0}; }
    int32_t slack(uint32_t faults) const { return cell(faults, 2 * header_->start).best + allow_; }  // steps, none if negative

    // Draws chains in `size` tries, and appends their columns, the number of the try from which each of them came, and how often
    // it counts. Those that contain a shorter chain, from any of the `starts`, are left out (`most`: see Ways::shortest);
    // `arrived` is the number of tries that found any at all, with them.
    //
    // Most long walks are dropped before they are finished, so those that are not go on in several ways. The larger `close` is
    // where a walk stands, the more of what it can still become is useless. So its value is close^-power, and a walk with
    // j < faults - 1 faults goes on in branch[j - 1] * (its value) / (its value one fault before) ways on average. The last
    // value is 1 for all, and the loss with which a try begins is drawn with a probability proportional to value * close. All
    // this cancels: per try every chain is found
    //     (product of its shares) * (product of all branch[j]) / mass(faults, power)
    // times on average. Where chains are very rare, a lucky try could have so many walks that it would take hours. So whenever it
    // has taken `patience` steps, all that it still has to do is done half as often, and what comes of that counts twice as much.
    // When this happens depends on what the try has done, never on what it is still going to find, so the averages stay the same.
    // Somebody will have to look at the shots around every chain: that counts as `judge` steps.
    // Returns the work in steps of about 0.1 us, without `judge`.
    uint64_t draw(uint64_t seed, uint32_t faults, uint64_t size, double power, std::span<const double> branch, std::span<const uint32_t> starts, uint64_t most, uint64_t patience, uint64_t judge,
                  std::vector<uint32_t>& chains, std::vector<uint32_t>& tries, std::vector<double>& times, uint64_t& arrived) const;
    double mass(uint32_t faults, double power) const;  // the sum of value * close over all losses with which a chain can begin; total[faults] for power 0
    // By which factor the number of walks changes with the first, second, ... fault if all branch[j] are 1, from `size` walks for each.
    // After all these factors, the mean squares of what single walks contribute to them.
    std::vector<double> survive(uint64_t seed, uint32_t faults, uint32_t size, double power) const;

    // The faults on all chains of n different faults, one row for each. False if it takes too long to find them, or
    // if there are more than `limit`.
    bool sets(uint32_t n, uint64_t limit, std::vector<uint32_t>& found) const;

 private:
    struct Header {
        uint64_t open, close, bytes;  // sizes of the tables
        uint32_t start, longest, ready;
    };
    struct Cell {                        // of a state and a number k of faults that are still to come
        uint64_t open, close;            // where its rows begin
        int16_t best, there;             // the largest slack that is still to come; the same if a fault begins here
        int16_t open_most, close_most;   // the largest loss in its rows, -1 if they are empty
        int32_t open_power, close_power;  // the rows are in units of 2^power
    };
    struct Path {  // a walk that grows
        explicit Path(uint32_t faults) : places(faults + size_t{1}), columns(faults), left(faults + size_t{1}), value(faults) {}
        std::vector<Ways::Place> places;  // of the start and of all faults
        std::vector<uint32_t> columns;
        std::vector<int32_t> left;  // steps that will still be lost, after every fault
        std::vector<double> value;
    };
    struct Tries {  // that begin with these losses
        double power;
        std::vector<int32_t> losses;  // in ascending order
        std::vector<double> begin;    // [t]: sum of `open` over the places up to t where a chain with the present loss can begin
        std::vector<double> sums;     // for a choice
        uint64_t rng[4], work;
    };
    const Cell& cell(uint32_t k, uint32_t state) const { return cells_[size_t{k} * ways_.states() + state]; }
    double close(uint32_t k, uint32_t state, int32_t loss) const;
    Tries tries(uint64_t seed, uint64_t stream, uint32_t faults, uint64_t size, double power) const;
    void begin(Tries& tries, uint64_t i, Path& path, uint32_t faults) const;
    bool extend(Tries& tries, Path& path, uint32_t m, uint32_t faults) const;
    size_t lay_out(std::byte* memory);
    void clear(uint32_t k);
    void open_rows(uint32_t k, unsigned threads);
    void close_rows(uint32_t k, unsigned threads);

    const Ways& ways_;
    int32_t allow_;  // steps that a chain may be short of, because of rounding
    Header sizes_{};
    Header* header_ = &sizes_;
    std::vector<Cell> plan_;  // where `cells_` are before there is memory
    Cell* cells_ = nullptr;
    double* total_ = nullptr;
    float *open_ = nullptr, *close_ = nullptr;
};

}  // namespace scaler
