// Exact sampling of circuits that go on in different ways, depending on their own results.
//
// Such a program is a graph of pieces. A piece is an ordinary noisy Clifford circuit, and at its end a bit of the shot
// says which piece comes next. At the start of a piece the qubits are in a stabilizer state, whose generators without
// their signs are the same in all shots. So a shot is the row of these signs and of the classical bits that are still
// needed, and a piece is a linear map of this row, together with coins, constants and the columns of its faults. All
// of this comes from the backward pass (compile.hpp) before the first shot. The caller knows what the bits mean.
//
// The graph can be large, or endless, and shots see a small part of it. So it grows on demand: a shot that comes to an
// unknown piece waits there, with all its random numbers, until the caller has defined it.
//
// Faults can be given, too. Nobody knows beforehand which path a shot will take, so a given fault is a number: the j-th place on
// the path at which a fault with the rate r can happen. This is one of the usual ways to thin out a Poisson process, and it does
// not matter that the path depends on the faults before: see docs/dynamic.md.
#pragma once
#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "faults.hpp"

namespace scaler {

// A linear map of bits. It looks up four of them at a time.
class BitMap {
  public:
    BitMap() = default;
    BitMap(const BitSets& columns, size_t words);  // bit i flips the output bits in columns[i]
    void add(const uint64_t* in, uint64_t* out) const;  // out ^= the map of `in`; bits of `in` beyond the last column are 0

  private:
    template <size_t Words>
    void add_fixed(const uint64_t* in, uint64_t* out) const;
    size_t words_ = 1, digits_ = 0;
    std::vector<uint64_t> table_;  // of the output of each value of each digit
};

struct Piece {
    enum End : uint8_t {
        kNext,     // goes to next[0]
        kAsk,      // goes to next[key bit]
        kCompute,  // looks its key bits up in a table, appends what it finds to the bits that it carries, goes to next[0]
        kCall,     // goes to next[0], and to the place where the called program returns after that. The key bits are kept
                   // for the caller, and come between the signs and what the program returns
        kReturn,   // ends a called program, or the shot
        kFail, kDiscard, kFailAtLimit, kDiscardAtLimit  // end the shot
    };
    // A row of output bits has four parts, and each begins at a new word: the bits that are carried on, first the signs; the
    // key; the 64 observables, if the piece changes any; bits for the record of the shot.
    uint32_t signs = 0, carried = 0, key = 0, recorded = 0;
    uint64_t observables = 0;  // that it writes, even if it does not change them
    End end = kNext;
    std::array<uint32_t, 2> next{};
    uint32_t value = 0;    // of kReturn: the number of what is returned
    uint32_t outputs = 0;  // of kCompute
    bool loud = false;     // noise is always there, so that no shot is without faults after this piece

    size_t key_at() const { return (carried + 63) / 64; }
    size_t observables_at() const { return key_at() + (key + 63) / 64; }
    size_t record_at() const { return observables_at() + (observables != 0); }
    size_t words() const { return record_at() + (recorded + 63) / 64; }
};

class PathSampler {
  public:
    // With `keep`, shots keep what a decoder needs to know: their path, and their record.
    explicit PathSampler(bool keep = false) : keep_(keep) {}
    // The number of a new piece, of which nothing else is known.
    uint32_t add();
    size_t size() const { return pieces_.size(); }
    // What a piece does. Column inputs[i] of the table is what the i-th of the bits flips that a shot brings with it (kNone:
    // nothing). All other columns are faults. `constant` is the row if all these bits and all coins are 0 and nothing happens.
    static constexpr uint32_t kNone = UINT32_MAX;
    void define(uint32_t number, const Piece& piece, const FaultTable& table, std::span<const uint32_t> inputs,
                std::span<const uint32_t> constant);
    // It does the same as the piece `like`. This needs nearly no memory: the same round of checks is often on many paths.
    void define(uint32_t number, const Piece& piece, uint32_t like);
    const Piece& piece(uint32_t number) const { return pieces_.at(number); }
    void learn(uint32_t number, std::span<const uint64_t> key, std::span<const uint64_t> outputs);  // for kCompute
    void link(uint32_t call, uint32_t value, uint32_t next);  // for kCall: where to go on after this value

    // Faults of one kind have the same rate, and all of them or none are in groups of which only the first event counts. A path
    // passes the faults of a kind one after the other, so each has a number there: 0, 1, ...
    struct Kind {
        double rate;
        bool grouped;
    };
    const std::vector<Kind>& kinds() const { return kinds_; }  // of the pieces that are defined until now
    uint32_t kind(double rate, bool grouped);                  // its number, which is a new one if there was none

    using Row = std::vector<uint64_t>;
    // How a shot has ended, and the observables: which there are, and their values.
    struct Outcome {
        Piece::End end;
        bool clean;  // no fault has happened
        uint64_t observables, values;
        auto operator<=>(const Outcome&) const = default;
    };
    // All shots that have come to the end of the program on one path. The path is what questions got as answers, one bit for each.
    struct Path {
        uint64_t observables = 0;                // which there are
        std::vector<uint64_t> numbers, values;   // of the shots, and their observables
        std::vector<uint8_t> clean;              // whether they had no fault
        std::vector<uint64_t> records;           // one row after the other: what the pieces have recorded, and all outputs of tables
    };
    // What shots wait for: a definition (the row is empty), an entry of a table (the row is the key), or the link of a
    // call (the row is the value).
    using Question = std::pair<uint32_t, Row>;

    // Shots first .. first + shots - 1 of the stream `seed`. Every one depends only on the seed and its own number.
    class Run {
      public:
        // What is written down about shots with given faults: nothing but their end; how many faults of each kind their path has
        // passed; also all pieces on it, and what happened there.
        enum Trace : uint8_t { kNothing, kPassed, kRoute };
        Run(uint64_t seed, uint64_t first, uint64_t shots, double scale = 1);  // with all rates times `scale`
        // One shot for every seed, with given faults: shot i has the next counts[i] of the `events`, in this order. Event e is the
        // fault number e - starts[k] of the kind k for which starts[k] <= e < starts[k + 1]. It does nothing on a path without so
        // many. Faults with higher numbers, and those of kinds that have no start, happen by chance, as the seed says, at `scale`
        // times their rates. The first 64 coins of a shot are the bits of its seed, from the lowest on. So 2^n seeds have all
        // outcomes of n coins.
        Run(std::span<const uint64_t> seeds, std::span<const uint32_t> counts, std::span<const uint32_t> events,
            std::span<const uint64_t> starts, double scale = 1, Trace trace = kNothing);
        // Plays all shots until each has ended or waits.
        void go_on(const PathSampler& sampler, unsigned threads);
        std::vector<Question> questions(const PathSampler& sampler) const;
        const std::map<Outcome, uint64_t>& outcomes() const { return outcomes_; }
        const std::vector<uint64_t>& visits() const { return visits_; }  // of each piece
        const std::map<std::pair<size_t, Row>, Path>& paths() const { return paths_; }  // by the number of answers and their bits
        // Only if faults are given: how each shot has ended, how many coins it has used, and whether faults without a given number
        // could happen. The route of a shot has three things for each piece: its number, how many faults have happened in it, and for
        // each of these its column in the table that `define` got, and its place in `events`, or kNone if it happened by chance.
        struct Each {
            std::vector<uint8_t> ends, clean, late;
            std::vector<uint32_t> coins;
            std::vector<uint64_t> observables, values;
            std::vector<std::vector<uint32_t>> passed, route;
        };
        const Each& each() const { return each_; }

      private:
        friend class PathSampler;
        struct Fault {
            uint32_t kind, number;
        };
        struct Shot {
            uint64_t number;
            std::array<uint64_t, 4> random;
            double quiet = 0;  // rate of faults until the next one
            uint32_t piece = 0;
            bool clean = true, played = false;  // played: it waits at the end of the piece, and `bits` is the row
            uint64_t observables = 0, values = 0;
            Row bits, stack, record, answers;
            size_t recorded = 0, answered = 0;  // bits
            uint64_t event = 0, last = 0;       // of the given faults, those from `event` to before `last`
            std::vector<uint32_t> passed;       // faults of each kind on the path until now
            std::vector<uint32_t> route;
            uint32_t coins = 0;                 // used until now
            bool late = false;                  // whether there were faults that cannot be given
        };
        struct Part;
        uint64_t seed_ = 0, next_ = 0, last_;
        double mean_;  // distance between two faults, in units of 1 / rate
        // if faults are given: the seeds, where the events of each shot begin, all events, how many faults of each kind can be given
        bool given_ = false;
        Trace trace_ = kNothing;
        std::vector<uint64_t> seeds_, begins_, limits_;
        std::vector<Fault> faults_;
        Each each_;
        std::vector<Shot> waiting_;
        std::map<Outcome, uint64_t> outcomes_;
        std::vector<uint64_t> visits_;
        std::map<std::pair<size_t, Row>, Path> paths_;
    };

  private:
    struct Hash {
        size_t operator()(const Row& row) const;
    };
    struct Map {
        BitMap bits, coins;
        uint32_t coin_count = 0;
        Row constant;
        BitSets columns;            // of the faults, sorted by kind
        std::vector<uint32_t> numbers;  // of these columns in the table
        struct Same {
            uint32_t kind, first, count;
        };
        std::vector<Same> same;     // the columns of each kind
        std::vector<double> until;  // sums of the rates of the columns up to each
        std::vector<uint32_t> group;
    };
    struct Definition : Piece {
        std::shared_ptr<const Map> map;  // none: it is not known yet
        std::unordered_map<Row, Row, Hash> table;
        std::unordered_map<uint32_t, uint32_t> links;
    };
    Definition& at(uint32_t number);
    void define(uint32_t number, const Piece& piece, std::shared_ptr<const Map> map);
    void play(const Definition& piece, Run::Shot& shot, Run::Part& part) const;
    bool leave(const Definition& piece, Run::Shot& shot, Run::Part& part) const;
    void follow(Run::Shot& shot, Run::Part& part) const;

    bool keep_;
    std::vector<Definition> pieces_;
    std::vector<Kind> kinds_;
    std::map<std::pair<int64_t, bool>, uint32_t> known_kinds_;  // by the rounded logarithms of the rates
};

}  // namespace scaler
