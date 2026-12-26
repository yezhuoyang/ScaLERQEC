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
#pragma once
#include <array>
#include <compare>
#include <cstdint>
#include <map>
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
    void learn(uint32_t number, std::span<const uint64_t> key, std::span<const uint64_t> outputs);  // for kCompute
    void link(uint32_t call, uint32_t value, uint32_t next);  // for kCall: where to go on after this value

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
        Run(uint64_t seed, uint64_t first, uint64_t shots) : seed_(seed), next_(first), last_(first + shots) {}
        // Plays all shots until each has ended or waits.
        void go_on(const PathSampler& sampler, unsigned threads);
        std::vector<Question> questions(const PathSampler& sampler) const;
        const std::map<Outcome, uint64_t>& outcomes() const { return outcomes_; }
        const std::vector<uint64_t>& visits() const { return visits_; }  // of each piece
        const std::map<std::pair<size_t, Row>, Path>& paths() const { return paths_; }  // by the number of answers and their bits

      private:
        friend class PathSampler;
        struct Shot {
            uint64_t number;
            std::array<uint64_t, 4> random;
            double quiet = 0;  // rate of faults until the next one
            uint32_t piece = 0;
            bool clean = true, played = false;  // played: it waits at the end of the piece, and `bits` is the row
            uint64_t observables = 0, values = 0;
            Row bits, stack, record, answers;
            size_t recorded = 0, answered = 0;  // bits
        };
        struct Part;
        uint64_t seed_, next_, last_;
        std::vector<Shot> waiting_;
        std::map<Outcome, uint64_t> outcomes_;
        std::vector<uint64_t> visits_;
        std::map<std::pair<size_t, Row>, Path> paths_;
    };

  private:
    struct Hash {
        size_t operator()(const Row& row) const;
    };
    struct Definition : Piece {
        bool known = false;
        BitMap bits, coins;
        uint32_t coin_count = 0;
        Row constant;
        BitSets columns;
        std::vector<double> until;  // sums of the rates of the columns up to each
        std::vector<uint32_t> group;
        std::unordered_map<Row, Row, Hash> table;
        std::unordered_map<uint32_t, uint32_t> links;
    };
    Definition& at(uint32_t number);
    void play(const Definition& piece, Run::Shot& shot, Run::Part& part) const;
    bool leave(const Definition& piece, Run::Shot& shot, Run::Part& part) const;
    void follow(Run::Shot& shot, Run::Part& part) const;

    bool keep_;
    std::vector<Definition> pieces_;
};

}  // namespace scaler
