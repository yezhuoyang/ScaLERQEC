// From a circuit to its fault table. One backward pass over the circuit knows at every point which
// output bits an error there flips; together with the noise channels that is the law of a shot.
#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "circuit.hpp"
#include "faults.hpp"

namespace scaler {

using BitSet = std::vector<uint32_t>;  // output bits, sorted, no duplicates

void flip(BitSet& set, const BitSet& other);  // set ^= other

// Which output bits (detector i is bit i, observable j is bit detectors + j) an error flips, if it
// happens at one particular point of the circuit.
struct Sensitivities {
    std::vector<BitSet> x, z;  // an X or a Z error on each qubit
    std::vector<BitSet> rec;   // a flip of each measurement result; complete from its measurement on back

    // sum ^= what the error `pauli` (X, Y or Z) on qubit q flips
    void add(BitSet& sum, char pauli, uint32_t q) const {
        if (pauli != 'Z') flip(sum, x[q]);
        if (pauli != 'X') flip(sum, z[q]);
    }
};

// The state of the pass, and how each instruction changes it. Use walk_backwards.
class BackwardPass {
  public:
    explicit BackwardPass(const std::vector<Instruction>& circuit);

    template <class Visit>
    void run(const std::vector<Instruction>& block, Visit& visit) {
        for (size_t i = block.size(); i-- > 0;) {
            const Instruction& in = block[i];
            if (in.op == Op::kRepeat) {
                for (uint64_t r = 0; r < in.repeat; r++) run(in.body, visit);
                continue;
            }
            size_t end = in.targets.size();
            if (end == 0 && !whole_instruction(in.op)) continue;
            do {
                const size_t first = atom_begin(in, end);
                records_ -= records_per_atom(in.op);
                visit(in, first, end - first, records_, static_cast<const Sensitivities&>(state));
                undo(in, first, end - first);
                end = first;
            } while (end > 0);
        }
    }

    Sensitivities state;

  private:
    static bool whole_instruction(Op op);
    static size_t atom_begin(const Instruction& in, size_t end);
    static uint64_t records_per_atom(Op op);
    void undo(const Instruction& in, size_t first, size_t n);
    void undo_gate(const Instruction& in, const Target* t);
    void flip_anticommuting(char pauli, uint32_t q, const BitSet& set);
    BitSet& record(const Instruction& in, const Target& t);

    uint64_t records_, detectors_;  // before this point
    uint32_t first_observable_;
    std::array<BitSet, 4> scratch_;
};

// Walks backwards through a circuit, with REPEAT unrolled, and calls
//     visit(const Instruction& in, size_t first, size_t n, uint64_t record, const Sensitivities& state)
// for every atom, which is in.targets[first] .. in.targets[first + n - 1]: one target, one pair or one
// Pauli product; for E, ELSE_CORRELATED_ERROR and all annotations it is the whole instruction, even
// without targets. `state` holds what errors right after the atom flip. `record` counts the
// measurement results before the atom: a result of the atom itself is state.rec[record], and its
// target rec[-k] is state.rec[record - k]. Returns the state at the start of the circuit.
// Leakage instructions do not change the state; instructions that are not Clifford throw.
template <class Visit>
Sensitivities walk_backwards(const std::vector<Instruction>& circuit, Visit&& visit) {
    BackwardPass pass(circuit);
    pass.run(circuit, visit);
    return std::move(pass.state);
}

// What a stabilizer flips that the atom creates: the measured operator, or the basis of a reset; empty
// for all other atoms. Applied with probability 1/2 it changes no physics, but it randomizes the
// detectors that are random without noise. The start of the circuit is a reset of all qubits.
BitSet gauge(const Instruction& in, size_t first, size_t n, const Sensitivities& after);

// The law of a noise channel as independent Poisson columns. p[b] is the probability that exactly the errors in the set b
// happen; p[0] is not read, and there are at most 64 sets. If one column for each b != 0 gives the same parities, writes the
// rates and returns true. If not, or if rounding leaves it open, returns false: then an exclusive group is needed.
bool product_rates(std::span<const double> p, double* rate);

// Where the columns of an unmerged fault table come from: entry c describes column c.
struct Sites {
    std::vector<uint32_t> line;     // of the circuit text
    std::vector<int64_t> atom;      // which noise atom, in execution order; -1 for the noise of a measurement
    std::vector<int64_t> record;    // the measurement result or herald that belongs to the atom, or -1
    std::vector<uint32_t> outcome;  // what happens there if this is the atom's only event: 0 nothing; 1, 2, 3 an X, Y, Z error;
                                    // 4 a + b the errors a and b on a pair; 4 + a a herald and the error a. For X_ERROR, Y_ERROR,
                                    // Z_ERROR, E, ELSE_CORRELATED_ERROR and the noise of a measurement 1 is the error itself.
    BitSets qubits;                 // of the atom
};

// Throws if there is an instruction of the leakage dialect. walk_backwards does not mind them.
void refuse_leakage(const std::vector<Instruction>& circuit);

// The columns of a fault table.
enum class Columns {
    kMerged,    // equal faults anywhere in the circuit are one column, with the sum of their rates
    kOutcomes,  // one for every outcome of every noise channel
    kShares,    // those of kMerged, but each one divided among the outcomes and places that it comes from. A channel can lose
                // outcomes: if X and Z errors are independent, a Y error is one of each
};

// The fault table of a Clifford circuit with Pauli noise. If they are not merged, every column belongs to one place, and the
// columns are in the order of the circuit; `sites`, if given (and empty), tells which place.
FaultTable compile(const std::vector<Instruction>& circuit, Columns columns = Columns::kMerged, Sites* sites = nullptr);

}  // namespace scaler
