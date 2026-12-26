// How it works
//
// Give every reset a fresh qubit in |0>, and let every measurement copy its result into a fresh qubit in |0>. Then the
// noiseless circuit is one Clifford unitary V on "virtual" qubits that all start in |0>. A Pauli operator P at time t is
// equivalent to its image V_t^-1 P V_t at the start. An output, or a product of outputs, is a product of Zs on result
// qubits. If it is deterministic without noise, its image is plus or minus a product of Zs. An error flips it if the
// images anticommute.
//
// Now follow an output O backwards through a shot in which qubits leak. Compared with the noiseless circuit, its image
// is multiplied at two kinds of places by a Pauli that depends only on the place, the multiplier mu:
//   * A gate G is skipped because its operand q is leaked. Nothing after this place depends on q, so O acts only on the
//     healthy operand h. The noiseless circuit has G here and the shot does not: mu = O (G O G^-1). This is 1 unless O
//     anticommutes with a certain Pauli tau on h. For a CX with leaked control: tau = X_h and mu = Z_q. For SQRT_XX:
//     tau = X_h and mu = i X_q X_h. SWAP and its relatives have two such pairs, one for O = X_h and one for O = Z_h.
//   * q returns as |b>. If O contains X or Y on q, its mean is 0. If it contains Z_q, that is replaced by its value
//     (-1)^b: mu = (-1)^b Z_q, and tau = X_q.
// In the end the mean of O is 0 unless its image is a product of Zs. So if the x parts of all multipliers are linearly
// independent, an output that has met any of them is random, and all others are what they would be without the leaks.
// This is also the law of the noiseless circuit with every tau applied with probability 1/2, and Z_q with probability
// 1/2 at every return: the *static rule*. All of its columns are known in advance. Two refinements let it cover nearly
// all shots:
//   * A multiplier without x part is a stabilizer of the noiseless state. It has a fixed value, which earlier errors and
//     coins of the same shot may have flipped, and tau is applied if this value is -1.
//   * If mu is a Pauli on q alone (at every return, and for CX, CZ, ..., but not for SQRT_XX), it keeps its value while q
//     is leaked, because errors on leaked qubits do not happen and all else acts on other qubits. All places where the
//     noiseless circuit still has the same operator on q alone form a *run*, and share one coin.
//
// If the x parts of the other multipliers are dependent, the shot goes through the *general algorithm*. It follows the
// state itself, as a stabilizer state of the virtual qubits. At each place it measures mu and applies tau if the result is
// -1, or if mu does not act on q alone, it applies exp(pi/4 mu); both do to all outputs what the multiplier does. A gate
// with two multipliers is undone by rotations.
//
// Dependence is tested with 64-bit sketches of the x parts (a random linear map). Independent sketches prove that the x
// parts are independent, and in all other cases the general algorithm decides. So sketches can cost time, but not
// exactness.
//
// Reading a leaked qubit gives a coin. If 0 and 1 are not equally likely, the result qubit "returns" as |0> or |1>.
#include "leakage.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "compile.hpp"
#include "parallel.hpp"
#include "scaler_gates.h"
#include "streams.hpp"

#if defined(_MSC_VER)
#define SCALER_FN static __forceinline
#else
#define SCALER_FN static inline __attribute__((always_inline))
#endif
#include "scaler_kernel.h"

namespace scaler {
namespace {

constexpr uint32_t kNever = UINT32_MAX;
constexpr uint64_t kGolden = 0x9e3779b97f4a7c15;

// The random choices of a shot besides its events. Each belongs to a place (a site of the circuit), so that adding or
// removing an event does not change what happens elsewhere.
struct Random {
    uint64_t seed;
    uint64_t word(uint64_t place, uint64_t k) const { return mix(seed + (2 * place + k + 1) * kGolden); }
    // Returns i + 1 with probability p[i], else 0. k = 0 or 1: the first or second choice at this place.
    uint32_t pick(uint32_t place, uint32_t /*choice*/, uint32_t k, const double* p, uint32_t n) const {
        double u = static_cast<double>(word(place, k) >> 11) * 0x1p-53;
        for (uint32_t i = 0; i < n; u -= p[i], i++)
            if (u < p[i]) return i + 1;
        return 0;
    }
    bool coin(uint32_t place, uint32_t k) const { return word(place, 0) >> k & 1; }  // pick ignores the bits k < 11
};

// Given choices, and coins that are all 0 except for number `one`. For LeakageSampler::law.
struct Script {
    std::span<const uint8_t> choices;
    size_t one;
    std::map<std::pair<uint32_t, uint32_t>, size_t> coins{};  // their numbers, in the order in which they are asked for
    uint32_t pick(uint32_t, uint32_t choice, uint32_t k, const double*, uint32_t n) const {
        if (choice >= choices.size()) throw std::invalid_argument("too few choices for this circuit");
        const uint32_t c = choices[choice] >> (2 * k) & 3;
        if (c > n) throw std::invalid_argument("impossible choice");
        return c;
    }
    bool coin(uint32_t place, uint32_t k) { return coins.try_emplace({place, k}, coins.size()).first->second == one; }
};

// The seeds of the shots of a stream are a SplitMix64 sequence. It starts at a number from a chunk that the stream never uses.
struct ShotSeeds {
    uint64_t start;
    ShotSeeds(uint64_t seed, Stream kind) {
        uint64_t st[4];
        seed_state(seed, kind, UINT64_MAX, st);
        start = st[0];
    }
    uint64_t operator[](uint64_t shot) const { return mix(start + (shot + 1) * kGolden); }
};

// ---------------------------------------------------------------------------------------------------

// i^phase X^x Z^z. `bits` holds x, then z (each has the same number of words, which the functions below are told), and in the
// general algorithm then a row with the outputs that the operator flips.
struct Pauli {
    std::vector<uint64_t> bits;
    int phase = 0;
};

void multiply(Pauli& a, const uint64_t* b, size_t size, int phase, size_t words) {  // a = a * b
    int swaps = 0;
    for (size_t i = 0; i < words; i++) swaps += std::popcount(a.bits[words + i] & b[i]);
    for (size_t i = 0; i < size; i++) a.bits[i] ^= b[i];
    a.phase = (a.phase + phase + 2 * swaps) & 3;
}
void multiply(Pauli& a, const Pauli& b, size_t words) { multiply(a, b.bits.data(), b.bits.size(), b.phase, words); }

bool anticommute(const uint64_t* a, const uint64_t* b, size_t words) {
    uint64_t sum = 0;
    for (size_t i = 0; i < words; i++) sum ^= (a[i] & b[words + i]) ^ (a[words + i] & b[i]);
    return std::popcount(sum) & 1;
}
bool anticommute(const Pauli& a, const Pauli& b, size_t words) { return anticommute(a.bits.data(), b.bits.data(), words); }

// The lowest bit of x, or SIZE_MAX if there is none.
size_t lowest_x(const Pauli& p, size_t words) {
    for (size_t i = 0; i < words; i++)
        if (p.bits[i]) return 64 * i + std::countr_zero(p.bits[i]);
    return SIZE_MAX;
}

// a = a * the image of a cell
void multiply(Pauli& a, const Images& images, uint32_t cell) {
    const size_t w = images.words, segment = cell / 4;
    const uint64_t* rows = &images.bits[segment * 4 * w];
    if (cell & 1) multiply(a, rows, 2 * w, images.phase[2 * segment], w);
    if (cell & 2) multiply(a, rows + 2 * w, 2 * w, images.phase[2 * segment + 1], w);
    if ((cell & 3) == 3) a.phase = (a.phase + 1) & 3;  // Y = i X Z
}

bool cells_anticommute(const Images& images, uint32_t a, uint32_t b) {
    const size_t w = images.words;
    bool sum = false;
    for (uint32_t i = 0; i < 2; i++)
        for (uint32_t j = 0; j < 2; j++)
            if ((a >> i & 1) && (b >> j & 1))
                sum ^= anticommute(&images.bits[(size_t{a / 4} * 2 + i) * 2 * w], &images.bits[(size_t{b / 4} * 2 + j) * 2 * w], w);
    return sum;
}

// ---------------------------------------------------------------------------------------------------

// Operators on the one or two operands of a gate are named by codes as in scaler_gates.h: 1 X, 2 Z and 3 Y on the first
// operand, plus 4 times that on the second.
Pauli operand_pauli(int code) {
    const uint64_t x = (code & 1) | (code >> 1 & 2), z = (code >> 1 & 1) | (code >> 2 & 2);
    return {{x, z}, std::popcount(x & z)};
}
int code_of(const Pauli& p) {
    const uint64_t x = p.bits[0], z = p.bits[1];
    return static_cast<int>((x & 1) | (z & 1) << 1 | (x & 2) << 1 | (z & 2) << 2);
}
// p = i^turns(p) operand_pauli(code_of(p))
int turns(const Pauli& p) { return (p.phase - std::popcount(p.bits[0] & p.bits[1])) & 3; }

struct GateRules {
    std::array<Pauli, 4> pull;  // U^-1 P U for P = X1, Z1, X2, Z2
    // What it means that the gate is skipped because operand l is leaked: an output (without operand l) is multiplied by
    // mu[k] if it anticommutes with tau[k], a Pauli on the other operand.
    struct Skip {
        int multipliers = 0;
        std::array<int, 2> tau{};
        std::array<Pauli, 2> mu{};
        // With one multiplier: mu acts on operand l alone. Then it commutes with all outputs at this place; if not, it is
        // i or -i times a Pauli whose part on the other operand is tau.
        bool alone = false;
    };
    std::array<Skip, 2> skip;
    // For gates with two multipliers: U^-1 = `pauli` exp(i pi/4 rotations.back()) ... exp(i pi/4 rotations.front()), up to a phase.
    std::vector<int> rotations;
    int pauli = 0;
};

// U p U^-1
Pauli conjugate(const scaler_gate& g, const Pauli& p) {
    Pauli out{{0, 0}, p.phase};
    for (int part = 0; part < 2; part++)  // first the Xs, then the Zs
        for (int q = 0; q < g.qubits; q++) {
            const int i = 2 * q + part;
            if (p.bits[part] >> q & 1) multiply(out, operand_pauli(g.image[i]), 1), out.phase ^= g.negative >> i << 1 & 2;
        }
    return out;
}

// What a two-qubit Clifford operation does to X1, Z1, X2 and Z2, without the signs, as four codes of 4 bits. Every operation
// is a product of rotations exp(i pi/4 B). The map gives the last factor of a shortest product, and the rest of it.
const std::map<int, std::pair<int, int>>& last_rotation() {
    static const std::map<int, std::pair<int, int>> table = [] {
        std::map<int, std::pair<int, int>> t{{0x8421, {0, 0}}};
        std::vector<int> queue{0x8421};
        for (size_t k = 0; k < queue.size(); k++)
            for (int b = 1; b < 16; b++) {
                int next = 0;
                for (int shift = 0; shift < 16; shift += 4) {
                    const int p = queue[k] >> shift & 15;
                    next |= (anticommute(operand_pauli(p), operand_pauli(b), 1) ? p ^ b : p) << shift;
                }
                if (t.try_emplace(next, b, queue[k]).second) queue.push_back(next);
            }
        return t;
    }();
    return table;
}

GateRules rules_of(const scaler_gate& g) {
    GateRules r;
    const int generators = 2 * g.qubits;
    for (int i = 0; i < generators; i++)
        for (int c = 1; c < 1 << generators; c++)
            if (const Pauli image = conjugate(g, operand_pauli(c)); code_of(image) == 1 << i) {
                r.pull[i] = operand_pauli(c);
                r.pull[i].phase = (r.pull[i].phase + turns(image)) & 3;
            }
    if (g.qubits == 1) return r;

    for (int l = 0; l < 2; l++) {
        const int shift = l ? 0 : 2;  // of codes on the healthy operand
        std::array<Pauli, 4> mu;
        std::vector<int> unchanged;
        for (int c = 1; c < 4; c++) {
            const Pauli before = operand_pauli(c << shift);
            mu[c] = before;
            multiply(mu[c], conjugate(g, before), 1);
            if (code_of(mu[c]) == 0) unchanged.push_back(c);
        }
        if (unchanged.size() == 1) {
            const Pauli& m = mu[unchanged[0] == 1 ? 2 : 1];
            r.skip[l] = {1, {unchanged[0], 0}, {m, {}}, (code_of(m) >> shift & 3) == 0};
        } else if (unchanged.empty()) {
            r.skip[l] = {2, {2, 1}, {mu[1], mu[2]}, false};  // X anticommutes with Z, and Z with X
        }
    }
    if (r.skip[0].multipliers < 2 && r.skip[1].multipliers < 2) return r;

    int target = 0;
    for (int i = 0; i < 4; i++) target |= code_of(r.pull[i]) << 4 * i;
    while (target != 0x8421) {
        const auto [b, rest] = last_rotation().at(target);
        r.rotations.insert(r.rotations.begin(), b);
        target = rest;
    }
    std::array<int, 4> sign;  // that the rotations give to the four images
    for (int i = 0; i < 4; i++) {
        Pauli p = operand_pauli(1 << i);
        for (int b : r.rotations)
            if (Pauli turned = operand_pauli(b); anticommute(p, turned, 1)) {
                multiply(turned, p, 1);  // exp(i pi/4 B) P exp(-i pi/4 B) = i B P
                turned.phase = (turned.phase + 1) & 3;
                p = turned;
            }
        sign[i] = turns(p);
    }
    for (int c = 0; c < 16; c++) {
        bool ok = true;
        for (int i = 0; i < 4; i++)
            ok &= (sign[i] != turns(r.pull[i])) == anticommute(r.pull[i], operand_pauli(c), 1);
        if (ok) r.pauli = c;
    }
    return r;
}

const GateRules& gate_rules(int gate) {
    static const std::vector<GateRules> table = [] {
        std::vector<GateRules> t;
        for (const scaler_gate& g : scaler_gates) t.push_back(rules_of(g));
        return t;
    }();
    return table[gate];
}

// ---------------------------------------------------------------------------------------------------

// A stabilizer state of the virtual qubits: the Pauli `frame` applied to a state that is stabilized by all of `extra` and
// by all products of Zs that commute with them. The x parts of `extra` are independent, and only extra[i] has bit
// pivot[i] of x. The operators keep their memory from one shot to the next.
class VirtualState {
  public:
    // All qubits are in |0>. Operators have x and z of `words` words each, and `size` words altogether.
    void start(size_t words, size_t size) {
        words_ = words;
        count_ = 0;
        frame_.bits.assign(size, 0);
    }
    const Pauli& frame() const { return frame_; }
    std::span<const Pauli> extra() const { return {extra_.data(), count_}; }

    void flip(const Pauli& p) {  // phases do not matter in the frame
        for (size_t i = 0; i < p.bits.size(); i++) frame_.bits[i] ^= p.bits[i];
    }

    // Applies exp(i pi/4 b).
    void rotate(const Pauli& b) {
        if (anticommute(frame_, b, words_)) flip(b);
        if (!take_anticommuting(b)) return;
        reduced_ = b;
        multiply(reduced_, taken_, words_);
        reduced_.phase = (reduced_.phase + 1) & 3;
        insert_reduced();
    }

    // Measures b and returns the result; coin() decides if it is random.
    template <class Coin>
    bool measure(const Pauli& b, const Coin& coin) {
        const bool flipped = anticommute(frame_, b, words_);
        if (!take_anticommuting(b)) return flipped != (reduced_.phase == 2);
        const bool result = coin();
        if (result != flipped) flip(taken_);
        reduced_ = b;
        insert_reduced();
        return result;
    }

  private:
    static bool bit(const Pauli& p, size_t i) { return p.bits[i / 64] >> (i % 64) & 1; }

    // Multiplies `reduced_` by stabilizers so that x has none of the pivot bits.
    void reduce() {
        for (size_t i = 0; i < count_; i++)
            if (bit(reduced_, pivot_[i])) multiply(reduced_, extra_[i], words_);
    }

    // Adds the stabilizer `reduced_` (after reducing it). `taken_` anticommutes with it and commutes with all others.
    void insert_reduced() {
        reduce();
        const size_t p = lowest_x(reduced_, words_);
        if (p == SIZE_MAX) {  // a product of Zs. Its sign must be +.
            if (reduced_.phase == 2) flip(taken_);
            return;
        }
        for (size_t i = 0; i < count_; i++)
            if (bit(extra_[i], p)) multiply(extra_[i], reduced_, words_);
        if (count_ == extra_.size()) extra_.emplace_back(), pivot_.push_back(0);
        std::swap(extra_[count_], reduced_);
        pivot_[count_++] = p;
    }

    // Finds a stabilizer that anticommutes with b, puts it into `taken_`, and keeps only those that commute with b. If there is
    // none, b is a stabilizer up to its sign, and `reduced_` is that sign.
    bool take_anticommuting(const Pauli& b) {
        reduced_ = b;
        reduce();
        const size_t p = lowest_x(reduced_, words_);
        if (p != SIZE_MAX) {  // it can be a product of Zs
            taken_.bits.assign(b.bits.size(), 0);
            taken_.phase = 0;
            const auto z = [&](size_t i) { taken_.bits[words_ + i / 64] ^= uint64_t{1} << (i % 64); };
            z(p);
            for (size_t i = 0; i < count_; i++)
                if (bit(extra_[i], p)) z(pivot_[i]);
        } else {
            size_t i = 0;
            while (i < count_ && !anticommute(extra_[i], b, words_)) i++;
            if (i == count_) return false;
            std::swap(taken_, extra_[i]);
            std::swap(extra_[i], extra_[--count_]);
            pivot_[i] = pivot_[count_];
        }
        for (size_t i = 0; i < count_; i++)
            if (anticommute(extra_[i], b, words_)) multiply(extra_[i], taken_, words_);
        return true;
    }

    size_t words_ = 0, count_ = 0;  // the first `count_` of the extra stabilizers are valid
    std::vector<Pauli> extra_;
    std::vector<size_t> pivot_;
    Pauli frame_, reduced_, taken_;
};

// ---------------------------------------------------------------------------------------------------

[[noreturn]] void fail(const Instruction& in, const std::string& what) {
    throw std::invalid_argument("line " + std::to_string(in.line) + ": " + what);
}

int pauli_code(char pauli) { return pauli == 'X' ? 1 : pauli == 'Z' ? 2 : 3; }

struct BitSetHash {
    size_t operator()(const BitSet& s) const {
        uint64_t h = s.size();
        for (uint32_t b : s) h = mix(h + b + kGolden);
        return static_cast<size_t>(h);
    }
};

}  // namespace

// ---------------------------------------------------------------------------------------------------

// Walks once backwards through the circuit, to learn what errors flip, and once forwards, for all the rest.
struct LeakageSampler::Builder {
    struct Atom {  // as in walk_backwards
        const Instruction* in;
        const Target* t;
        size_t n;
        uint64_t record;
    };
    struct Qubit {
        uint32_t segment = 0;
        // The Pauli c on the qubit now is code[c] of its segment, times -1 if bit c of `negative` is set.
        std::array<uint32_t, 4> code{0, 1, 2, 3};
        uint32_t negative = 0;
        bool may_leak = false;
        std::vector<Site> sites;
        // The multipliers on this qubit alone that still are operators on it alone: x and z of the image, and the first site.
        std::vector<std::pair<std::vector<uint64_t>, uint32_t>> runs;
    };
    struct Event {
        double p;  // its probability, and in `leaks` and `flips` its rate
        uint32_t time;
        Origin origin;
        std::vector<Part> parts;
        uint32_t group = 0;
    };
    struct Collapse {  // a measurement of the operator cell or -cell, or the hidden measurement of a reset
        uint32_t cell;
        bool negative, is_record;
    };

    LeakageSampler& s;
    const std::map<std::string, Repump>& repumps;
    const double leaked_one;
    const std::vector<Instruction> circuit;
    const CircuitCounts counts;

    std::vector<Atom> atoms;       // the last one first
    std::vector<uint32_t> behind;  // the columns of the segments and results that begin at the atoms, the first ones last
    std::unordered_map<BitSet, uint32_t, BitSetHash> column_ids{{BitSet{}, 0}};
    std::vector<const BitSet*> column_sets{&column_ids.begin()->first};

    uint32_t time = 0, segments = 0;  // so far
    std::vector<Qubit> qubits;
    std::vector<uint32_t> born;     // when each virtual qubit appears
    std::vector<uint32_t> records;  // the segment of each measurement result
    std::vector<Collapse> collapses;
    std::vector<Event> leaks, flips;
    std::vector<Event> chain;  // the E and ELSE_CORRELATED_ERROR instructions that belong together
    double chain_rest = 1;     // the probability that none of them has happened

    Builder(LeakageSampler& sampler, std::string_view text, const std::map<std::string, Repump>& r, double one)
        : s(sampler), repumps(r), leaked_one(one), circuit(parse_circuit(text)), counts(count(circuit)), qubits(counts.qubits) {
        walk_back();
        for (uint32_t q = 0; q < counts.qubits; q++) begin_fresh(q, 'Z');
        for (size_t i = atoms.size(); i-- > 0; time++) forward(atoms[i]);
        close_chain();
        find_gauges();
        finish();
    }

    uint32_t column(const BitSet& set) {
        const auto [it, added] = column_ids.try_emplace(set, static_cast<uint32_t>(column_ids.size()));
        if (added) column_sets.push_back(&it->first);
        return it->second;
    }

    void walk_back() {
        const auto push = [&](const BitSet& set) { behind.push_back(column(set)); };
        size_t all_segments = counts.qubits, all_virtuals = counts.qubits;
        const Sensitivities start = walk_backwards(
            circuit, [&](const Instruction& in, size_t first, size_t n, uint64_t record, const Sensitivities& state) {
                atoms.push_back({&in, in.targets.data() + first, n, record});
                const std::vector<uint32_t> on = coupled(atoms.back());
                for (size_t i = on.size(); i-- > 0;) push(state.z[on[i]]), push(state.x[on[i]]);
                const bool result = measurements_of(in) > 0;
                if (result) push(state.rec[record]);
                all_segments += on.size() + result;
                all_virtuals += result + (in.op == Op::kReset || in.op == Op::kMeasureReset);
            });
        for (size_t q = counts.qubits; q-- > 0;) push(start.z[q]), push(start.x[q]);

        s.layout_ = Layout(static_cast<uint32_t>(counts.detectors), static_cast<uint32_t>(counts.observables));
        const size_t w = s.images_.words = std::max<size_t>(1, (all_virtuals + 63) / 64);
        if (all_segments * w > size_t{1} << 27)
            throw std::invalid_argument("the circuit is too large for LeakageSampler: its tables would need more than 4 GB");
        s.images_.bits.resize(all_segments * 4 * w);
        s.images_.phase.resize(all_segments * 2);
        s.column_.resize(all_segments * 4);
    }

    // The qubits that an atom couples to something else, measures or resets, so that a new segment begins.
    static std::vector<uint32_t> coupled(const Atom& a) {
        std::vector<uint32_t> on;
        switch (a.in->op) {
            case Op::kUnitary:
                if (a.n < 2 || a.t[0].kind == Target::kSweep || a.t[1].kind == Target::kSweep) return on;
                break;
            case Op::kPauliProductS:
            case Op::kMeasure:
            case Op::kReset:
            case Op::kMeasureReset:
            case Op::kMeasurePair:
            case Op::kMeasureProduct: break;
            default: return on;
        }
        for (const Target* t = a.t; t < a.t + a.n; t++)
            if (t->kind != Target::kRecord && std::find(on.begin(), on.end(), t->value) == on.end()) on.push_back(t->value);
        return on;
    }

    // ---- images and segments

    size_t w() const { return s.images_.words; }
    Pauli identity() const { return {std::vector<uint64_t>(2 * w(), 0), 0}; }
    // The Pauli with this code on one virtual qubit.
    Pauli single(size_t v, int code) const {
        Pauli p = identity();
        if (code & 1) p.bits[v / 64] = uint64_t{1} << (v % 64);
        if (code & 2) p.bits[w() + v / 64] = uint64_t{1} << (v % 64);
        p.phase = code == 3;
        return p;
    }
    Pauli image(uint32_t cell, bool negative = false) const {
        Pauli p = identity();
        multiply(p, s.images_, cell);
        if (negative) p.phase ^= 2;
        return p;
    }
    // The Pauli with this code on qubit q now.
    uint32_t cell(uint32_t q, int code) const { return 4 * qubits[q].segment + qubits[q].code[code]; }
    bool negative(uint32_t q, int code) const { return qubits[q].negative >> code & 1; }
    Pauli image(uint32_t q, int code) const { return image(cell(q, code), negative(q, code)); }
    // The image of an operator on the operands of a gate.
    Pauli image(const Pauli& p, const Target* operands) const {
        Pauli out = identity();
        out.phase = p.phase;
        for (int part = 0; part < 2; part++)
            for (int i = 0; i < 2; i++)
                if (p.bits[part] >> i & 1) multiply(out, image(operands[i].value, part + 1), w());
        return out;
    }
    bool fixed(const Pauli& p) const { return lowest_x(p, w()) == SIZE_MAX; }
    uint64_t sketch(const Pauli& p) const {
        uint64_t sum = 0;
        for (size_t i = 0; i < w(); i++)
            for (uint64_t b = p.bits[i]; b; b &= b - 1) sum ^= mix((64 * i + std::countr_zero(b) + 1) * kGolden);
        return sum;
    }

    uint32_t next_column() {
        const uint32_t c = behind.back();
        behind.pop_back();
        return c;
    }
    uint32_t begin_segment(const Pauli& x, const Pauli& z, uint32_t column_x, uint32_t column_z) {
        std::copy(x.bits.begin(), x.bits.end(), s.images_.bits.begin() + size_t{segments} * 4 * w());
        std::copy(z.bits.begin(), z.bits.end(), s.images_.bits.begin() + (size_t{segments} * 4 + 2) * w());
        s.images_.phase[2 * segments] = static_cast<uint8_t>(x.phase);
        s.images_.phase[2 * segments + 1] = static_cast<uint8_t>(z.phase);
        BitSet y = *column_sets[column_x];
        flip(y, *column_sets[column_z]);
        s.column_[4 * segments + 1] = column_x;
        s.column_[4 * segments + 2] = column_z;
        s.column_[4 * segments + 3] = column(y);
        return segments++;
    }
    void begin_segment(uint32_t q, const Pauli& x, const Pauli& z) {
        const uint32_t column_x = next_column(), column_z = next_column();
        Qubit& a = qubits[q];
        a.segment = begin_segment(x, z, column_x, column_z);
        a.code = {0, 1, 2, 3};
        a.negative = 0;
        std::vector<uint64_t> y = x.bits;
        for (size_t i = 0; i < y.size(); i++) y[i] ^= z.bits[i];
        std::erase_if(a.runs, [&](const auto& run) { return run.first != x.bits && run.first != z.bits && run.first != y; });
    }
    // Qubit q is reset. The image of the operator that stabilizes it now is Z on a new virtual qubit.
    void begin_fresh(uint32_t q, char basis) {
        const int x = basis == 'X' ? 2 : basis == 'Y' ? 3 : 1, z = basis == 'Z' ? 2 : 1;
        const size_t v = born.size();
        begin_segment(q, single(v, x), single(v, z));
        born.push_back(time);
    }
    // Appends a measurement result, the value of the operator `measured`.
    uint32_t begin_record(const Pauli& measured, bool inverted) {
        Pauli z = single(born.size(), 2);
        multiply(z, measured, w());
        if (inverted) z.phase ^= 2;
        const uint32_t r = begin_segment(single(born.size(), 1), z, next_column(), 0);
        born.push_back(time);
        records.push_back(r);
        collapses.push_back({4 * r + 2, inverted, true});
        return r;
    }

    // ---- sites

    Site& add_site(uint32_t q, Site::Kind kind) {
        std::vector<Site>& sites = qubits[q].sites;
        sites.push_back({time, kind});
        sites.back().run = static_cast<uint32_t>(sites.size() - 1);
        return sites.back();
    }
    // What a multiplier does in the static rule.
    void set_rule(Site& site, const Pauli& mu) {
        int ys = 0;
        site.since = time;
        for (size_t i = 0; i < w(); i++) {
            ys += std::popcount(mu.bits[i] & mu.bits[w() + i]);
            for (uint64_t b = mu.bits[w() + i]; b; b &= b - 1) site.since = std::min(site.since, born[64 * i + std::countr_zero(b)]);
        }
        site.rule = fixed(mu) ? Site::kFixed : Site::kCoins;
        site.value = ((mu.phase - ys) & 3) == 2;
        site.sketch[0] = sketch(mu);
    }
    // The same for a multiplier that acts on q alone. It belongs to a run.
    void set_rule(Site& site, const Pauli& mu, uint32_t q) {
        set_rule(site, mu);
        auto& runs = qubits[q].runs;
        const auto run = std::find_if(runs.begin(), runs.end(), [&](const auto& r) { return r.first == mu.bits; });
        if (run != runs.end()) site.run = run->second;
        else runs.push_back({mu.bits, site.run});
    }

    // ---- events

    // An error on one or two cells, which happens unless q or `other` is leaked.
    Part part(uint32_t q, uint32_t other, uint32_t cell, uint32_t second = 0) {
        BitSet sum = *column_sets[s.column_[cell]];
        flip(sum, *column_sets[s.column_[second]]);
        return {time, q, other, 0, column(sum), {cell, second}};
    }

    void leak(const Instruction& in, uint32_t q, double p) {
        if (p == 0) return;
        const Part first{time, q, kNobody, 0, 0, {static_cast<uint32_t>(qubits[q].sites.size()), 0}};
        if (p == 1) s.certain_leaks_.push_back(first);
        else leaks.push_back({-std::log1p(-p), time, {in.line, {q, kNobody}, {0, 0}}, {first}});
        qubits[q].may_leak = true;
    }

    // A channel with 2^k - 1 outcomes besides "nothing": outcome b is the product of the outcomes 2^i for the bits i of b.
    void channel(std::vector<Event> outcomes) {
        std::vector<double> p{0.0}, rate(outcomes.size() + 1);
        for (const Event& o : outcomes) p.push_back(o.p);
        if (!product_rates(p, rate.data())) return exclusive(std::move(outcomes));
        for (size_t b = 1; b < p.size(); b++) {
            outcomes[b - 1].p = rate[b];
            if (rate[b] > 0) flips.push_back(std::move(outcomes[b - 1]));
        }
    }
    // Outcomes that exclude each other. With the rest of the probability nothing happens.
    void exclusive(std::vector<Event> outcomes) {
        double sum = 0;
        for (const Event& o : outcomes) sum += o.p;
        if (sum > 1)  // Stim allows 1.0000001
            for (Event& o : outcomes) o.p /= sum;
        const double nothing = std::max(0.0, 1 - sum);
        const auto top = std::max_element(outcomes.begin(), outcomes.end(), [](const Event& a, const Event& b) { return a.p < b.p; });
        if (top->p > nothing) {
            // Let the likeliest outcome always happen, and the others undo it. Then "nothing" never has a small probability.
            const std::vector<Part> always = std::move(top->parts);
            sum = 1 - top->p;
            top->p = nothing;
            top->parts.clear();
            top->origin.pauli[0] = top->origin.pauli[1] = 0;
            for (Event& o : outcomes) o.parts.insert(o.parts.end(), always.begin(), always.end());
            s.certain_flips_.insert(s.certain_flips_.end(), always.begin(), always.end());
        }
        if (!(sum > 0)) return;
        s.groups_++;
        for (Event& o : outcomes) {
            o.p *= -std::log1p(-sum) / sum;
            o.group = s.groups_;
            if (o.p > 0) flips.push_back(std::move(o));
        }
    }
    // A Pauli channel on one or two qubits. p has the probabilities of X, Y, Z or of IX, IY, ..., ZZ.
    void pauli_channel(const Atom& a, const std::vector<double>& p) {
        constexpr int code[4] = {0, 1, 3, 2};  // of I, X, Y, Z
        const uint32_t q = a.t[0].value, partner = a.n == 2 ? a.t[1].value : kNobody;
        std::vector<Event> outcomes(p.size());
        for (int i = 1; i <= static_cast<int>(p.size()); i++) {
            const int first = code[a.n == 2 ? i / 4 : i], second = a.n == 2 ? code[i % 4] : 0;
            outcomes[(first | second << 2) - 1] = {
                p[i - 1], time, {a.in->line, {q, partner}, {uint8_t(first), uint8_t(second)}},
                {part(q, partner, cell(q, first), second ? cell(partner, second) : 0)}};
        }
        channel(std::move(outcomes));
    }
    void heralded_channel(const Atom& a, const std::vector<double>& p) {
        const uint32_t q = a.t->value;
        refuse_leaked(a);
        const uint32_t herald = 4 * begin_record(identity(), false) + 1;
        std::vector<Event> outcomes;
        for (int i = 0; i < 4; i++) {
            constexpr int code[4] = {0, 1, 3, 2};  // of I, X, Y, Z
            outcomes.push_back({p[i], time, {a.in->line, {q, kNobody}, {uint8_t(code[i]), 0}},
                                {part(q, kNobody, herald, cell(q, code[i]))}});
        }
        exclusive(std::move(outcomes));
    }
    void correlated_error(const Atom& a) {
        const double p = a.in->arg();
        if (a.in->op == Op::kCorrelatedError) {
            close_chain();
            chain_rest = 1;
        }
        Event e{chain_rest * p, time, {a.in->line, {kNobody, kNobody}, {0, 0}}, {}};
        chain_rest *= 1 - p;
        for (size_t i = 0; i < a.n; i++) {
            const uint32_t q = a.t[i].value;
            const int code = pauli_code(a.t[i].pauli);
            e.parts.push_back(part(q, kNobody, cell(q, code)));
            if (i < 2) e.origin.qubit[i] = q, e.origin.pauli[i] = static_cast<uint8_t>(code);
        }
        chain.push_back(std::move(e));
    }
    void close_chain() {
        if (chain.size() == 1) channel(std::move(chain));
        else if (chain.size() > 1) exclusive(std::move(chain));
        chain.clear();
    }

    // ---- the operations

    void forward(const Atom& a) {
        const Instruction& in = *a.in;
        const uint32_t q = a.n ? a.t->value : 0;
        const double p = in.arg();
        switch (in.op) {
            case Op::kUnitary:
                if (a.n == 1) return one_qubit_gate(q, gate_rules(in.gate));
                if (a.t[0].kind == Target::kQubit && a.t[1].kind == Target::kQubit) return two_qubit_gate(a);
                return feedback(a);
            case Op::kPauliProductS: return product_gate(a);
            case Op::kReset: return reset(q, in.basis);
            case Op::kMeasure:
            case Op::kMeasureReset:
            case Op::kMeasurePair:
            case Op::kMeasureProduct:
            case Op::kMeasurePad: return measure(a);
            case Op::kXError: return pauli_channel(a, {p, 0, 0});
            case Op::kYError: return pauli_channel(a, {0, p, 0});
            case Op::kZError: return pauli_channel(a, {0, 0, p});
            case Op::kDepolarize1: return pauli_channel(a, std::vector<double>(3, p / 3));
            case Op::kDepolarize2: return pauli_channel(a, std::vector<double>(15, p / 15));
            case Op::kPauliChannel1:
            case Op::kPauliChannel2: return pauli_channel(a, in.args);
            case Op::kHeraldedErase: return heralded_channel(a, std::vector<double>(4, p / 4));
            case Op::kHeraldedPauliChannel1: return heralded_channel(a, in.args);
            case Op::kCorrelatedError:
            case Op::kElseCorrelatedError: return correlated_error(a);
            case Op::kLeakage: return leak(in, q, p);
            case Op::kLeakageInteraction: return interaction(in, q, a.t[1].value);
            case Op::kLevelTransition: return transition(in, q);
            case Op::kHeraldLeakage: {
                const uint32_t r = begin_record(identity(), false);
                if (qubits[q].may_leak) add_site(q, Site::kHerald).cell[0] = 4 * r + 1;
                return;
            }
            case Op::kObservableInclude:
                for (size_t i = 0; i < a.n; i++)
                    if (a.t[i].kind != Target::kRecord)
                        fail(in, "LeakageSampler supports only measurement results in OBSERVABLE_INCLUDE");
                return;
            default: return;  // annotations and I_ERROR. walk_backwards has refused what is not Clifford.
        }
    }

    void one_qubit_gate(uint32_t q, const GateRules& rules) {
        const auto [old_code, old_negative] = std::pair(qubits[q].code, qubits[q].negative);
        Pauli y = rules.pull[0];
        multiply(y, rules.pull[1], 1);
        y.phase = (y.phase + 1) & 3;
        qubits[q].negative = 0;
        for (int c = 1; c < 4; c++) {  // the Pauli c now was U^-1 c U before the gate
            const Pauli& before = c == 3 ? y : rules.pull[c - 1];
            qubits[q].code[c] = old_code[code_of(before)];
            qubits[q].negative |= ((old_negative >> code_of(before) & 1) ^ uint32_t(turns(before) == 2)) << c;
        }
    }

    void two_qubit_gate(const Atom& a) {
        const GateRules& rules = gate_rules(a.in->gate);
        std::array<Pauli, 4> p;
        for (int i = 0; i < 4; i++) p[i] = image(rules.pull[i], a.t);
        for (int i = 0; i < 2; i++) begin_segment(a.t[i].value, p[2 * i], p[2 * i + 1]);
        for (int l = 0; l < 2; l++) {
            const uint32_t q = a.t[l].value, partner = a.t[1 - l].value;
            const GateRules::Skip& skip = rules.skip[l];
            if (!qubits[q].may_leak || skip.multipliers == 0) continue;
            Site& site = add_site(q, Site::kGate);
            site.gate = static_cast<uint8_t>(a.in->gate);
            site.other = partner;
            const int code = code_of(skip.mu[0]);
            site.cell = {cell(a.t[0].value, code & 3), cell(a.t[1].value, code >> 2), cell(partner, skip.tau[0])};
            site.negative = turns(skip.mu[0]) >= 2;
            site.alone = skip.alone;
            const Pauli mu = image(skip.mu[0], a.t);
            if (skip.multipliers == 2) {
                // Coins on both, even if one of them is fixed: then its sketch is 0, and the general algorithm takes over.
                site.cell[3] = cell(partner, skip.tau[1]);
                site.rule = Site::kCoins;
                site.sketch = {sketch(mu), sketch(image(skip.mu[1], a.t))};
            } else if (skip.alone) {
                set_rule(site, mu, q);
            } else if (!fixed(mu)) {
                set_rule(site, mu);
            }  // Else mu commutes with all outputs that are not random, and does not multiply them.
        }
    }

    // X, Y or Z on a qubit if a measurement result is 1. If the qubit is leaked, it makes no difference.
    void feedback(const Atom& a) {
        const bool first = a.t[0].kind == Target::kQubit;
        const Target &bit = a.t[first ? 1 : 0], &target = a.t[first ? 0 : 1];
        if (bit.kind != Target::kRecord || target.kind != Target::kQubit) return;
        const std::string& name = a.in->name;
        const Pauli applied = image(target.value, name == "CX" || name == "XCZ" ? 1 : name == "CZ" ? 2 : 3);
        const Pauli result = image(4 * records[a.record - bit.value] + 2);
        std::array<Pauli, 2> p{image(target.value, 1), image(target.value, 2)};
        for (Pauli& x : p)
            if (anticommute(x, applied, w())) multiply(x, result, w());
        begin_segment(target.value, p[0], p[1]);
    }

    static int code_in(const Atom& a, size_t i) { return pauli_code(a.t[i].kind == Target::kPauli ? a.t[i].pauli : a.in->basis); }

    // Begins new segments after an operation that maps X and Z on its qubits to themselves, or if they anticommute with the
    // image `product`, to `factor` times them.
    void begin_segments(const Atom& a, const Pauli& product, const Pauli& factor) {
        const std::vector<uint32_t> on = coupled(a);
        std::vector<Pauli> p;
        for (uint32_t q : on)
            for (int c = 1; c < 3; c++) {
                const Pauli old = image(q, c);
                p.push_back(anticommute(old, product, w()) ? factor : identity());
                multiply(p.back(), old, w());
            }
        for (size_t i = 0; i < on.size(); i++) begin_segment(on[i], p[2 * i], p[2 * i + 1]);
    }

    // SPP: exp(-i pi/4 Q) for a product Q of Paulis. SPP_DAG is the inverse.
    void product_gate(const Atom& a) {
        Product gate;
        gate.negative = a.in->name == "SPP_DAG";
        Pauli product = identity();
        for (size_t i = 0; i < a.n; i++) {
            multiply(product, image(a.t[i].value, code_in(a, i)), w());
            gate.negative ^= a.t[i].inverted;
        }
        Pauli factor = product;  // the inverse gate maps P to i Q P
        factor.phase = (factor.phase + (gate.negative ? 3 : 1)) & 3;
        begin_segments(a, product, factor);
        for (size_t i = 0; i < a.n; i++) {
            gate.qubits.push_back(a.t[i].value);
            gate.cells.push_back(cell(a.t[i].value, code_in(a, i)));
        }
        for (uint32_t q : coupled(a)) {
            if (!qubits[q].may_leak) continue;
            Site& site = add_site(q, Site::kProduct);
            site.other = static_cast<uint32_t>(s.products_.size());
            if (!fixed(product)) set_rule(site, product);  // else nothing to do, as in two_qubit_gate
        }
        s.products_.push_back(std::move(gate));
    }

    void refuse_leaked(const Atom& a) const {
        for (size_t i = 0; i < a.n; i++)
            if (qubits[a.t[i].value].may_leak)
                fail(*a.in, a.in->name + " acts on qubit " + std::to_string(a.t[i].value) +
                                ", which may be leaked there; its effect is not defined then");
    }

    void measure(const Atom& a) {
        const Instruction& in = *a.in;
        const uint32_t q = a.t->value;
        const bool pad = in.op == Op::kMeasurePad, alone = in.op == Op::kMeasure || in.op == Op::kMeasureReset;
        Pauli measured = identity();
        bool inverted = pad && a.t->value;
        for (size_t i = 0; i < a.n && !pad; i++) {
            multiply(measured, image(a.t[i].value, code_in(a, i)), w());
            inverted ^= a.t[i].inverted;
        }
        if (!alone && !pad) refuse_leaked(a);
        const Pauli recorded = single(born.size(), 1);  // X on the result, which errors on the measured qubits also flip
        const uint32_t r = begin_record(measured, inverted);
        if (alone) {
            const uint32_t choice = leaked_one == 0.5 ? 0 : s.choices_++;
            if (qubits[q].may_leak) {
                Site& site = add_site(q, leaked_one == 0.5 ? Site::kReadout : Site::kBiasedReadout);
                site.cell = {4 * r + 2, 4 * r + 1};
                site.negative = inverted;
                site.choice = choice;
                if (leaked_one != 0.5) set_rule(site, image(4 * r + 2, inverted));
            }
        }
        if (in.op == Op::kMeasureReset) reset(q, in.basis);
        else if (!pad) begin_segments(a, measured, recorded);
        if (in.arg() > 0)  // the result is wrong, also if the qubit is leaked
            channel({{in.arg(), time, {in.line, {kNobody, kNobody}, {0, 0}}, {part(kNobody, kNobody, 4 * r + 1)}}});
    }

    void reset(uint32_t q, char basis) {
        if (qubits[q].may_leak) add_site(q, Site::kReset);
        qubits[q].may_leak = false;
        collapses.push_back({cell(q, pauli_code(basis)), negative(q, pauli_code(basis)), false});
        begin_fresh(q, basis);
    }

    void interaction(const Instruction& in, uint32_t q, uint32_t partner) {
        const uint32_t choice = s.choices_++;
        if (!qubits[q].may_leak) return;
        Site& site = add_site(q, Site::kPartner);
        site.other = partner;
        site.cell = {cell(partner, 1), cell(partner, 3), cell(partner, 2)};
        site.choice = choice;
        site.odds = odds({in.arg(0), in.arg(1), in.arg(2), in.arg(3)});
        if (in.arg(3) > 0) qubits[partner].may_leak = true;
    }

    void transition(const Instruction& in, uint32_t q) {
        const auto it = repumps.find(in.tag);
        if (it == repumps.end()) fail(in, "no transition named '" + in.tag + "' was given");
        const uint32_t choice = s.choices_++;
        if (!qubits[q].may_leak) return;
        const auto [to_zero, to_one] = it->second;
        const bool certain = to_zero + to_one >= 1;
        Site& site = add_site(q, Site::kRepump);
        site.cell = {cell(q, 2), cell(q, 1)};
        site.negative = negative(q, 2);
        site.choice = choice;
        site.odds = odds({to_zero, certain ? 1 : to_one, 0, 0});  // so that no rounding error leaves the qubit leaked
        set_rule(site, image(q, 2), q);
        if (certain) qubits[q].may_leak = false;
    }

    uint32_t odds(const std::array<double, 4>& p) {
        const size_t i = std::find(s.odds_.begin(), s.odds_.end(), p) - s.odds_.begin();
        if (i == s.odds_.size()) s.odds_.push_back(p);
        return static_cast<uint32_t>(i);
    }

    // ---- outputs that are random without noise

    uint32_t row_bit(uint32_t output) const {
        return output < counts.detectors ? output : 8 * s.layout_.det_bytes + (output - static_cast<uint32_t>(counts.detectors));
    }

    void find_gauges() {
        std::vector<std::vector<uint32_t>> outputs(counts.detectors + counts.observables);  // Z on their results
        size_t detector = counts.detectors;
        for (const Atom& a : atoms) {  // from the last one to the first
            if (a.in->op != Op::kDetector && a.in->op != Op::kObservableInclude) continue;
            auto& out = outputs[a.in->op == Op::kDetector ? --detector : counts.detectors + static_cast<size_t>(a.in->arg())];
            for (size_t i = 0; i < a.n; i++) out.push_back(4 * records[a.record - a.t[i].value] + 2);
        }
        // The x parts of the images of these outputs span a space. Each basis vector belongs to one of the outputs; `members`
        // are all outputs that contain it. A coin on each set of members makes the right combinations of outputs random.
        struct Vector {
            Pauli p;                  // the image of its output, times those of
            std::vector<size_t> sum;  // these basis outputs (without the last one, which is its own)
        };
        std::vector<Vector> basis;
        std::vector<BitSet> members;
        std::vector<uint64_t> sketches;
        for (uint32_t i = 0; i < outputs.size(); i++) {
            Vector v{identity(), {}};
            for (uint32_t c : outputs[i]) multiply(v.p, s.images_, c);
            if (fixed(v.p)) continue;
            s.gauges_.push_back({row_bit(i), outputs[i]});
            std::vector<char> used(basis.size(), 0);  // whether the output contains the basis output k
            for (const Vector& b : basis) {
                const size_t lead = lowest_x(b.p, w());
                if (!(v.p.bits[lead / 64] >> (lead % 64) & 1)) continue;
                multiply(v.p, b.p, w());
                for (size_t k : b.sum) used[k] ^= 1;
            }
            const bool independent = !fixed(v.p);
            for (size_t k = 0; k < used.size(); k++)
                if (used[k]) independent ? v.sum.push_back(k) : flip(members[k], {i});
            if (!independent) continue;
            v.sum.push_back(members.size());
            members.push_back({i});
            sketches.push_back(sketch(v.p));
            basis.push_back(std::move(v));
        }
        if (basis.empty()) return;
        for (const BitSet& m : members) s.gauge_columns_.push_back(column(m));

        // The static rule needs multipliers that are independent of each other and of these outputs.
        std::vector<uint64_t> reduced;
        const auto reduce = [&](uint64_t v) {
            for (uint64_t b : reduced) v = std::min(v, v ^ b);
            return v;
        };
        for (uint64_t v : sketches)
            if ((v = reduce(v))) reduced.push_back(v);
        for (Qubit& q : qubits)
            for (Site& site : q.sites)
                for (uint64_t& v : site.sketch) v = reduce(v);

        // The noiseless shot in which every random result is 0, before the inversion by '!'.
        VirtualState state;
        state.start(w(), 2 * w());
        std::vector<char> result(segments, 0);
        for (const Collapse& c : collapses) {
            const bool value = state.measure(image(c.cell, c.negative), [] { return false; });
            if (c.is_record) result[c.cell / 4] = value != c.negative;
        }
        for (Gauge& g : s.gauges_)
            for (uint32_t c : g.records) g.reference ^= result[c / 4] != 0;
    }

    // ---- the tables of the sampler

    void finish() {
        for (const Qubit& q : qubits) {
            const uint32_t start = static_cast<uint32_t>(s.sites_.size());
            s.site_start_.push_back(start);
            for (Site site : q.sites) {
                site.run += start;
                s.sites_.push_back(site);
            }
            s.sites_.push_back({kNever, Site::kReset});
        }
        s.site_start_.push_back(static_cast<uint32_t>(s.sites_.size()));
        for (Part& p : s.certain_leaks_) p.cell[0] += s.site_start_[p.qubit];
        for (Event& e : leaks) e.parts[0].cell[0] += s.site_start_[e.parts[0].qubit];
        // An ELSE_CORRELATED_ERROR may be far from its E.
        std::stable_sort(flips.begin(), flips.end(), [](const Event& a, const Event& b) { return a.time < b.time; });

        s.leaks_ = static_cast<uint32_t>(leaks.size());
        s.parts_.resize(leaks.size() + flips.size() + 1);
        for (const std::vector<Event>* list : {&leaks, &flips})
            for (const Event& e : *list) {
                size_t at = s.rate_.size();
                s.rate_.push_back(e.p);
                s.group_.push_back(e.group);
                s.origin_.push_back(e.origin);
                for (size_t k = 0; k < e.parts.size(); k++) {
                    if (k > 0) {
                        s.parts_[at].next = static_cast<uint32_t>(s.parts_.size());
                        at = s.parts_.size();
                        s.parts_.emplace_back();
                    }
                    s.parts_[at] = e.parts[k];
                }
            }
        BitSet certain;
        for (const Part& p : s.certain_flips_) flip(certain, *column_sets[p.column]);
        s.certain_column_ = column(certain);

        std::vector<std::vector<std::pair<uint32_t, uint64_t>>> masks(column_sets.size());
        Packed& packed = s.columns_;
        for (size_t c = 0; c < masks.size(); c++) {
            for (uint32_t output : *column_sets[c]) {
                const uint32_t bit = row_bit(output);
                if (masks[c].empty() || masks[c].back().first != bit / 64) masks[c].push_back({bit / 64, 0});
                masks[c].back().second |= uint64_t{1} << (bit % 64);
            }
            packed.stride = std::max(packed.stride, static_cast<uint32_t>(masks[c].size()));
        }
        packed.wd.resize(masks.size() * packed.stride, 0);
        packed.mk.resize(masks.size() * packed.stride, 0);
        for (size_t c = 0; c < masks.size(); c++)
            for (size_t j = 0; j < masks[c].size(); j++)
                std::tie(packed.wd[c * packed.stride + j], packed.mk[c * packed.stride + j]) = masks[c][j];
    }
};

LeakageSampler::LeakageSampler(std::string_view text, const std::map<std::string, Repump>& repumps, double leaked_one,
                               std::span<const double> draw_rate) {
    if (!(leaked_one >= 0 && leaked_one <= 1)) throw std::invalid_argument("leaked_one must be a probability");
    for (const auto& [name, r] : repumps)
        if (!(r.to_zero >= 0 && r.to_one >= 0 && r.to_zero + r.to_one <= 1 + 1e-9))
            throw std::invalid_argument("the transition '" + name + "' has impossible probabilities");
    odds_.push_back({leaked_one, 0, 0, 0});  // number 0 belongs to biased readouts
    Builder(*this, text, repumps, leaked_one);

    // Keep a chunk's rows within about 1 MiB, as in Sampler.
    while (chunk_ > 64 && chunk_ * layout_.words * 8 > (1 << 20)) chunk_ /= 2;
    if (draw_rate.empty()) draw_rate = rate_;
    log_ratios_ = LogRatios(rate_, draw_rate);
    total_rate_ = std::accumulate(rate_.begin(), rate_.end(), 0.0);
    total_draw_rate_ = std::accumulate(draw_rate.begin(), draw_rate.end(), 0.0);
    count_ = poisson_table(total_rate_);
    if (rate_.empty()) return;
    event_ = alias_from(rate_);
    draw_event_ = alias_from(draw_rate);
}

// ---------------------------------------------------------------------------------------------------

struct LeakageSampler::Scratch {
    struct Stretch {  // of time in which a qubit is leaked, and the next site that it comes to
        uint32_t qubit, begin, end, site;
        uint32_t run = kNever;  // of the last multiplier
    };
    struct Step {  // a site that matters in this shot, and what was chosen there
        uint32_t site, value;
    };
    std::vector<uint64_t> rows, stamp;
    uint64_t epoch = 0;
    std::vector<uint32_t> counts, events, columns, column_counts;
    std::vector<Part> leaks, flips;  // of the current shot, as the following
    std::vector<Stretch> stretches;
    std::vector<Step> steps;
    std::vector<uint64_t> basis;    // of the sketches of the multipliers
    bool dependent = false;
    VirtualState state;
    Pauli image;
    int path = 0;

    // Whether q is leaked now, as far as the leaks have been followed, or at a certain time.
    bool leaked(uint32_t q) const {
        return std::any_of(stretches.begin(), stretches.end(), [&](const Stretch& a) { return a.qubit == q && a.end == kNever; });
    }
    bool leaked(uint32_t q, uint32_t time) const {
        return std::any_of(stretches.begin(), stretches.end(),
                           [&](const Stretch& a) { return a.qubit == q && a.begin < time && time < a.end; });
    }
};

// Turns the leaks of a shot, in the order of time, into stretches and steps.
template <class Source>
void LeakageSampler::follow_leaks(Source& random, Scratch& s) const {
    s.stretches.clear();
    s.steps.clear();
    s.basis.clear();
    s.dependent = false;
    const auto add_multiplier = [&](uint64_t v) {
        for (uint64_t b : s.basis) v = std::min(v, v ^ b);
        if (v) s.basis.push_back(v);
        else s.dependent = true;
    };
    for (size_t pending = 0;;) {
        // What comes next: a leaked qubit at its next site, or another leak?
        uint32_t time = pending < s.leaks.size() ? s.leaks[pending].time : kNever;
        Scratch::Stretch* next = nullptr;
        for (Scratch::Stretch& a : s.stretches)
            if (a.end == kNever && sites_[a.site].time < time) time = sites_[a.site].time, next = &a;
        if (time == kNever) return;
        if (!next) {
            const Part& leak = s.leaks[pending++];
            if (!s.leaked(leak.qubit)) s.stretches.push_back({leak.qubit, time, kNever, leak.cell[0]});
            continue;
        }
        const uint32_t place = next->site++, q = next->qubit;
        const Site& site = sites_[place];
        const double* p = odds_[site.odds].data();
        switch (site.kind) {
            case Site::kReset: next->end = time; continue;
            case Site::kRepump: {
                const uint32_t c = random.pick(place, site.choice, 0, p, 2);
                if (c == 0) continue;  // stays leaked
                s.steps.push_back({place, c - 1});
                next->end = time;
                break;
            }
            case Site::kBiasedReadout: s.steps.push_back({place, random.pick(place, site.choice, 0, p, 1)}); break;
            case Site::kReadout:
            case Site::kHerald: s.steps.push_back({place, 0}); continue;
            case Site::kGate:
                if (s.leaked(site.other)) continue;  // nothing after this depends on either operand
                s.steps.push_back({place, 0});
                break;
            case Site::kProduct: {  // counts once, for the first operand that is leaked, unless all are
                const std::vector<uint32_t>& on = products_[site.other].qubits;
                const auto leaked = [&](uint32_t operand) { return s.leaked(operand); };
                if (*std::find_if(on.begin(), on.end(), leaked) != q || std::all_of(on.begin(), on.end(), leaked)) continue;
                s.steps.push_back({place, 0});
                break;
            }
            case Site::kPartner:
                if (s.leaked(site.other)) continue;
                if (const uint32_t c = random.pick(place, site.choice, 0, p, 3)) s.steps.push_back({place, c - 1});
                if (random.pick(place, site.choice, 1, p + 3, 1)) {
                    const auto next_site = std::upper_bound(sites_.begin() + site_start_[site.other],
                                                            sites_.begin() + site_start_[site.other + 1], time,
                                                            [](uint32_t t, const Site& after) { return t < after.time; });
                    s.stretches.push_back({site.other, time, kNever, static_cast<uint32_t>(next_site - sites_.begin())});
                }
                continue;
        }
        if (site.rule != Site::kCoins || site.run == next->run) continue;
        next->run = site.run;
        add_multiplier(site.sketch[0]);
        if (site.kind == Site::kGate && site.cell[3]) add_multiplier(site.sketch[1]);
    }
}

template <class Source>
void LeakageSampler::static_rule(Source& random, Scratch& s) const {
    for (const Part& p : s.flips) s.columns.push_back(p.column);
    for (const auto& [place, chosen] : s.steps) {
        const Site& site = sites_[place];
        const auto flip = [&](uint32_t cell) {
            s.columns.push_back(column_[cell]);
            s.flips.push_back({site.time, kNobody, kNobody, 0, 0, {cell, 0}});
        };
        // The value of a fixed multiplier, a product of one or two cells, in this shot.
        const auto value = [&](uint32_t a, uint32_t b) {
            bool v = site.value;
            for (const Part& p : s.flips)
                if (site.since <= p.time && p.time < site.time)
                    for (uint32_t c : p.cell) v ^= cells_anticommute(images_, c, a) ^ cells_anticommute(images_, c, b);
            return v;
        };
        switch (site.kind) {
            case Site::kReset: break;
            case Site::kPartner:
            case Site::kHerald: flip(site.cell[chosen]); break;
            case Site::kReadout:
                if (random.coin(place, 0)) flip(site.cell[1]);
                break;
            case Site::kRepump:
            case Site::kBiasedReadout:
                if (site.rule == Site::kCoins) {
                    if ((random.coin(site.run, 0) != site.value) != (chosen != 0)) flip(site.cell[1]);
                    if (random.coin(place, 1)) flip(site.cell[0]);
                } else if (value(site.cell[0], 0) != (chosen != 0)) {
                    flip(site.cell[1]);
                }
                break;
            case Site::kGate:
                if (site.rule == Site::kCoins) {
                    if (random.coin(site.run, 0) != site.value) flip(site.cell[2]);
                    if (site.cell[3] && random.coin(place, 1)) flip(site.cell[3]);
                } else if (site.rule == Site::kFixed && value(site.cell[0], site.cell[1])) {
                    flip(site.cell[2]);
                }
                break;
            case Site::kProduct:
                if (site.rule == Site::kCoins && random.coin(place, 0)) {
                    const Product& gate = products_[site.other];
                    for (size_t i = 0; i < gate.qubits.size(); i++)
                        if (!s.leaked(gate.qubits[i], site.time)) flip(gate.cells[i]);
                }
                break;
        }
    }
    add_gauge_coins(random, s);
}

template <class Source>
void LeakageSampler::add_gauge_coins(Source& random, Scratch& s) const {
    const uint32_t place = static_cast<uint32_t>(sites_.size());
    for (uint32_t i = 0; i < gauge_columns_.size(); i++)
        if (random.coin(place + i / 64, i % 64)) s.columns.push_back(gauge_columns_[i]);
}

template <class Source>
void LeakageSampler::general_rule(Source& random, Scratch& s, uint64_t* row) const {
    const size_t w = images_.words, size = 2 * w + layout_.words;
    // The image of a product of cells, with the outputs that it flips. It is valid until the next call.
    const auto image = [&](std::span<const uint32_t> cells, bool negative) -> const Pauli& {
        s.image.bits.assign(size, 0);
        s.image.phase = negative ? 2 : 0;
        for (uint32_t cell : cells) {
            multiply(s.image, images_, cell);
            const size_t c = size_t{column_[cell]} * columns_.stride;
            for (size_t j = 0; j < columns_.stride; j++) s.image.bits[2 * w + columns_.wd[c + j]] ^= columns_.mk[c + j];
        }
        return s.image;
    };
    const auto one = [&](uint32_t cell, bool negative = false) -> const Pauli& { return image({&cell, 1}, negative); };
    VirtualState& state = s.state;
    state.start(w, size);

    std::stable_sort(s.flips.begin(), s.flips.end(), [](const Part& a, const Part& b) { return a.time < b.time; });
    size_t done = 0;
    const auto errors_before = [&](uint32_t time) {  // a wrong result has the time of its measurement, and comes after it
        for (; done < s.flips.size() && s.flips[done].time < time; done++) state.flip(image(s.flips[done].cell, false));
    };
    for (const auto& [place, chosen] : s.steps) {
        const Site& site = sites_[place];
        const auto coin = [&] { return random.coin(place, 0); };
        errors_before(site.time);
        switch (site.kind) {
            case Site::kReset: break;
            case Site::kPartner:
            case Site::kHerald: state.flip(one(site.cell[chosen])); break;
            case Site::kReadout:
                if (coin()) state.flip(one(site.cell[1]));
                break;
            case Site::kRepump:
            case Site::kBiasedReadout:
                if (state.measure(one(site.cell[0], site.negative), coin) != (chosen != 0)) state.flip(one(site.cell[1]));
                break;
            case Site::kGate: {
                const GateRules& rules = gate_rules(site.gate);
                const auto pair = [&](int code) -> const Pauli& {
                    const std::array<uint32_t, 2> cells{(site.cell[0] & ~3u) + (code & 3), (site.cell[1] & ~3u) + (code >> 2)};
                    return image(cells, false);
                };
                if (site.cell[3]) {  // two multipliers: undo the gate
                    for (int code : rules.rotations) state.rotate(pair(code));
                    state.flip(pair(rules.pauli));
                    break;
                }
                const Pauli& mu = image({site.cell.data(), 2}, site.negative);
                if (!site.alone) state.rotate(mu);  // exp(pi/4 (i mu))
                else if (state.measure(mu, coin)) state.flip(one(site.cell[2]));
                break;
            }
            case Site::kProduct: {
                const Product& gate = products_[site.other];
                state.rotate(image(gate.cells, gate.negative));
                break;
            }
        }
    }
    errors_before(kNever);

    // Read the outputs: first those that are random without noise, one by one, then all others together.
    uint32_t place = static_cast<uint32_t>(sites_.size());
    std::vector<uint64_t> mask(layout_.words, 0);
    for (const Gauge& g : gauges_) {
        const uint64_t bit = uint64_t{1} << (g.bit % 64);
        mask[g.bit / 64] |= bit;
        if (state.measure(image(g.records, g.reference), [&] { return random.coin(place, 0); })) row[g.bit / 64] ^= bit;
        place++;
    }
    const auto add = [&](const Pauli& p) {
        for (uint32_t i = 0; i < layout_.words; i++) row[i] ^= p.bits[2 * w + i] & ~mask[i];
    };
    add(state.frame());
    for (const Pauli& p : state.extra())
        if (random.coin(place++, 0)) add(p);
}

// Adds a shot to s.columns or, by the general algorithm, to `row`.
template <class Source>
void LeakageSampler::shot(const uint32_t* events, uint32_t count, bool general, Source& random, Scratch& s, uint64_t* row) const {
    s.leaks.assign(certain_leaks_.begin(), certain_leaks_.end());
    for (uint32_t i = 0; i < count; i++)
        if (events[i] < leaks_) s.leaks.push_back(parts_[events[i]]);
    const auto each_error = [&](const auto& visit) {
        for (uint32_t i = 0; i < count; i++) {
            uint32_t k = events[i];
            if (k < leaks_) continue;
            do visit(parts_[k]);
            while ((k = parts_[k].next));
        }
    };
    if (s.leaks.empty() && !general) {
        s.path = 0;
        each_error([&](const Part& p) { s.columns.push_back(p.column); });
        if (certain_column_) s.columns.push_back(certain_column_);
        return add_gauge_coins(random, s);
    }
    std::sort(s.leaks.begin(), s.leaks.end(), [](const Part& a, const Part& b) { return a.time < b.time; });
    follow_leaks(random, s);

    s.flips.clear();
    const auto add = [&](const Part& p) {
        if (!s.leaked(p.qubit, p.time) && !s.leaked(p.other, p.time)) s.flips.push_back(p);
    };
    for (const Part& p : certain_flips_) add(p);
    each_error(add);

    s.path = s.dependent || general ? 2 : 1;
    if (s.path == 2) general_rule(random, s, row);
    else static_rule(random, s);
}

// ---------------------------------------------------------------------------------------------------

// Renders the shots whose events are in s.events. source(i) is the source of the other random choices of shot i.
template <class MakeSource>
void LeakageSampler::render_chunk(const uint32_t* counts, uint64_t shots, bool general, const MakeSource& source, Scratch& s,
                                  uint64_t* rows) const {
    const uint64_t words = layout_.words;
    std::memset(rows, 0, shots * words * sizeof(uint64_t));
    if (groups_) {
        s.stamp.resize(groups_ + size_t{1}, 0);
        scaler_dedupe(counts, group_.data(), s.stamp.data(), s.events.data(), shots, s.epoch, rate_.size());
        s.epoch += shots;
    }
    s.columns.clear();
    s.column_counts.resize(shots);
    const uint32_t* events = s.events.data();
    for (uint64_t i = 0; i < shots; events += counts[i], i++) {
        const size_t before = s.columns.size();
        auto&& random = source(i);
        shot(events, counts[i], general, random, s, rows + i * words);
        s.column_counts[i] = static_cast<uint32_t>(s.columns.size() - before);
    }
    scaler_apply(s.column_counts.data(), s.columns.data(), columns_.wd.data(), columns_.mk.data(), rows, shots, words,
                 columns_.stride);
}

void LeakageSampler::bytes(uint64_t seed, uint64_t first, uint64_t shots, uint8_t* det, uint8_t* obs, unsigned threads) const {
    if (first % chunk_) throw std::invalid_argument("the first shot must be a multiple of chunk_shots");
    const uint64_t row_bytes = uint64_t{layout_.words} * 8, d = layout_.det_bytes, o = layout_.obs_bytes;
    const ShotSeeds seeds(seed, Stream::kLeakage);
    const auto work = [&](Scratch& s, uint64_t i) {
        const uint64_t begin = i * chunk_, n = std::min(chunk_, shots - begin);
        uint64_t st[4], total = 0;
        seed_state(seed, Stream::kLeakage, first / chunk_ + i, st);
        s.counts.resize(chunk_);
        scaler_draw(st, count_.slots.data(), s.counts.data(), count_.shift, count_.lo, chunk_);
        scaler_sum(s.counts.data(), &total, n);
        s.events.resize(total);
        if (total) scaler_draw(st, event_.slots.data(), s.events.data(), event_.shift, 0, total);
        s.rows.resize(chunk_ * layout_.words);
        render_chunk(s.counts.data(), n, false, [&](uint64_t k) { return Random{seeds[first + begin + k]}; }, s, s.rows.data());
        const uint8_t* row = reinterpret_cast<const uint8_t*>(s.rows.data());
        uint8_t *to_det = det + begin * d, *to_obs = obs + begin * o;
        for (uint64_t k = 0; k < n; k++, row += row_bytes, to_det += d, to_obs += o) {
            std::copy_n(row, d, to_det);  // not memcpy: d or o can be 0, and the array null
            std::copy_n(row + d, o, to_obs);
        }
    };
    parallel_for((shots + chunk_ - 1) / chunk_, threads, [] { return Scratch{}; }, work);
}

namespace {

// The first event of each chunk of shots, and the number of all events.
std::vector<uint64_t> chunk_starts(std::span<const uint32_t> counts) {
    std::vector<uint64_t> begin((counts.size() + kMaxChunk - 1) / kMaxChunk + 1, 0);
    for (size_t i = 0; i < counts.size(); i++) begin[i / kMaxChunk + 1] += counts[i];
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    return begin;
}

}  // namespace

std::vector<uint64_t> LeakageSampler::shot_seeds(uint64_t seed, uint64_t shots) {
    const ShotSeeds all(seed, Stream::kLeakageEvents);
    std::vector<uint64_t> seeds(shots);
    for (uint64_t i = 0; i < shots; i++) seeds[i] = all[i];
    return seeds;
}

void LeakageSampler::sample_events(uint64_t seed, std::span<const uint32_t> counts, uint32_t* events, double* log_ratio,
                                   uint64_t* rows, unsigned threads) const {
    const std::vector<uint64_t> begin = chunk_starts(counts);
    if (begin.back() > 0 && rate_.empty()) throw std::invalid_argument("the circuit has no events to draw from");
    const ShotSeeds seeds(seed, Stream::kLeakageEvents);
    const auto work = [&](Scratch& s, uint64_t i) {
        const uint64_t from = i * kMaxChunk, n = std::min(kMaxChunk, counts.size() - from), total = begin[i + 1] - begin[i];
        const uint32_t* count = counts.data() + from;
        uint64_t st[4];
        seed_state(seed, Stream::kLeakageEvents, i, st);
        s.events.resize(total);
        if (total) scaler_draw(st, draw_event_.slots.data(), s.events.data(), draw_event_.shift, 0, total);
        std::copy_n(s.events.begin(), total, events + begin[i]);
        log_ratios_.sum({count, n}, s.events.data(), log_ratio + from);
        render_chunk(count, n, false, [&](uint64_t k) { return Random{seeds[from + k]}; }, s, rows + from * layout_.words);
    };
    parallel_for(begin.size() - 1, threads, [] { return Scratch{}; }, work);
}

void LeakageSampler::render(std::span<const uint32_t> counts, std::span<const uint32_t> events, std::span<const uint64_t> seeds,
                            uint64_t* rows, unsigned threads) const {
    const std::vector<uint64_t> begin = chunk_starts(counts);
    if (begin.back() != events.size()) throw std::invalid_argument("the counts do not add up to the number of events");
    if (seeds.size() != counts.size()) throw std::invalid_argument("one seed per shot is needed");
    check_events(events);
    const auto work = [&](Scratch& s, uint64_t i) {
        const uint64_t from = i * kMaxChunk, n = std::min(kMaxChunk, counts.size() - from);
        s.events.assign(events.begin() + begin[i], events.begin() + begin[i + 1]);
        render_chunk(counts.data() + from, n, false, [&](uint64_t k) { return Random{seeds[from + k]}; }, s, rows + from * layout_.words);
    };
    parallel_for(begin.size() - 1, threads, [] { return Scratch{}; }, work);
}

void LeakageSampler::check_events(std::span<const uint32_t> events) const {
    for (uint32_t e : events)
        if (e >= rate_.size()) throw std::invalid_argument("event out of range");
}

LeakageSampler::Law LeakageSampler::law(std::span<const uint32_t> events, std::span<const uint8_t> choices, bool general) const {
    check_events(events);
    const uint32_t count = static_cast<uint32_t>(events.size()), words = layout_.words;
    Law law;
    Scratch s;
    // The row is an affine function of the coins, so it is enough to toss them one at a time.
    for (size_t i = 0, coins = 0; i <= coins; i++) {  // in shot 0 all coins are 0
        Script script{choices, i - 1};
        std::vector<uint64_t> row(words);
        s.events.assign(events.begin(), events.end());
        render_chunk(&count, 1, general, [&](uint64_t) -> Script& { return script; }, s, row.data());
        for (uint32_t k = 0; k < words && i > 0; k++) row[k] ^= law.rows[k];
        law.rows.insert(law.rows.end(), row.begin(), row.end());
        coins = script.coins.size();
    }
    law.path = s.path;
    return law;
}

}  // namespace scaler
