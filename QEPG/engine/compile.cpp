#include "compile.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>

#if defined(_M_X64)
#include <immintrin.h>
#endif

#include "scaler_gates.h"

namespace scaler {
namespace {

// Tell the processor that this memory will be needed soon.
void prefetch([[maybe_unused]] const void* p) {
#if defined(_M_X64)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__GNUC__)
    __builtin_prefetch(p);
#endif
}

[[noreturn]] void fail(const Instruction& in, const std::string& what) {
    throw std::invalid_argument("line " + std::to_string(in.line) + ": " + what);
}

bool contains(const BitSet& set, uint32_t bit) { return std::binary_search(set.begin(), set.end(), bit); }

void toggle(BitSet& set, uint32_t bit) {
    const auto it = std::lower_bound(set.begin(), set.end(), bit);
    if (it != set.end() && *it == bit) set.erase(it);
    else set.insert(it, bit);
}

// out = a ^ b, without unpredictable branches: the sets are short and there are many of them.
void combine(const BitSet& a, const BitSet& b, BitSet& out) {
    out.resize(a.size() + b.size());
    const uint32_t *p = a.data(), *const p_end = p + a.size(), *q = b.data(), *const q_end = q + b.size();
    uint32_t* o = out.data();
    while (p != p_end && q != q_end) {
        const uint32_t x = *p, y = *q;
        *o = x < y ? x : y;
        o += x != y;
        p += x <= y;
        q += y <= x;
    }
    o = std::copy(p, p_end, o);
    o = std::copy(q, q_end, o);
    out.resize(o - out.data());
}

}  // namespace

void flip(BitSet& set, const BitSet& other) {
    if (other.empty()) return;
    thread_local BitSet sum;  // its memory is reused, so that small sets cost no allocation
    combine(set, other, sum);
    set.swap(sum);
}

// ---------------------------------------------------------------------------------------------------

BackwardPass::BackwardPass(const std::vector<Instruction>& circuit) {
    const CircuitCounts n = count(circuit);
    records_ = n.measurements;
    detectors_ = n.detectors;
    first_observable_ = static_cast<uint32_t>(n.detectors);
    state.x.resize(n.qubits);
    state.z.resize(n.qubits);
    state.rec.resize(n.measurements);
}

bool BackwardPass::whole_instruction(Op op) {
    return op == Op::kDetector || op == Op::kObservableInclude || op == Op::kAnnotation || op == Op::kCorrelatedError ||
           op == Op::kElseCorrelatedError;
}

// The atom that ends before targets[end] begins at the returned index.
size_t BackwardPass::atom_begin(const Instruction& in, size_t end) {
    if (whole_instruction(in.op)) return 0;
    switch (in.op) {
        case Op::kUnitary: return end - scaler_gates[in.gate].qubits;
        case Op::kMeasurePair:
        case Op::kDepolarize2:
        case Op::kPauliChannel2:
        case Op::kRotationPair:
        case Op::kControlledH:
        case Op::kLeakageInteraction: return end - 2;
        case Op::kIgnoredNoise: return end - (in.name == "II_ERROR" ? 2 : 1);
        case Op::kToffoli: return end - 3;
        case Op::kMeasureProduct:
        case Op::kPauliProductS:
        case Op::kRotationProduct:
            do end--;
            while (end > 0 && in.targets[end - 1].joined);
            return end;
        default: return end - 1;
    }
}

uint64_t BackwardPass::records_per_atom(Op op) {
    switch (op) {
        case Op::kMeasure:
        case Op::kMeasureReset:
        case Op::kMeasurePair:
        case Op::kMeasureProduct:
        case Op::kMeasurePad:
        case Op::kHeraldedErase:
        case Op::kHeraldedPauliChannel1:
        case Op::kHeraldLeakage: return 1;
        default: return 0;
    }
}

// Every single-qubit error on q that anticommutes with `pauli` now flips `set` as well.
void BackwardPass::flip_anticommuting(char pauli, uint32_t q, const BitSet& set) {
    if (pauli != 'X') flip(state.x[q], set);
    if (pauli != 'Z') flip(state.z[q], set);
}

BitSet& BackwardPass::record(const Instruction& in, const Target& t) {
    if (t.value > records_)
        fail(in, "rec[-" + std::to_string(t.value) + "] refers to a measurement before the start of the circuit");
    return state.rec[records_ - t.value];
}

void BackwardPass::undo_gate(const Instruction& in, const Target* t) {
    const scaler_gate& g = scaler_gates[in.gate];
    if (g.qubits == 2 && (t[0].kind != Target::kQubit || t[1].kind != Target::kQubit)) {
        // A Pauli on one qubit, applied if a measurement result is 1. Sweep bits are 0.
        const bool first = t[0].kind == Target::kQubit;
        const Target &bit = t[first ? 1 : 0], &q = t[first ? 0 : 1];
        if (bit.kind != Target::kRecord || q.kind != Target::kQubit) return;
        const char pauli = in.name == "CX" || in.name == "XCZ" ? 'X' : in.name == "CZ" ? 'Z' : 'Y';
        return state.add(record(in, bit), pauli, q.value);
    }
    // The error P before the gate U is the error U P U^-1 after it.
    std::array<BitSet*, 4> s{&state.x[t[0].value], &state.z[t[0].value]};
    if (g.qubits == 2) s[2] = &state.x[t[1].value], s[3] = &state.z[t[1].value];
    const int n = 2 * g.qubits;
    for (int i = 0; i < n; i++) {
        if (g.image[i] == 1 << i) continue;
        scratch_[i].clear();
        for (int j = 0; j < n; j++)
            if (g.image[i] >> j & 1) flip(scratch_[i], *s[j]);
    }
    for (int i = 0; i < n; i++)
        if (g.image[i] != 1 << i) s[i]->swap(scratch_[i]);
}

// Move the state from just after an atom to just before it.
void BackwardPass::undo(const Instruction& in, size_t first, size_t n) {
    const Target* t = in.targets.data() + first;
    switch (in.op) {
        case Op::kUnitary: return undo_gate(in, t);
        case Op::kPauliProductS: {
            // An error P that anticommutes with the product Q becomes PQ, up to its phase.
            BitSet q;
            for (size_t i = 0; i < n; i++) state.add(q, t[i].pauli, t[i].value);
            for (size_t i = 0; i < n; i++) flip_anticommuting(t[i].pauli, t[i].value, q);
            return;
        }
        case Op::kMeasure:
        case Op::kMeasurePair:
            for (size_t i = 0; i < n; i++) flip_anticommuting(in.basis, t[i].value, state.rec[records_]);
            return;
        case Op::kMeasureProduct:
            for (size_t i = 0; i < n; i++) flip_anticommuting(t[i].pauli, t[i].value, state.rec[records_]);
            return;
        case Op::kReset:
        case Op::kMeasureReset:
            state.x[t->value].clear();
            state.z[t->value].clear();
            if (in.op == Op::kMeasureReset) flip_anticommuting(in.basis, t->value, state.rec[records_]);
            return;
        case Op::kDetector:
            detectors_--;
            for (size_t i = 0; i < n; i++) toggle(record(in, t[i]), static_cast<uint32_t>(detectors_));
            return;
        case Op::kObservableInclude: {
            const uint32_t bit = first_observable_ + static_cast<uint32_t>(in.args[0]);
            for (size_t i = 0; i < n; i++)
                if (t[i].kind == Target::kRecord) toggle(record(in, t[i]), bit);
                else flip_anticommuting(t[i].pauli, t[i].value, {bit});
            return;
        }
        case Op::kRotation:
        case Op::kRotationPair:
        case Op::kRotationProduct:
        case Op::kControlledH:
        case Op::kToffoli: fail(in, in.name + " is not a Clifford operation; use NearCliffordSampler");
        default: return;  // noise, leakage and annotations
    }
}

BitSet gauge(const Instruction& in, size_t first, size_t n, const Sensitivities& after) {
    BitSet flips;
    const bool product = in.op == Op::kMeasureProduct;
    if (product || in.op == Op::kMeasure || in.op == Op::kReset || in.op == Op::kMeasureReset || in.op == Op::kMeasurePair)
        for (size_t i = first; i < first + n; i++)
            after.add(flips, product ? in.targets[i].pauli : in.basis, in.targets[i].value);
    return flips;
}

// ---------------------------------------------------------------------------------------------------

bool product_rates(std::span<const double> p, double* rate) {
    const size_t n = p.size();
    const auto odd = [](size_t x) { return std::popcount(x) % 2 == 1; };
    std::fill_n(rate, n, 0.0);
    if (n > 1 && std::all_of(p.begin() + 1, p.end(), [&](double q) { return q == p[1]; })) {  // such as depolarizing noise
        const double all = static_cast<double>(n) * p[1];
        if (all < 1) std::fill_n(rate + 1, n - 1, -std::log1p(-all) / static_cast<double>(n));
        return all < 1;
    }
    // Independent errors happen in all combinations.
    for (size_t a = 1; a < n; a++)
        for (size_t b = 1; b < a; b++)
            if (p[a] > 0 && p[b] > 0 && p[a ^ b] == 0) return false;
    // chi(a) = 1 - 2 P(b has an odd overlap with a) = exp(-2 sum of the rates of all b that have an odd overlap with a)
    std::array<double, 64> log_chi{};
    double noise = 0;
    for (size_t a = 1; a < n; a++) {
        double sum = 0;
        for (size_t b = 1; b < n; b++)
            if (odd(a & b)) sum += p[b];
        if (!(sum < 0.5)) return false;
        log_chi[a] = std::log1p(-2 * sum);
        noise = std::max(noise, sum / (0.5 - sum));
    }
    noise *= 0x1p-52 * static_cast<double>(n);  // a bound on the rounding error of every rate
    for (size_t b = 1; b < n; b++) {
        if (p[b] == 0) continue;  // the possible outcomes are a space, and b is not in it: its rate is 0
        double sum = 0;
        for (size_t a = 1; a < n; a++) sum += odd(a & b) ? -log_chi[a] : log_chi[a];
        sum /= static_cast<double>(n);
        if (sum < -noise || noise > 1e-6 * p[b]) return false;
        if (sum > noise) rate[b] = sum;
    }
    return true;
}

namespace {

// The law of a noise instruction at one place: which combination b of up to four errors happens.
struct Channel {
    std::vector<double> args;            // of the instruction
    size_t size = 0;                     // 2^(number of errors)
    std::array<double, 16> p{};          // of each combination
    std::array<uint32_t, 16> outcome{};  // its name in Sites
    std::array<double, 16> rate{};
    bool product = false;  // whether independent columns with these rates have the same law

    Channel() = default;
    explicit Channel(const Instruction& in) : args(in.args) {
        constexpr std::array<size_t, 4> kXZ{0, 1, 3, 2};  // I, X, Y, Z as combinations of X (bit 0) and Z (bit 1)
        const auto set = [&](size_t b, uint32_t code, double x) { p[b] = x, outcome[b] = code; };
        const double x = in.arg();
        switch (in.op) {
            case Op::kDepolarize1:
            case Op::kPauliChannel1:
                size = 4;
                for (uint32_t e = 1; e < 4; e++) set(kXZ[e], e, in.op == Op::kDepolarize1 ? x / 3 : args[e - 1]);
                break;
            case Op::kDepolarize2:
            case Op::kPauliChannel2:
                size = 16;
                for (uint32_t e = 1; e < 16; e++)
                    set(kXZ[e / 4] | kXZ[e % 4] << 2, e, in.op == Op::kDepolarize2 ? x / 15 : args[e - 1]);
                break;
            case Op::kHeraldedErase:
            case Op::kHeraldedPauliChannel1:
                size = 8;  // X, Z and the herald
                for (uint32_t e = 0; e < 4; e++) set(4 | kXZ[e], 4 + e, in.op == Op::kHeraldedErase ? x / 4 : args[e]);
                break;
            default: size = 2, set(1, 1, x);
        }
        const double some = std::accumulate(p.begin(), p.end(), 0.0);
        if (some > 1)  // Stim allows 1.0000001
            for (double& q : p) q /= some;
        p[0] = std::max(0.0, 1 - some);
        product = product_rates({p.data(), size}, rate.data());
    }
};

// Turns the noise of a circuit into the columns of its fault table, from the last atom to the first.
class Compiler {
  public:
    Compiler(const CircuitCounts& n, Columns columns)
        : merge_(columns == Columns::kMerged), shares_(columns == Columns::kShares), slots_(1 << 10) {
        table_.detectors = static_cast<uint32_t>(n.detectors);
        table_.observables = static_cast<uint32_t>(n.observables);
    }

    // Called by walk_backwards.
    void operator()(const Instruction& in, size_t first, size_t n, uint64_t record, const Sensitivities& state) {
        if (BitSet g = gauge(in, first, n, state); !g.empty()) coins_.insert(std::move(g));
        const Target* t = in.targets.data() + first;
        const auto x = [&](size_t i) { return &state.x[t[i].value]; };
        const auto z = [&](size_t i) { return &state.z[t[i].value]; };
        Origin origin{&in, first, n, visits_++, -1, -1, 1};
        std::array<const BitSet*, 4> errors{};
        switch (in.op) {
            case Op::kXError: errors = {x(0)}; break;
            case Op::kZError: errors = {z(0)}; break;
            case Op::kYError:
                combine(*x(0), *z(0), y_);
                errors = {&y_};
                break;
            case Op::kDepolarize1:
            case Op::kPauliChannel1: errors = {x(0), z(0)}; break;
            case Op::kDepolarize2:
            case Op::kPauliChannel2: errors = {x(0), z(0), x(1), z(1)}; break;
            case Op::kHeraldedErase:
            case Op::kHeraldedPauliChannel1:
                errors = {x(0), z(0), &state.rec[record]};
                origin.record = static_cast<int64_t>(record);
                break;
            case Op::kMeasure:
            case Op::kMeasureReset:
            case Op::kMeasurePair:
            case Op::kMeasureProduct:
            case Op::kMeasurePad:
                if (in.arg() == 0) return;
                origin.record = static_cast<int64_t>(record);
                return add_channel(channel(in), {&state.rec[record]}, origin);
            case Op::kCorrelatedError:
            case Op::kElseCorrelatedError: {
                origin.atom = atoms_++;
                BitSet flips;
                for (size_t i = 0; i < n; i++) state.add(flips, t[i].pauli, t[i].value);
                chain_.push_back({std::move(flips), in.args[0], origin});
                if (in.op == Op::kCorrelatedError) end_chain();
                return;
            }
            default: return;
        }
        origin.atom = atoms_++;
        add_channel(channel(in), errors, origin);
    }

    FaultTable finish(const Sensitivities& start, Sites* sites) {
        end_chain();  // in case the first one is an ELSE_CORRELATED_ERROR: nothing has happened before it
        for (const BitSet& g : start.z)
            if (!g.empty()) coins_.insert(g);
        for (const BitSet& g : coins_) append(table_.coins, g);
        if (!merge_) restore_order(sites);
        return std::move(table_);
    }

  private:
    // Where a column comes from. Atoms are counted from the end of the circuit.
    struct Origin {
        const Instruction* in;
        size_t first, n;  // the targets of the atom
        uint32_t visit;
        int64_t atom, record;
        uint32_t outcome;
    };
    using Parts = std::vector<std::pair<Origin, double>>;
    // One of the exclusive outcomes of a channel, other than "nothing".
    struct Fault {
        BitSet flips;
        double p;
        Origin origin;
        Parts parts{};  // the outcomes that it stands for, with their p; only for kShares
    };
    struct Slot {
        uint64_t hash = 0;
        uint32_t column = 0;  // its number + 1, or 0 if the slot is empty
    };

    static void append(BitSets& sets, std::span<const uint32_t> set) {
        sets.bits.insert(sets.bits.end(), set.begin(), set.end());
        sets.start.push_back(sets.bits.size());
    }

    // The hash of a XOR of sets is the XOR of their hashes.
    static uint64_t hash(const BitSet& set) {
        uint64_t h = 0;
        for (uint64_t b : set) {
            b = (b + 1) * 0x9e3779b97f4a7c15;
            b = (b ^ b >> 32) * 0xd6e8feb86659fd93;
            h ^= b ^ b >> 32;
        }
        return h;
    }

    const Channel& channel(const Instruction& in) {
        Channel& c = channels_[in.op];
        if (c.size == 0 || c.args != in.args) c = Channel(in);
        return c;
    }

    bool holds(uint32_t column, const BitSet& flips) const {
        const uint64_t begin = table_.columns.start[column], end = table_.columns.start[column + 1];
        return end - begin == flips.size() && std::equal(flips.begin(), flips.end(), table_.columns.bits.begin() + begin);
    }

    void add_column(const BitSet& flips, uint64_t hash, double rate, uint32_t group, const Origin& origin) {
        if (rate == 0 || flips.empty()) return;
        if (table_.rate.size() == kMaxColumns)
            fail(*origin.in, "the circuit has too many different faults (more than 2^26, counted from its end)");
        if (merge_ && group == 0) {
            const size_t mask = slots_.size() - 1;
            size_t i = hash & mask;
            for (; slots_[i].column; i = (i + 1) & mask)
                if (slots_[i].hash == hash && holds(slots_[i].column - 1, flips)) {
                    table_.rate[slots_[i].column - 1] += rate;
                    return;
                }
            slots_[i] = {hash, static_cast<uint32_t>(table_.rate.size()) + 1};
            if (2 * ++used_ > slots_.size()) grow();
        }
        append(table_.columns, flips);
        table_.rate.push_back(rate);
        table_.group.push_back(group);
        if (!merge_) origin_.push_back(origin);
    }

    void grow() {
        std::vector<Slot> old(2 * slots_.size());
        old.swap(slots_);
        for (const Slot& s : old)
            if (s.column) {
                size_t i = s.hash & (slots_.size() - 1);
                while (slots_[i].column) i = (i + 1) & (slots_.size() - 1);
                slots_[i] = s;
            }
    }

    // A channel whose basis errors flip the given sets.
    void add_channel(const Channel& c, const std::array<const BitSet*, 4>& errors, Origin origin) {
        std::array<const BitSet*, 16> flips;  // of each combination of errors
        std::array<uint64_t, 16> h;
        for (size_t b = 1; b < c.size; b++) {
            const size_t rest = b & (b - 1), one = b ^ rest;
            if (rest) {
                combine(*flips[rest], *flips[one], sum_[b]);
                flips[b] = &sum_[b];
                h[b] = h[rest] ^ h[one];
            } else {
                flips[b] = errors[std::countr_zero(b)];
                h[b] = hash(*flips[b]);
            }
            prefetch(&slots_[h[b] & (slots_.size() - 1)]);  // waiting for all of them at once is 20 % faster
        }
        std::vector<Fault> faults;
        for (size_t b = 1; b < c.size; b++) {
            origin.outcome = c.outcome[b];
            if (c.product) add_column(*flips[b], h[b], c.rate[b], 0, origin);
            else faults.push_back({*flips[b], c.p[b], origin});
        }
        if (!c.product) add_exclusive(faults, c.p[0]);
    }

    void end_chain() {
        double nothing = 1;  // no error so far
        for (size_t i = chain_.size(); i-- > 0;) {
            const double p = chain_[i].p;
            chain_[i].p = nothing * p;
            nothing *= 1 - p;
        }
        add_exclusive(chain_, nothing);
        chain_.clear();
    }

    // At most one of the faults happens. With probability `nothing` none does.
    void add_exclusive(std::vector<Fault>& faults, double nothing) {
        if (shares_)
            for (Fault& f : faults) f.parts = {{f.origin, f.p}};
        if (merge_ || shares_) {  // faults that flip the same bits are one fault
            std::sort(faults.begin(), faults.end(), [](const Fault& a, const Fault& b) { return a.flips < b.flips; });
            for (size_t i = faults.size(); i-- > 1;)
                if (faults[i].flips == faults[i - 1].flips) {
                    faults[i - 1].p += std::exchange(faults[i].p, 0);
                    join(faults[i - 1].parts, faults[i].parts);
                }
        }
        const auto drop_invisible = [&] {
            for (Fault& f : faults)
                if (f.flips.empty()) nothing += std::exchange(f.p, 0);
            std::erase_if(faults, [](const Fault& f) { return f.p == 0; });
        };
        drop_invisible();
        if (faults.empty()) return;
        const auto top = std::max_element(faults.begin(), faults.end(), [](const Fault& a, const Fault& b) { return a.p < b.p; });
        if (top->p > nothing * (1 + kSame)) {
            // Let the likeliest fault always happen and count from there: then "nothing" never has a small probability.
            const BitSet always = top->flips;
            flip(table_.constant, always);
            for (Fault& f : faults) flip(f.flips, always);
            top->flips = always;
            std::swap(top->p, nothing);
            top->origin.outcome = 0;
            if (shares_) top->parts = {{top->origin, top->p}};
            drop_invisible();
        }
        if (faults.empty() || ((merge_ || shares_) && add_product(faults, nothing))) return;
        double some = 0;
        for (const Fault& f : faults) some += f.p;
        if (faults.size() == 1 && 2 * some < 1)  // not "some < nothing": rounding can make that true for some = 1/2
            return add_fault(faults[0], -std::log1p(-2 * some) / 2, 0);
        table_.groups++;
        for (const Fault& f : faults) add_fault(f, -std::log1p(-some) / some * f.p, table_.groups);
    }

    static void join(Parts& parts, const Parts& more) { parts.insert(parts.end(), more.begin(), more.end()); }

    // The column of a fault, or one for each of its parts.
    void add_fault(const Fault& f, double rate, uint32_t group) {
        if (!shares_) return add_column(f.flips, group ? 0 : hash(f.flips), rate, group, f.origin);
        double all = 0;
        for (const auto& [origin, p] : f.parts) all += p;
        for (const auto& [origin, p] : f.parts) add_column(f.flips, 0, rate * (p / all), group, origin);
    }

    // If the outcomes, with "nothing", are a whole space over GF(2), the channel may be a sum of independent flips: coins, for
    // elements that can be added without changing the law, and Poisson columns. Returns false if it is not; then the
    // coins that exist are taken out of `faults`.
    bool add_product(std::vector<Fault>& faults, double& nothing) {
        const size_t size = faults.size() + 1;
        if (size > 64 || !std::has_single_bit(size)) return false;
        const Origin origin = faults[0].origin;  // there is at least one fault
        std::vector<BitSet> basis;
        std::vector<double> p(size);  // p[b] belongs to the sum of the basis elements in b
        std::vector<Parts> parts(size);
        p[0] = nothing;
        for (const Fault& f : faults) {
            BitSet rest = f.flips;
            size_t b = 0;
            for (size_t i = 0; i < basis.size(); i++)
                if (contains(rest, basis[i][0])) flip(rest, basis[i]), b |= size_t{1} << i;
            if (!rest.empty()) b |= size_t{1} << basis.size(), basis.push_back(std::move(rest));
            if (b >= size) return false;
            p[b] = f.p;
            parts[b] = f.parts;
        }
        const auto combination = [&](size_t b) {
            BitSet sum;
            for (size_t i = 0; i < basis.size(); i++)
                if (b >> i & 1) flip(sum, basis[i]);
            return sum;
        };
        for (size_t v = 1; v < p.size();) {
            bool coin = true;
            for (size_t b = 0; b < p.size(); b++) coin &= std::abs(p[b] - p[b ^ v]) <= kSame * (p[b] + p[b ^ v]);
            if (!coin) {
                v++;
                continue;
            }
            coins_.insert(combination(v));
            // Of each pair b, b ^ v keep the one without the last basis element of v.
            const size_t last = std::bit_width(v) - 1;
            std::vector<double> half;
            std::vector<Parts> rest;
            for (size_t b = 0; b < p.size(); b++) {
                if (b >> last & 1) continue;
                half.push_back(p[b] + p[b ^ v]);
                join(parts[b], parts[b ^ v]);
                rest.push_back(std::move(parts[b]));
            }
            p = half;
            parts = std::move(rest);
            basis.erase(basis.begin() + last);
            v = 1;
        }
        std::vector<double> rate(p.size());
        const bool product = product_rates(p, rate.data());
        faults.clear();
        nothing = p[0];
        for (size_t b = 1; b < p.size(); b++) {
            faults.push_back({combination(b), p[b], origin, std::move(parts[b])});
            if (product) add_fault(faults.back(), rate[b], 0);
        }
        return product;
    }

    // The pass went backwards. Put the columns in the order of the circuit.
    void restore_order(Sites* sites) {
        std::vector<uint32_t> order(origin_.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](uint32_t a, uint32_t b) { return origin_[a].visit > origin_[b].visit; });
        const FaultTable t = std::move(table_);
        table_ = {t.detectors, t.observables, {}, {}, {}, t.groups, t.coins, t.constant};
        for (const uint32_t c : order) {
            append(table_.columns, {t.columns.bits.data() + t.columns.start[c], t.columns.bits.data() + t.columns.start[c + 1]});
            table_.rate.push_back(t.rate[c]);
            table_.group.push_back(t.group[c]);
            if (!sites) continue;
            const Origin& o = origin_[c];
            sites->line.push_back(o.in->line);
            sites->atom.push_back(o.atom < 0 ? -1 : atoms_ - 1 - o.atom);
            sites->record.push_back(o.record);
            sites->outcome.push_back(o.outcome);
            for (size_t i = o.first; i < o.first + o.n; i++)
                if (o.in->targets[i].kind != Target::kPad) sites->qubits.bits.push_back(o.in->targets[i].value);
            sites->qubits.start.push_back(sites->qubits.bits.size());
        }
    }

    static constexpr size_t kMaxColumns = size_t{1} << 26;  // several GB
    static constexpr double kSame = 1e-14;  // probabilities that differ by less, relatively, are equal but for rounding

    const bool merge_, shares_;
    FaultTable table_;
    std::set<BitSet> coins_;
    std::vector<Fault> chain_;        // the current E / ELSE_CORRELATED_ERROR chain, last branch first
    std::map<Op, Channel> channels_;  // the last one of each kind
    std::vector<Slot> slots_;         // finds merged columns by the bits that they flip
    size_t used_ = 0;
    std::vector<Origin> origin_;  // of each column, if they are not merged
    uint32_t visits_ = 0;
    int64_t atoms_ = 0;
    BitSet y_;  // memory that is used again and again
    std::array<BitSet, 16> sum_;
};

}  // namespace

void refuse_leakage(const std::vector<Instruction>& circuit) {
    for (const Instruction& in : circuit) {
        if (in.op == Op::kLeakage || in.op == Op::kLeakageInteraction || in.op == Op::kLevelTransition || in.op == Op::kHeraldLeakage)
            fail(in, in.name + " is not Pauli noise; use LeakageSampler, or NearCliffordSampler");
        refuse_leakage(in.body);
    }
}

FaultTable compile(const std::vector<Instruction>& circuit, Columns columns, Sites* sites) {
    refuse_leakage(circuit);
    Compiler compiler(count(circuit), columns);
    const Sensitivities start = walk_backwards(circuit, compiler);
    return compiler.finish(start, sites);
}

}  // namespace scaler
