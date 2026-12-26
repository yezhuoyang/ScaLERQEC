#include "nearclifford.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <complex>
#include <exception>
#include <map>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

#include "alias.hpp"
#include "circuit.hpp"
#include "compile.hpp"
#include "parallel.hpp"
#include "scaler_gates.h"
#include "scaler_kernel.h"
#include "streams.hpp"

namespace scaler {
namespace {

constexpr uint32_t kNone = UINT32_MAX;
constexpr uint32_t kFew = 6;  // so many active qubits cost hardly more than fewer
constexpr uint64_t kGolden = 0x9e3779b97f4a7c15;
using Complex = std::complex<double>;

[[noreturn]] void fail(uint32_t line, const std::string& what) {
    throw std::invalid_argument("line " + std::to_string(line) + ": " + what);
}

// Whether it is one of the names of an instruction. In Clifft, a transition with the name of a gate happens after each such
// gate, also after those that CCX, CCZ and CH consist of, although the circuit does not say so.
bool is_instruction(const std::string& name) {
    for (const char* arguments : {"", "(0)"}) {
        try {
            if (!parse_circuit(name + arguments).empty()) return true;
        } catch (const std::invalid_argument&) {
        }
    }
    return false;
}

// Whether an odd number of bits is set. (std::popcount is a function call where the compiler may not assume that the
// processor has an instruction for it.)
bool odd(uint64_t x) {
    x ^= x >> 32;
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    return 0x6996 >> (x & 15) & 1;
}

// ---------------------------------------------------------------------------------------------------
// The program: the circuit with REPEAT unrolled, one step per operation on one target, pair or product.

struct Factor {
    uint32_t qubit;  // or the number of a measurement result
    char pauli;      // X, Y, Z; or R: flip a measurement result
};
using Product = std::vector<Factor>;

struct Slice {  // of Program::factors
    uint32_t first = 0, count = 0;
};

struct Step {
    enum Kind : uint8_t {
        kGate,      // of scaler_gates.h
        kFeedback,  // the Pauli product, if result `record` is 1
        kRotate,    // alpha + i beta P for the Pauli product P; or, if quarters >= 0, exp(-i pi/4 quarters P)
        kMeasure,   // the Pauli product, into result `record` if there is one; then reset the qubit if `reset`
        kConstant,  // result `record` is `invert`
        kHerald,    // result `record` is whether the qubit is leaked
        kNoise,     // what the events of this place do; `base`, if the shot has no event of `group`
        kJump,      // transitions[data], if there is an event of this place, or `always`, or if it is uneven
        kInteract,  // interactions[data], from the first to the second qubit
    };
    Kind kind;
    bool invert = false, reset = false, always = false;
    uint8_t gate = 0;
    int8_t quarters = -1;
    uint32_t line = 0;
    Slice operands{};  // for kNoise: nothing happens if one of these is leaked
    uint32_t record = kNone;
    uint32_t events = 0, events_end = 0;
    Slice base{};
    uint32_t group = 0;
    uint32_t data = 0;
    uint32_t coin = 0;  // which random bit decides a measurement whose outcomes are equally likely
    double alpha = 1, beta = 0;
};

// The levels of a qubit: 0 and 1, leaked from 0, leaked from 1, lost. A jump goes from one to another.
struct Transition {
    static constexpr int kLevels = 5;
    std::array<std::array<double, kLevels>, kLevels> to{};    // to[from][to]
    std::array<std::array<double, kLevels>, kLevels> rest{};  // sums of to[from][to], to[from][to + 1], ..
    std::array<double, kLevels> stay{};                       // 1 - rest[from][0]
    // From a superposition of 0 and 1: a jump with probability `common`, whatever the state is; if that does not
    // happen, a jump from level v with probability extra[v]. At least one of the extras is 0.
    double common = 0;
    std::array<double, 2> extra{};
    // Then the state changes even if there is no jump: the level v has become less likely. So this is no event that a shot has
    // or has not, and the noise scale leaves all of it as it is, also the common part.
    bool uneven() const { return extra[0] > 0 || extra[1] > 0; }
};

// A gate G as operations on the rows of a Frame: the images of X1, Z1, X2, Z2 under U^-1 become those under (G U)^-1.
struct RowOp {
    enum Kind : uint8_t { kPhase, kMultiply, kSwap } kind;  // kMultiply: row `to` *= row `from`; kSwap: exchange them
    uint8_t phase;                                          // then row `to` *= i^phase
    uint32_t to, from;
};

struct Program {
    uint32_t qubits = 0, detectors = 0;
    std::vector<uint32_t> name;  // of each qubit: its number in the circuit
    std::vector<Step> steps;
    std::vector<RowOp> row_ops;    // of all gates
    std::vector<uint32_t> row_op;  // those of step t are row_op[t] .. row_op[t + 1] - 1
    std::vector<uint32_t> busy;    // from step t on, the first that does something else than a gate if there is no event and no leaked qubit
    std::vector<Factor> factors;
    std::vector<NearCliffordSampler::Event> events;  // in the order of the steps
    std::vector<Slice> faults;                       // the Paulis of each event
    uint32_t groups = 0;
    std::vector<Transition> transitions;
    std::vector<std::array<double, 4>> interactions;
    uint32_t first_result = 0;                             // the row bit of result 0
    std::vector<BitSet> result_bits;                       // the row bits that each result flips: its own and parities
    std::vector<uint32_t> done;                            // per result: a step after which it does not change any more
    std::vector<std::pair<uint32_t, uint32_t>> selection;  // (step, row bit): give up if the bit is 1 after the step
    std::array<double, 3> leaked_readout{};
    bool reset_restores_lost = false;
    uint32_t max_active = 0;

    std::span<const Factor> operator[](Slice s) const { return {factors.data() + s.first, s.count}; }
    std::span<const RowOp> gates(uint32_t from, uint32_t to) const { return {row_ops.data() + row_op[from], row_ops.data() + row_op[to]}; }
};

// The row operations of all gates in scaler_gates, on rows 0 .. 3 for X1, Z1, X2, Z2.
std::vector<std::vector<RowOp>> row_operations() {
    // Hexadecimal digit r of a state is the set of the original rows whose product is now row r. For every state that can
    // be reached, the last operation on a shortest way to it, and the state before.
    constexpr uint32_t kStart = 0x8421;
    std::vector<std::pair<uint32_t, RowOp>> way(1 << 16);
    std::vector<uint32_t> found{kStart};
    for (size_t i = 0; i < found.size(); i++)
        for (uint32_t to = 0; to < 4; to++)
            for (uint32_t from = 0; from < 4; from++)
                for (auto kind : {RowOp::kMultiply, RowOp::kSwap}) {
                    if (from == to) continue;
                    const uint32_t a = found[i] >> 4 * to & 15, b = found[i] >> 4 * from & 15;
                    const uint32_t next = found[i] ^ (kind == RowOp::kSwap ? (a ^ b) << 4 * to | (a ^ b) << 4 * from : b << 4 * to);
                    if (next == kStart || way[next].first) continue;
                    way[next] = {found[i], {kind, 0, to, from}};
                    found.push_back(next);
                }

    struct Word {  // i^power times the product of the X1, Z1, X2, Z2 in `set`, in this order
        uint8_t set;
        int power;
        void operator*=(Word b) {
            power += b.power + 2 * std::popcount(static_cast<uint8_t>(set >> 1 & b.set & 5));
            set ^= b.set;
        }
    };
    std::vector<std::vector<RowOp>> out;
    for (const scaler_gate& g : scaler_gates) {
        std::array<Word, 4> rows{{{1, 0}, {2, 0}, {4, 0}, {8, 0}}}, wanted = rows;
        for (uint8_t c = 1; c < 1 << 2 * g.qubits; c++) {
            Word d{0, 0};  // = G c G^-1. Y = i X Z.
            for (int i = 0; i < 2 * g.qubits; i++)
                if (c >> i & 1)
                    d *= {g.image[i], 2 * (g.negative >> i & 1) + std::popcount(static_cast<uint8_t>(g.image[i] & g.image[i] >> 1 & 5))};
            if (std::has_single_bit(d.set)) wanted[std::countr_zero(d.set)] = {c, -d.power};  // G^-1 d G = i^-power c
        }
        std::vector<RowOp>& ops = out.emplace_back();
        for (uint32_t at = wanted[0].set | wanted[1].set << 4 | wanted[2].set << 8 | wanted[3].set << 12; at != kStart; at = way[at].first)
            ops.push_back(way[at].second);
        std::ranges::reverse(ops);
        for (const RowOp& op : ops)
            if (op.kind == RowOp::kSwap) std::swap(rows[op.to], rows[op.from]);
            else rows[op.to] *= rows[op.from];
        for (uint32_t r = 0; r < 4; r++)
            if (const uint8_t phase = (wanted[r].power - rows[r].power) & 3) ops.push_back({RowOp::kPhase, phase, r, r});
    }
    return out;
}

// Calls f(number) for all qubits in a circuit.
template <class F>
void for_qubits(std::vector<Instruction>& circuit, const F& f) {
    for (Instruction& in : circuit) {
        for (Target& t : in.targets)
            if (in.op != Op::kAnnotation && (t.kind == Target::kQubit || t.kind == Target::kPauli)) f(t.value);
        for_qubits(in.body, f);
    }
}

uint8_t find_gate(std::string_view name) {
    uint8_t g = 0;
    while (scaler_gates[g].name != name) g++;
    return g;
}

class Builder {
  public:
    Builder(std::vector<Instruction> circuit, const CircuitCounts& n, const NearCliffordSampler::Options& options,
            uint32_t first_observable, uint32_t first_result)
        : first_observable_(first_observable) {
        // Number the qubits that the circuit uses 0, 1, .. The memory for a shot grows with the square of their number.
        for_qubits(circuit, [&](uint32_t q) { p_.name.push_back(q); });
        std::ranges::sort(p_.name);
        p_.name.erase(std::unique(p_.name.begin(), p_.name.end()), p_.name.end());
        for_qubits(circuit, [&](uint32_t& q) { q = static_cast<uint32_t>(std::ranges::lower_bound(p_.name, q) - p_.name.begin()); });
        p_.qubits = static_cast<uint32_t>(p_.name.size());
        may_leak_.resize(p_.qubits);
        p_.detectors = static_cast<uint32_t>(n.detectors);
        p_.first_result = first_result;
        p_.done.resize(n.measurements);
        for (uint32_t m = 0; m < n.measurements; m++) p_.result_bits.push_back({first_result + m});
        p_.leaked_readout = options.leaked_readout;
        p_.reset_restores_lost = options.reset_restores_lost;
        p_.max_active = options.max_active;
        for (double x : options.leaked_readout)
            if (!(x >= 0 && x <= 1)) throw std::invalid_argument("leaked_readout must be three probabilities");
        if (options.max_active > 30) throw std::invalid_argument("max_active can be at most 30");
        for (const auto& [name, matrix] : options.transitions) add_transition(name, matrix);
        add(circuit);
        end_chain();
    }

    Program take() { return std::move(p_); }

  private:
    enum : uint8_t { kLeaked = 1, kLost = 2 };
    struct Branch {
        uint32_t event;
        double p;
    };

    void add_transition(const std::string& name, const std::vector<std::vector<double>>& matrix) {
        const auto refuse = [&](const char* what) { throw std::invalid_argument("transition " + name + ": " + what); };
        if (is_instruction(name))
            refuse("it has the name of an instruction, but transitions after every such gate are not supported; "
                   "write LEVEL_TRANSITION[another name] where it is to happen");
        const size_t n = matrix.size();
        Transition t;
        if (n != 4 && n != 5) refuse("expected a 4x4 or 5x5 matrix [to][from]");
        for (size_t to = 0; to < n; to++) {
            if (matrix[to].size() != n) refuse("expected a 4x4 or 5x5 matrix [to][from]");
            for (size_t from = 0; from < n; from++) {
                if (!(matrix[to][from] >= 0)) refuse("expected probabilities");
                t.to[from][to] = matrix[to][from];
            }
        }
        named_[name] = add_transition(t);
        for (const auto& rest : t.rest)
            if (rest[0] > 1 + 1e-9) refuse("the probabilities in a column add up to more than 1");
    }

    uint32_t add_transition(Transition& t) {
        constexpr double kRounding = 1e-12;  // smaller relative differences are taken for rounding errors
        for (int from = 0; from < Transition::kLevels; from++) {
            double sum = 0;
            for (int to = Transition::kLevels; to-- > 0;) t.rest[from][to] = sum += t.to[from][to];
            t.stay[from] = sum < 1 - kRounding ? 1 - sum : 0;
        }
        const std::array<double, 2> jump{t.stay[0] > 0 ? t.rest[0][0] : 1, t.stay[1] > 0 ? t.rest[1][0] : 1};
        t.common = std::min(jump[0], jump[1]);
        for (int v = 0; v < 2; v++)
            if (jump[v] - t.common > kRounding * jump[v]) t.extra[v] = (jump[v] - t.common) / (1 - t.common);
        p_.transitions.push_back(t);
        return static_cast<uint32_t>(p_.transitions.size()) - 1;
    }

    void add(const std::vector<Instruction>& block) {
        for (const Instruction& in : block) {
            line_ = in.line;
            if (in.op != Op::kRepeat) add(in);
            else
                for (uint64_t i = 0; i < in.repeat; i++) add(in.body);
        }
    }

    Step& step(Step::Kind kind, const Product& operands = {}) {
        Step s{kind};
        s.line = line_;
        s.operands = slice(operands);
        s.events = s.events_end = static_cast<uint32_t>(p_.events.size());
        p_.steps.push_back(s);
        return p_.steps.back();
    }

    Slice slice(const Product& factors) {
        const Slice s{static_cast<uint32_t>(p_.factors.size()), static_cast<uint32_t>(factors.size())};
        p_.factors.insert(p_.factors.end(), factors.begin(), factors.end());
        return s;
    }

    // A new event at the last step, still without a rate.
    uint32_t event(const Product& fault) {
        p_.events.push_back({0, 0, static_cast<uint32_t>(p_.steps.size()) - 1, line_});
        p_.faults.push_back(slice(fault));
        return p_.steps.back().events_end++;
    }

    // Calls f(product, inverted) for every Pauli product that the instruction measures, resets or rotates about.
    template <class F>
    void for_products(const Instruction& in, const F& f) {
        const bool pairs = in.op == Op::kMeasurePair || in.op == Op::kRotationPair;
        Product product;
        bool inverted = false;
        for (const Target& t : in.targets) {
            product.push_back({t.value, t.kind == Target::kPauli ? t.pauli : in.basis});
            inverted ^= t.inverted;
            if (t.joined || (pairs && product.size() == 1)) continue;
            f(product, inverted);
            product.clear();
            inverted = false;
        }
    }

    void add(const Instruction& in) {
        static const uint8_t kCX = find_gate("CX"), kH = find_gate("H");
        constexpr std::array<size_t, 4> kXZ{0, 1, 3, 2};  // I, X, Y, Z as combinations of X (bit 0) and Z (bit 1)
        const auto q = [&](size_t i) { return in.targets[i].value; };
        const auto rotate_one = [&](char pauli, uint32_t qubit, double angle) { rotate({{qubit, pauli}}, angle); };
        const auto cx = [&](uint32_t control, uint32_t target) { gate(kCX, {{control, 'Z'}, {target, 'Z'}}); };
        const size_t n = in.targets.size();
        switch (in.op) {
            case Op::kUnitary: return unitary(in);
            case Op::kPauliProductS:
            case Op::kRotation:
            case Op::kRotationPair:
            case Op::kRotationProduct: {
                const double angle = in.op != Op::kPauliProductS ? in.angle : in.name == "SPP" ? 0.5 : -0.5;
                return for_products(in, [&](const Product& product, bool inverted) { rotate(product, inverted ? -angle : angle); });
            }
            // These two are decomposed as in Clifft. It matters if a qubit is leaked: only the gates on it are skipped.
            case Op::kControlledH:
                for (size_t i = 0; i < n; i += 2) rotate_one('Y', q(i + 1), 0.25), cx(q(i), q(i + 1)), rotate_one('Y', q(i + 1), -0.25);
                return;
            case Op::kToffoli:
                for (size_t i = 0; i < n; i += 3) {
                    const uint32_t a = q(i), b = q(i + 1), c = q(i + 2);
                    if (in.name == "CCX") gate(kH, {{c, 'Z'}});
                    for (uint32_t x : {a, b, c}) rotate_one('Z', x, 0.25);
                    cx(a, b), rotate_one('Z', b, -0.25), cx(a, b);
                    cx(a, c), rotate_one('Z', c, -0.25), cx(b, c), rotate_one('Z', c, 0.25);
                    cx(a, c), rotate_one('Z', c, -0.25), cx(b, c);
                    if (in.name == "CCX") gate(kH, {{c, 'Z'}});
                }
                return;
            case Op::kMeasure:
            case Op::kReset:
            case Op::kMeasureReset:
            case Op::kMeasurePair:
            case Op::kMeasureProduct:
                return for_products(in, [&](const Product& product, bool inverted) {
                    if (in.op == Op::kMeasurePair || in.op == Op::kMeasureProduct)
                        for (const Factor& f : product) refuse_leaked(in, f.qubit);
                    Step& s = step(Step::kMeasure, product);
                    s.invert = inverted;
                    s.reset = in.op == Op::kReset || in.op == Op::kMeasureReset;
                    if (s.reset) may_leak_[product[0].qubit] &= p_.reset_restores_lost ? 0 : kLost;
                    if (in.op == Op::kReset) return;
                    s.record = results_;
                    result({0, in.arg()}, {{results_, 'R'}});
                });
            case Op::kMeasurePad:
                for (size_t i = 0; i < n; i++) {
                    Step& s = step(Step::kConstant);
                    s.invert = q(i);
                    s.record = results_;
                    result({0, in.arg()}, {{results_, 'R'}});
                }
                return;
            case Op::kHeraldLeakage:
                for (size_t i = 0; i < n; i++) {
                    step(Step::kHerald, {{q(i), 'Z'}}).record = results_;
                    result({0, 0}, {});
                }
                return;
            case Op::kXError:
            case Op::kYError:
            case Op::kZError:
                for (size_t i = 0; i < n; i++) channel({0, in.arg()}, {{q(i), in.name[0]}});
                return;
            case Op::kDepolarize1:
            case Op::kPauliChannel1: {
                std::vector<double> p(4);
                for (size_t e = 1; e < 4; e++) p[kXZ[e]] = in.op == Op::kDepolarize1 ? in.args[0] / 3 : in.args[e - 1];
                for (size_t i = 0; i < n; i++) channel(p, {{q(i), 'X'}, {q(i), 'Z'}});
                return;
            }
            case Op::kDepolarize2:
            case Op::kPauliChannel2: {
                std::vector<double> p(16);
                for (size_t e = 1; e < 16; e++)
                    p[kXZ[e / 4] | kXZ[e % 4] << 2] = in.op == Op::kDepolarize2 ? in.args[0] / 15 : in.args[e - 1];
                for (size_t i = 0; i < n; i += 2) {
                    const uint32_t a = q(i), b = q(i + 1);
                    channel(p, {{a, 'X'}, {a, 'Z'}, {b, 'X'}, {b, 'Z'}}, {{a, 'Z'}, {b, 'Z'}});
                }
                return;
            }
            case Op::kHeraldedErase:
            case Op::kHeraldedPauliChannel1: {
                std::vector<double> p(8);
                for (size_t e = 0; e < 4; e++) p[4 | kXZ[e]] = in.op == Op::kHeraldedErase ? in.args[0] / 4 : in.args[e];
                for (size_t i = 0; i < n; i++) {
                    refuse_leaked(in, q(i));
                    result(p, {{q(i), 'X'}, {q(i), 'Z'}, {results_, 'R'}});
                }
                return;
            }
            case Op::kCorrelatedError:
            case Op::kElseCorrelatedError: return correlated_error(in);
            case Op::kLeakage:
            case Op::kLevelTransition: return jump(in);
            case Op::kLeakageInteraction:
                p_.interactions.push_back({in.args[0], in.args[1], in.args[2], in.args[3]});
                for (size_t i = 0; i < n; i += 2) {
                    step(Step::kInteract, {{q(i), 'Z'}, {q(i + 1), 'Z'}}).data = static_cast<uint32_t>(p_.interactions.size()) - 1;
                    if ((may_leak_[q(i)] & kLeaked) && in.args[3] > 0) may_leak_[q(i + 1)] |= kLeaked;
                }
                return;
            case Op::kDetector:
                for (const Target& t : in.targets) flip(p_.result_bits[record(t)], {detectors_});
                detectors_++;
                return;
            case Op::kObservableInclude:
                for (const Target& t : in.targets) {
                    if (t.kind != Target::kRecord)
                        fail(line_, "a Pauli operator in OBSERVABLE_INCLUDE has no value in a single shot; measure it instead");
                    flip(p_.result_bits[record(t)], {first_observable_ + static_cast<uint32_t>(in.args[0])});
                }
                return;
            case Op::kIgnoredNoise:
            case Op::kAnnotation:
            case Op::kRepeat: return;
        }
    }

    void refuse_leaked(const Instruction& in, uint32_t qubit) const {
        if (may_leak_[qubit])
            fail(line_, in.name + " on qubit " + std::to_string(p_.name[qubit]) + ", which may be leaked at that time, is not defined");
    }

    uint32_t record(const Target& t) const {
        if (t.value > results_) fail(line_, "rec[-" + std::to_string(t.value) + "] is before the start of the circuit");
        return results_ - t.value;
    }

    // The next measurement result is complete after this noise.
    void result(const std::vector<double>& p, const Product& errors) {
        channel(p, errors);
        p_.done[results_++] = static_cast<uint32_t>(p_.steps.size()) - 1;
    }

    void gate(uint8_t g, const Product& qubits) { step(Step::kGate, qubits).gate = g; }

    void unitary(const Instruction& in) {
        if (in.name == "I" || in.name == "II") return;
        const size_t k = scaler_gates[in.gate].qubits;
        for (size_t i = 0; i < in.targets.size(); i += k) {
            const Target &a = in.targets[i], &b = in.targets[i + k - 1];
            if (k == 1) gate(static_cast<uint8_t>(in.gate), {{a.value, 'Z'}});
            else if (a.kind == Target::kQubit && b.kind == Target::kQubit)
                gate(static_cast<uint8_t>(in.gate), {{a.value, 'Z'}, {b.value, 'Z'}});
            else {
                // A Pauli on one qubit, applied if a measurement result is 1. Sweep bits are 0.
                const Target &bit = a.kind == Target::kQubit ? b : a, &q = a.kind == Target::kQubit ? a : b;
                if (bit.kind != Target::kRecord || q.kind != Target::kQubit) continue;
                const char pauli = in.name == "CX" || in.name == "XCZ" ? 'X' : in.name == "CZ" ? 'Z' : 'Y';
                step(Step::kFeedback, {{q.value, pauli}}).record = record(bit);
            }
        }
    }

    // exp(-i pi angle P / 2)
    void rotate(const Product& product, double angle) {
        Step& s = step(Step::kRotate, product);
        const double quarters = std::nearbyint(2 * angle);
        if (std::abs(2 * angle - quarters) < 2e-12) {  // a Clifford gate; the tolerance is that of Clifft
            s.quarters = static_cast<int8_t>(quarters - 4 * std::floor(quarters / 4));
            return;
        }
        s.alpha = std::cos(std::numbers::pi / 2 * angle);
        s.beta = -std::sin(std::numbers::pi / 2 * angle);
    }

    // With probability p[b] all errors in the bit set b != 0 happen; none if one of `operands` is leaked.
    void channel(const std::vector<double>& p, const Product& errors, const Product& operands = {}) {
        if (std::all_of(p.begin() + 1, p.end(), [](double x) { return x == 0; })) return;
        step(Step::kNoise, operands);
        std::array<double, 16> rate{};
        const bool product = product_rates(p, rate.data());
        std::vector<Branch> branches;
        for (size_t b = 1; b < p.size(); b++) {
            if ((product ? rate[b] : p[b]) == 0) continue;
            Product fault;
            for (size_t i = 0; i < errors.size(); i++)
                if (b >> i & 1) fault.push_back(errors[i]);
            const uint32_t e = event(fault);
            if (product) p_.events[e].rate = rate[b];
            else branches.push_back({e, p[b]});
        }
        exclusive(branches);
    }

    // The branches of a chain E, ELSE_CORRELATED_ERROR, ... exclude each other. Other steps may lie between them.
    void correlated_error(const Instruction& in) {
        if (in.op == Op::kCorrelatedError) end_chain();
        const double p = no_error_yet_ * in.args[0];
        no_error_yet_ *= 1 - in.args[0];
        if (p == 0) return;
        Product paulis;
        for (const Target& t : in.targets) paulis.push_back({t.value, t.pauli});
        step(Step::kNoise);
        chain_.push_back({event(paulis), p});
    }

    void end_chain() {
        exclusive(chain_);
        chain_.clear();
        no_error_yet_ = 1;
    }

    // Set the rates of events that exclude each other, from their probabilities.
    void exclusive(std::vector<Branch>& out) {
        if (out.empty()) return;
        double nothing = 1;
        for (const Branch& b : out) nothing -= b.p;
        if (out.size() == 1 && out[0].p < 0.5) {
            p_.events[out[0].event].rate = -std::log1p(-2 * out[0].p) / 2;
            return;
        }
        const uint32_t group = ++p_.groups;
        Branch& top = *std::ranges::max_element(out, {}, &Branch::p);
        if (top.p > nothing) {
            // Take the likeliest outcome for granted, so that no rate is large: it happens if there is no event of the
            // group, and its own event now means that nothing happens.
            Step& s = p_.steps[p_.events[top.event].place];
            s.base = std::exchange(p_.faults[top.event], {});
            s.group = group;
            top.p = std::max(nothing, 0.0);
        }
        double some = 0;
        for (const Branch& b : out) some += b.p;
        for (const Branch& b : out) {
            p_.events[b.event].group = group;
            p_.events[b.event].rate = some > 0 ? -std::log1p(-some) / some * b.p : 0;
        }
    }

    void jump(const Instruction& in) {
        uint32_t data;
        if (in.op == Op::kLeakage) {
            const auto [it, is_new] = leakage_.try_emplace(in.args[0], 0);
            if (is_new) {
                Transition leak;
                leak.to[0][2] = leak.to[1][3] = in.args[0];
                it->second = add_transition(leak);
            }
            data = it->second;
        } else {
            const auto it = named_.find(in.tag);
            if (it == named_.end()) fail(line_, "there is no transition with the name " + in.tag);
            data = it->second;
        }
        const Transition& t = p_.transitions[data];
        for (const Target& target : in.targets) {
            Step& s = step(Step::kJump, {{target.value, 'Z'}});
            s.data = data;
            s.always = t.common == 1;
            if (t.common > 0 && !s.always && !t.uneven()) {
                NearCliffordSampler::Event& e = p_.events[event({})];
                e.rate = -std::log1p(-t.common);
                e.group = ++p_.groups;  // a second jump at the same place does nothing
            }
            const auto kind = [](int level) { return level < 2 ? 0 : level < 4 ? kLeaked : kLost; };
            const uint8_t before = std::exchange(may_leak_[target.value], uint8_t{0});
            for (int from = 0; from < Transition::kLevels; from++) {
                if (from >= 2 && !(before & kind(from))) continue;
                if (t.stay[from] > 0) may_leak_[target.value] |= kind(from);
                for (int to = 0; to < Transition::kLevels; to++)
                    if (t.to[from][to] > 0) may_leak_[target.value] |= kind(to);
            }
        }
    }

    Program p_;
    std::map<std::string, uint32_t> named_;  // transitions
    std::map<double, uint32_t> leakage_;     // the transitions LEAKAGE(p)
    const uint32_t first_observable_;
    std::vector<uint8_t> may_leak_;  // per qubit
    uint32_t line_ = 0, results_ = 0, detectors_ = 0;
    std::vector<Branch> chain_;
    double no_error_yet_ = 1;
};

// The same circuit with all measurements at its end. A reset gives the qubit a new number, and the old one is measured at the
// end if the result counts. The value of another product is copied to a new qubit, which is measured at the end. Then the order
// of the measurements is free: a sweep through a few rounds of a code from one side to the other can need far fewer active
// qubits than one round after the other. Not for circuits with leakage.
Program deferred(const Program& p) {
    Program out = p;
    out.qubits = 0;
    out.name.clear();
    out.steps.clear();
    out.factors.clear();
    const auto fresh = [&](uint32_t q) { return out.name.push_back(p.name[q]), out.qubits++; };
    std::vector<uint32_t> now(p.qubits, kNone);  // the number of each qubit, if anything has happened to it since its last reset
    const auto renamed = [&](Slice s) {
        Product product(p[s].begin(), p[s].end());
        for (Factor& f : product) {
            if (f.pauli == 'R') continue;
            uint32_t& number = now[f.qubit];
            if (number == kNone) number = fresh(f.qubit);
            f.qubit = number;
        }
        return product;
    };
    const auto slice = [&](const Product& factors) {
        const Slice s{static_cast<uint32_t>(out.factors.size()), static_cast<uint32_t>(factors.size())};
        out.factors.insert(out.factors.end(), factors.begin(), factors.end());
        return s;
    };
    const auto turn = [&](int8_t quarters, const Product& about) {
        Step& s = out.steps.emplace_back(Step{Step::kRotate});
        s.quarters = quarters;
        s.operands = slice(about);
    };
    // Apply the Pauli b if the product a is -1: this is exp(i pi/4 (1 - a) (1 - b)).
    const auto controlled = [&](const Product& a, Factor b) {
        Product both = a;
        both.push_back(b);
        turn(1, a), turn(1, {b}), turn(3, both);
    };
    std::vector<std::optional<Factor>> holder(p.done.size());  // the Pauli that is measured at the end for each result
    std::vector<Step> last;
    for (Step s : p.steps) {
        const Product on = renamed(s.operands);
        if (s.kind == Step::kMeasure) {
            Factor value = on[0];
            uint32_t& number = now[p[s.operands][0].qubit];
            if (s.reset) {
                number = kNone;
                if (value.pauli != 'Z') {  // turn |0> into the other state
                    number = fresh(p[s.operands][0].qubit);
                    if (value.pauli == 'X') turn(1, {{number, 'Y'}});
                    else turn(3, {{number, 'X'}});
                }
            } else {
                value = {fresh(p[s.operands][0].qubit), 'Z'};
                controlled(on, {value.qubit, 'X'});
            }
            if (s.record == kNone) continue;
            holder[s.record] = value;
            Step& measurement = last.emplace_back(Step{Step::kMeasure});
            measurement.operands = slice({value});
            measurement.record = s.record;
            if (s.invert) {
                Step& constant = out.steps.emplace_back(Step{Step::kConstant});
                constant.invert = true;
                constant.record = s.record;
            }
            continue;
        }
        if (s.kind == Step::kFeedback && holder[s.record]) controlled({*holder[s.record]}, on[0]);  // and later the errors of the result
        s.operands = slice(on);
        s.base = slice(renamed(s.base));
        for (uint32_t e = s.events; e < s.events_end; e++) {
            out.events[e].place = static_cast<uint32_t>(out.steps.size());
            out.faults[e] = slice(renamed(p.faults[e]));
        }
        out.steps.push_back(s);
    }
    out.steps.insert(out.steps.end(), last.begin(), last.end());
    std::ranges::fill(out.done, static_cast<uint32_t>(out.steps.size()) - 1);
    return out;
}

// Fills in p.row_ops, p.row_op and p.busy.
void prepare(Program& p) {
    static const std::vector<std::vector<RowOp>> gates = row_operations();
    const auto busy = [&](const Step& s) {
        switch (s.kind) {
            case Step::kGate:
            case Step::kHerald:
            case Step::kInteract: return false;
            case Step::kNoise: return s.group != 0;
            case Step::kJump: return s.always || p.transitions[s.data].uneven();
            default: return true;
        }
    };
    const uint32_t steps = static_cast<uint32_t>(p.steps.size());
    p.busy.assign(steps + 1, steps);
    for (uint32_t t = steps; t-- > 0;) p.busy[t] = busy(p.steps[t]) ? t : p.busy[t + 1];
    p.row_ops.clear();
    p.row_op.clear();
    for (const Step& s : p.steps) {
        p.row_op.push_back(static_cast<uint32_t>(p.row_ops.size()));
        if (s.kind != Step::kGate) continue;
        const auto row = [&](uint32_t i) { return p[s.operands][i / 2].qubit + (i % 2 ? p.qubits : 0); };
        for (const RowOp& op : gates[s.gate]) p.row_ops.push_back({op.kind, op.phase, row(op.to), row(op.from)});
    }
    p.row_op.push_back(static_cast<uint32_t>(p.row_ops.size()));
}

// ---------------------------------------------------------------------------------------------------
// The state of one shot.

Complex times(Complex a, Complex b) {  // without the checks for infinities of operator*
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// The state vector of the k active qubits. An operator Q on them is a product of Paulis with a plus sign,
// Q = i^|a & b| X^a Z^b, where bit j of a and b stands for active qubit j. So (Q phi)(i) = i^|a & b| (-1)^(b.j) phi(j)
// with j = i ^ a.
class Phi {
  public:
    void reset() { v_.assign(1, 1.0); }

    // phi <- (alpha + beta Q) phi, for a beta that is real or imaginary
    void combine(uint64_t a, uint64_t b, double alpha, Complex beta) {
        if (a == 0) {
            const Complex factor[2] = {alpha + beta, alpha - beta};
            for_indices(v_.size(), b, [&](size_t i, bool minus) { v_[i] = times(v_[i], factor[minus]); });
            return;
        }
        const Complex g = times(beta, power_of_i(a & b));
        const double turn = odd(a & b) ? -1 : 1;  // Q maps phi(i) to phi(j) with another sign than phi(j) to phi(i)
        const auto loop = [&](double by, const auto& multiply) {
            for_pairs(a, b, [&](size_t i, size_t j, bool minus) {
                const Complex x = v_[i], y = v_[j];
                const double to_high = minus ? -by : by;
                v_[i] = alpha * x + multiply(turn * to_high, y);
                v_[j] = alpha * y + multiply(to_high, x);
            });
        };
        if (g.imag() == 0) loop(g.real(), [](double r, Complex x) { return r * x; });
        else loop(g.imag(), [](double r, Complex x) { return Complex{-r * x.imag(), r * x.real()}; });
    }

    // Add a qubit in the state (|0> + |1>) / sqrt(2), after the others, and apply alpha + beta Z to it.
    void grow(double alpha, Complex beta) {
        const size_t n = v_.size();
        const Complex zero = (alpha + beta) * std::numbers::sqrt2 / 2.0, one = (alpha - beta) * std::numbers::sqrt2 / 2.0;
        v_.resize(2 * n);
        for (size_t i = 0; i < n; i++) {
            v_[n + i] = times(v_[i], one);
            v_[i] = times(v_[i], zero);
        }
    }

    // The squared norms of the parts of phi with Q = 1 and Q = -1. Both are sums of squares, so that an
    // outcome that is impossible gets a probability near 1e-32 and not one near 1e-16.
    std::array<double, 2> split(uint64_t a, uint64_t b) const {
        std::array<double, 2> w{};
        if (a == 0) {
            for_indices(v_.size(), b, [&](size_t i, bool minus) { w[minus] += std::norm(v_[i]); });
            return w;
        }
        const Complex g = power_of_i(a & b), h = odd(a & b) ? -g : g;
        for_pairs(a, b, [&](size_t i, size_t j, bool minus) {
            const Complex x = v_[i], y = times(minus ? -h : h, v_[j]);
            w[0] += std::norm(x + y) / 2;
            w[1] += std::norm(x - y) / 2;
        });
        return w;
    }

    // phi <- its part with Q = (-1)^c, whose squared norm is w, normalised, and without the last qubit on which
    // Q acts, by X if it does so on any. The basis changes such that Q becomes Z on this qubit; see Frame::to_z.
    void project(uint64_t a, uint64_t b, bool c, double w) {
        const size_t n = v_.size() / 2, top = std::bit_floor(a ? a : b);
        const Complex g = c ? -power_of_i(a & b) : power_of_i(a & b);
        const double scale = 1 / std::sqrt(a ? 2 * w : w);
        for (size_t to = 0; to < n; to++) {
            const size_t i = (to & (top - 1)) | (to & ~(top - 1)) << 1;  // never before `to`
            if (a) v_[to] = scale * (v_[i] + times(odd(b & (i ^ a)) ? -g : g, v_[i ^ a]));
            else v_[to] = scale * v_[odd(b & i) == c ? i : i | top];
        }
        v_.resize(n);
    }

  private:
    static Complex power_of_i(uint64_t bits) {
        constexpr std::array<Complex, 4> kPower{Complex{1, 0}, Complex{0, 1}, Complex{-1, 0}, Complex{0, -1}};
        return kPower[std::popcount(bits) & 3];
    }

    // Calls f(i, whether b.i is odd) for i = first .. first + n - 1. n is a power of 2, and first a multiple of n.
    template <class F>
    static void for_indices(size_t n, uint64_t b, const F& f, size_t first = 0) {
        uint64_t signs = 0;  // for i = 0 .. 63
        for (int j = 0; j < 6; j++) signs |= (b >> j & 1 ? ~signs : signs) << (1 << j) & ~uint64_t{0} >> (64 - (2 << j));
        for (size_t block = first; block < first + n; block += 64) {
            uint64_t now = (odd(b >> 6 & block >> 6) ? ~signs : signs) >> (block & 63);
            for (size_t i = block; i < block + std::min<size_t>(n, 64); i++, now >>= 1) f(i, now & 1);
        }
    }
    // Calls f(i, i ^ a, whether b.i is odd) for every i without the highest bit of a.
    template <class F>
    void for_pairs(uint64_t a, uint64_t b, const F& f) const {
        const size_t top = std::bit_floor(a);
        for (size_t first = 0; first < v_.size(); first += 2 * top)
            for_indices(top, b, [&](size_t i, bool minus) { f(i, i ^ a, minus); }, first);
    }

    std::vector<Complex> v_{1.0};
};

// The Clifford operation U, as the images U^-1 P U of the physical Paulis P = X_0, .., X_n-1, Z_0, .., Z_n-1 (rows
// 0 .. 2n-1). A row is i^phase X^x Z^z on the virtual qubits. Row 2n holds the operator at hand. The rows after it hold
// more operators on the virtual qubits, which do not change with U. W is the number of words of x, if the compiler is
// to know it, or 0.
template <uint32_t W>
class Frame {
  public:
    explicit Frame(uint32_t qubits)
        : n_(qubits), words_((qubits + 63) / 64), bits_((size_t{2} * n_ + 1) * 2 * words_), phase_(size_t{2} * n_ + 1) {}

    void reset() {
        shrink(0);
        std::ranges::fill(bits_, 0);
        std::ranges::fill(phase_, uint8_t{0});
        for (uint32_t q = 0; q < n_; q++) {
            x(q)[q / 64] = uint64_t{1} << (q % 64);
            z(n_ + q)[q / 64] = uint64_t{1} << (q % 64);
        }
    }

    void gates(std::span<const RowOp> ops) {
        for (const RowOp& op : ops) {
            if (op.kind == RowOp::kMultiply) multiply(op.to, op.from);
            if (op.kind == RowOp::kSwap) {
                std::swap_ranges(x(op.to), x(op.to) + 2 * words(), x(op.from));
                std::swap(phase_[op.to], phase_[op.from]);
            }
            phase_[op.to] += op.phase;
        }
    }

    // U <- P U for a Pauli P on qubit q
    void pauli(Factor f) {
        if (f.pauli != 'X') phase_[f.qubit] += 2;
        if (f.pauli != 'Z') phase_[n_ + f.qubit] += 2;
    }

    // Take the image of a product of Paulis as the operator at hand.
    void take(std::span<const Factor> product) {
        bool first = true;
        const auto times = [&](uint32_t r) { first ? copy(hand(), r) : multiply(hand(), r), first = false; };
        for (const Factor& f : product) {
            if (f.pauli != 'Z') times(f.qubit);
            if (f.pauli != 'X') times(n_ + f.qubit);
            phase_[hand()] += f.pauli == 'Y';
        }
    }

    // The operators after the one at hand: append it to them, take number i, move number `from` to place `to`, and keep
    // only the first m.
    void put_aside() {
        shrink(aside() + 1);
        copy(hand() + aside(), hand());
    }
    void take_aside(uint32_t i) { copy(hand(), hand() + 1 + i); }
    void move_aside(uint32_t to, uint32_t from) { copy(hand() + 1 + to, hand() + 1 + from); }
    void shrink(uint32_t m) {
        phase_.resize(hand() + 1 + m);
        bits_.resize(phase_.size() * 2 * words());
    }
    uint32_t aside() const { return static_cast<uint32_t>(phase_.size()) - hand() - 1; }
    // Is number i a Z on some of the dormant qubits, that is 1 or -1?
    bool idle(uint32_t i, std::span<const uint64_t> dormant) const {
        uint64_t rest = 0;
        for (uint32_t w = 0; w < words(); w++) rest |= x(hand() + 1 + i)[w] | (z(hand() + 1 + i)[w] & ~dormant[w]);
        return rest == 0;
    }
    // Do numbers i and j anticommute? Number -1 is the operator at hand.
    bool anticommute(int i, int j) const { return anticommutes(hand() + 1 + i, hand() + 1 + j); }

    // U <- exp(-i pi/4 quarters P) U for the P whose image is at hand
    void quarter_turns(int quarters) {
        for (uint32_t r = 0; r < 2 * n_; r++) {
            if (!anticommutes(r, hand())) continue;
            if (quarters % 2) multiply(r, hand());
            phase_[r] += static_cast<uint8_t>(4 - quarters);
        }
    }

    // Is the image of X or Z on a qubit, or the operator at hand, a product of Paulis with a minus sign?
    bool negative(Factor f) const { return negative(f.pauli == 'X' ? f.qubit : n_ + f.qubit); }
    bool negative() const { return negative(hand()); }

    // Let Q be the operator at hand without its sign. It acts on the virtual qubit p, among others. Change the
    // virtual basis by the Clifford operation that maps Q to Z_p; D to X_p, where D is Z_p if Q flips qubit p and X_p if
    // not; and a Pauli R on another qubit to R, or to R X_p if it anticommutes with Q. Then flip qubit p if `one`.
    void to_z(uint32_t p, bool one) {
        const uint64_t *a = x(hand()), *b = z(hand());
        const uint32_t word = p / 64, shift = p % 64;
        const uint64_t bit = uint64_t{1} << shift;
        const uint32_t half = a[word] & bit ? 0 : words();  // which half of a row tells whether it anticommutes with D
        int ys = 2 * one;
        for (uint32_t w = 0; w < words(); w++) ys += std::popcount(a[w] & b[w]);
        for (uint32_t r = 0; r < phase_.size(); r++) {
            if (r == hand()) continue;
            // R = (R Q) Q, where R Q commutes with D, if R does not.
            uint64_t *rx = x(r), *rz = z(r), za = 0, xb = 0;
            const uint64_t hit = uint64_t{0} - (rx[half + word] >> shift & 1);
            for (uint32_t w = 0; w < words(); w++) {
                za ^= rz[w] & a[w];
                xb ^= rx[w] & b[w];
                rx[w] ^= a[w] & hit;
                rz[w] ^= b[w] & hit;
            }
            phase_[r] += static_cast<uint8_t>((ys + 2 * odd(za)) & hit);
            rx[word] = (rx[word] & ~bit) | uint64_t{odd(za ^ xb)} << shift;
            rz[word] = (rz[word] & ~bit) | (hit & bit);
        }
    }

    std::span<const uint64_t> x() const { return {x(hand()), words()}; }
    std::span<const uint64_t> z() const { return {z(hand()), words()}; }

    // The rows, except the one at hand, that have a Z (or Y) on the virtual qubit p.
    std::vector<uint32_t> flipped_by_x(uint32_t p) const {
        std::vector<uint32_t> rows;
        for (uint32_t r = 0; r < phase_.size(); r++)
            if (r != hand() && z(r)[p / 64] >> (p % 64) & 1) rows.push_back(r);
        return rows;
    }

  private:
    uint32_t words() const {
        if constexpr (W > 0) return W;
        else return words_;
    }
    uint32_t hand() const { return 2 * n_; }
    uint64_t* x(uint32_t r) { return bits_.data() + size_t{r} * 2 * words(); }
    uint64_t* z(uint32_t r) { return x(r) + words(); }
    const uint64_t* x(uint32_t r) const { return bits_.data() + size_t{r} * 2 * words(); }
    const uint64_t* z(uint32_t r) const { return x(r) + words(); }

    void copy(uint32_t to, uint32_t from) {
        for (uint32_t w = 0; w < 2 * words(); w++) x(to)[w] = x(from)[w];
        phase_[to] = phase_[from];
    }
    // row r <- row r * row s
    void multiply(uint32_t r, uint32_t s) {
        uint64_t *to = x(r), cross = 0;
        const uint64_t* from = x(s);
        for (uint32_t w = 0; w < words(); w++) cross ^= to[words() + w] & from[w];
        for (uint32_t w = 0; w < 2 * words(); w++) to[w] ^= from[w];
        phase_[r] += static_cast<uint8_t>(phase_[s] + 2 * odd(cross));
    }
    bool negative(uint32_t r) const {
        int ys = 0;
        for (uint32_t w = 0; w < words(); w++) ys += std::popcount(x(r)[w] & z(r)[w]);
        return (phase_[r] - ys) & 2;
    }
    bool anticommutes(uint32_t r, uint32_t s) const {
        uint64_t sum = 0;
        for (uint32_t w = 0; w < words(); w++) sum ^= (x(r)[w] & z(s)[w]) ^ (z(r)[w] & x(s)[w]);
        return odd(sum);
    }

    uint32_t n_, words_;
    std::vector<uint64_t> bits_;  // per row the words of x, then those of z
    std::vector<uint8_t> phase_;
};

// ---------------------------------------------------------------------------------------------------
// Random choices. Each belongs to a place in the circuit: the shot with a certain seed makes the same choices
// elsewhere if a noise event is added to it or removed, and also on every path that leads to its result.

constexpr double kImpossible = 1e-20;  // smaller probabilities are rounding errors; see Phi::split

class Draw {
  public:
    void start(uint64_t seed) { seed_ = mix(seed + kGolden); }
    void at(uint32_t step) { place_ = (uint64_t{1} << 32) + 8 * uint64_t{step}; }  // for up to 8 choices
    bool flip(double p) { return place_++, p > kImpossible && static_cast<double>(word(place_ - 1) >> 11) * 0x1p-53 < p; }
    bool coin(uint32_t c) const { return word(c / 64) >> (c % 64) & 1; }
    uint64_t coins(uint32_t c, uint32_t) const { return word(c / 64); }  // coins c, c + 1, ..; c is a multiple of 64

  private:
    uint64_t word(uint64_t i) const { return mix(seed_ + (i + 1) * kGolden); }
    uint64_t seed_ = 0, place_ = 0;
};

// Not random: all possible sequences of choices, one after the other, with their probabilities.
class Enumerate {
  public:
    double probability() const { return probability_; }
    // Go back to the start, with the next sequence. Returns false if there is none.
    bool next() {
        while (!path_.empty() && (path_.back().value || path_.back().p < kImpossible)) path_.pop_back();
        if (path_.empty()) return false;
        path_.back().value = true;
        at_ = 0;
        probability_ = 1;
        return true;
    }

    void at(uint32_t) {}
    bool flip(double p) {
        if (at_ == path_.size()) path_.push_back({p, 1 - p < kImpossible});
        const Choice& c = path_[at_++];
        probability_ *= c.value ? c.p : 1 - c.p;
        return c.value;
    }
    bool coin(uint32_t) { return flip(0.5); }
    uint64_t coins(uint32_t, uint32_t n) {
        uint64_t w = 0;
        for (uint32_t i = 0; i < n; i++) w |= uint64_t{flip(0.5)} << i;
        return w;
    }

  private:
    struct Choice {
        double p;
        bool value;
    };
    std::vector<Choice> path_;
    size_t at_ = 0;
    double probability_ = 1;
};

// Sums of results that must have a given value. No two of them have the same last result, so that each is decided by one measurement.
struct Demands {
    struct Sum {
        std::vector<uint32_t> results;  // the last one is the one that is decided last
        std::vector<uint32_t> of;       // it is the sum of these of the wanted bits
    };
    std::vector<Sum> sums;                     // with at least one result
    std::vector<std::vector<uint32_t>> empty;  // sums of wanted bits to which no result contributes
    std::vector<uint32_t> last;                // per result: the number of the sum that it decides, or kNone

    Demands(const Program& p, std::span<const uint32_t> bits) : last(p.result_bits.size(), kNone) {
        std::vector<uint32_t> when(p.result_bits.size());
        for (uint32_t t = 0; t < p.steps.size(); t++)
            if (p.steps[t].record != kNone && p.steps[t].kind != Step::kFeedback) when[p.steps[t].record] = t;
        std::map<uint32_t, std::vector<uint32_t>> results;  // per row bit
        for (uint32_t m = 0; m < p.result_bits.size(); m++)
            for (uint32_t bit : p.result_bits[m]) results[bit].push_back(m);
        const auto add = [](std::vector<uint32_t>& to, const std::vector<uint32_t>& from) {  // both sorted
            std::vector<uint32_t> sum;
            std::ranges::set_symmetric_difference(to, from, std::back_inserter(sum));
            to = std::move(sum);
        };
        for (uint32_t i = 0; i < bits.size(); i++) {
            Sum s{results[bits[i]], {i}};
            uint32_t end = kNone;
            while (!s.results.empty()) {
                end = *std::ranges::max_element(s.results, {}, [&](uint32_t m) { return when[m]; });
                if (last[end] == kNone) break;
                add(s.results, sums[last[end]].results);
                add(s.of, sums[last[end]].of);
            }
            if (s.results.empty()) {
                empty.push_back(std::move(s.of));
            } else {
                last[end] = static_cast<uint32_t>(sums.size());
                sums.push_back(std::move(s));
            }
        }
    }
};

// Random, except for the measurements that decide a sum of results: these have the result that is wanted, and `probability`
// is the product of the probabilities of these results.
class Force : public Draw {
  public:
    void start(uint64_t seed, const Demands& demands) {
        Draw::start(seed);
        demands_ = &demands;
        value_.assign(demands.last.size(), 0);
        probability = 1;
    }
    int wanted(uint32_t result) const {
        const uint32_t i = result == kNone ? kNone : demands_->last[result];
        if (i == kNone) return -1;
        bool value = goal[i];
        for (uint32_t m : demands_->sums[i].results) value ^= m != result && value_[m];
        return value;
    }
    void known(uint32_t result, bool value) { value_[result] = value; }

    std::vector<uint8_t> goal;  // of each sum
    double probability = 1;

  private:
    const Demands* demands_ = nullptr;
    std::vector<uint8_t> value_;  // of each result, without its errors
};

// Both together: the part of a shot that is not Clifford.
template <class Choices>
struct Core : Choices, Phi {
    // Measure Q and drop its last qubit. Returns c for the outcome (-1)^c, which is `wanted` unless that is negative or impossible.
    bool measure(uint64_t a, uint64_t b, int wanted = -1) {
        const auto w = split(a, b);
        minus = w[1] / (w[0] + w[1]);
        bool c = wanted < 0 ? this->flip(minus) : wanted != 0;
        if (wanted >= 0 && w[c] < kImpossible * w[!c]) c = !c;
        project(a, b, c, w[c]);
        return c;
    }
    double minus = 0;  // the probability that c was 1 in the last measurement
    void rotation(uint32_t) {}
    template <uint32_t W>
    void outcome(const Frame<W>&, uint32_t, const std::vector<uint32_t>&) {}
};

// Runs a shot gate by gate. Core is a Core<Draw>, a Core<Enumerate> or a Recorder. W: see Frame.
//
// A rotation waits until something does not commute with it: a measurement, or a later rotation that is needed for one.
// Many measurements commute with most rotations before them, so this keeps the number of active qubits small.
template <class Core, uint32_t W = 0>
class Machine {
  public:
    explicit Machine(const Program& p) : p_(p), frame_(p.qubits), level_(p.qubits), dormant_((p.qubits + 63) / 64) {}

    // `events` are in the order of the circuit, at most one of each group. `row` is all zero before. Returns false
    // if the shot is abandoned.
    bool run(std::span<const uint32_t> events, Core& core, uint64_t* row) {
        core_ = &core;
        row_ = row;
        frame_.reset();
        std::ranges::fill(level_, uint8_t{0});
        std::ranges::fill(dormant_, ~uint64_t{0});
        active_.clear();
        waiting_.clear();
        leaked_ = 0;
        auto event = events.begin();
        auto check = p_.selection.begin();
        const uint32_t end = static_cast<uint32_t>(p_.steps.size());
        for (uint32_t t = 0;; t++) {
            if (leaked_ == 0) {  // go on to the next step at which something else happens than gates
                const uint32_t next = std::min(p_.busy[t], event == events.end() ? end : p_.events[*event].place);
                frame_.gates(p_.gates(t, next));
                t = next;
            }
            for (; check != p_.selection.end() && check->first < t; ++check)
                if (get(check->second)) return false;
            if (t == end) return true;
            const auto here = event;
            while (event != events.end() && *event < p_.steps[t].events_end) ++event;
            core.at(t);
            step(t, {here, event}, events);
            if constexpr (kForced)
                if (core.probability == 0) return false;
        }
    }

    bool waits() const { return !waiting_.empty(); }

    // Take the image of a product of Paulis, and find the waiting rotations that it needs.
    void find_needed(std::span<const Factor> product) {
        frame_.take(product);
        needed_.clear();
        for (int i = static_cast<int>(waiting_.size()); i-- > 0;)
            if (frame_.anticommute(i, -1) || std::ranges::any_of(needed_, [&](int j) { return frame_.anticommute(i, j); })) needed_.push_back(i);
    }

    // If the product were measured now: how many more qubits would be active, and how many rotations would be applied?
    // Without any rotation a measurement is always welcome. The numbers may be too small if they are above `limit`.
    std::pair<int, size_t> cost(std::span<const Factor> product, std::pair<int, size_t> limit) {
        find_needed(product);
        if (needed_.empty()) return {-1, 0};
        // A rotation makes a qubit active if the set of dormant qubits that it flips is independent of those before it.
        std::vector<BitSet> basis;
        const auto independent = [&] {  // the operator at hand
            BitSet flipped;
            for (uint32_t w = 0; w < dormant_.size(); w++)
                for (uint64_t hits = frame_.x()[w] & dormant_[w]; hits; hits &= hits - 1) flipped.push_back(64 * w + std::countr_zero(hits));
            for (const BitSet& b : basis)
                if (std::ranges::binary_search(flipped, b[0])) flip(flipped, b);
            if (!flipped.empty()) basis.push_back(flipped);
            return !flipped.empty();
        };
        for (int i : needed_) {
            frame_.take_aside(i), independent();
            if (static_cast<int>(basis.size()) - 1 > limit.first) break;
        }
        const int more = static_cast<int>(basis.size());
        frame_.take(product);
        return {independent() ? more : more - 1, needed_.size()};
    }

  private:
    static constexpr bool kForced = requires(Core& core) { core.wanted(0); };

    bool get(uint32_t bit) const { return row_[bit / 64] >> (bit % 64) & 1; }
    void flip_result(uint32_t m) {
        for (uint32_t bit : p_.result_bits[m]) row_[bit / 64] ^= uint64_t{1} << (bit % 64);
    }

    void set_level(uint32_t q, int level) {
        leaked_ += (level != 0) - (level_[q] != 0);
        level_[q] = static_cast<uint8_t>(level);
    }

    void step(uint32_t t, std::span<const uint32_t> here, std::span<const uint32_t> events) {
        const Step& s = p_.steps[t];
        const std::span<const Factor> on = p_[s.operands];
        const bool all_there = leaked_ == 0 || std::ranges::all_of(on, [&](const Factor& f) { return level_[f.qubit] == 0; });
        switch (s.kind) {
            case Step::kGate:
                if (all_there) frame_.gates(p_.gates(t, t + 1));
                return;
            case Step::kFeedback:
                if (all_there && get(p_.first_result + s.record)) frame_.pauli(on[0]);
                return;
            case Step::kRotate:
                if (!all_there) return;
                frame_.take(on);
                if (s.quarters >= 0) {
                    frame_.quarter_turns(s.quarters);
                } else {
                    frame_.put_aside();
                    waiting_.push_back(t);
                }
                return;
            case Step::kMeasure: return measure(s, on, all_there);
            case Step::kConstant:
                if (s.invert) flip_result(s.record);
                if constexpr (kForced) known(s.record, s.invert);
                return;
            case Step::kHerald:
                if (level_[on[0].qubit] == 2 || level_[on[0].qubit] == 3) flip_result(s.record);
                return;
            case Step::kNoise:
                for (uint32_t e : here) fault(p_[p_.faults[e]], all_there);
                if (s.group && std::ranges::none_of(events, [&](uint32_t e) { return p_.events[e].group == s.group; }))
                    fault(p_[s.base], all_there);
                return;
            case Step::kJump: return jump(s, on[0].qubit, s.always || !here.empty());
            case Step::kInteract: return interact(s, on[0].qubit, on[1].qubit);
        }
    }

    void fault(std::span<const Factor> factors, bool all_there) {
        for (const Factor& f : factors)
            if (f.pauli == 'R') flip_result(f.qubit);
            else if (all_there && level_[f.qubit] == 0) frame_.pauli(f);
    }

    void measure(const Step& s, std::span<const Factor> product, bool all_there) {
        const uint32_t q = product[0].qubit;
        bool result;
        int wanted = -1;
        if constexpr (kForced) {
            wanted = core_->wanted(s.record);
            if (wanted >= 0) wanted ^= static_cast<int>(s.invert);
        }
        if (all_there) {
            result = s.reset ? reset(s, product[0], wanted) : project(s, product, wanted);
        } else {
            result = core_->flip(p_.leaked_readout[level_[q] - 2]);
            if (s.reset && (level_[q] != 4 || p_.reset_restores_lost)) {
                set_level(q, 0);
                reset(s, product[0]);
            }
        }
        if (s.record != kNone && result != s.invert) flip_result(s.record);
        if constexpr (kForced)
            if (s.record != kNone) known(s.record, result != s.invert);
    }

    // The value of a result. If it is the last one of a sum, and not the wanted value, then the shot is impossible.
    void known(uint32_t record, bool value) {
        if (const int wanted = core_->wanted(record); wanted >= 0 && (wanted == 1) != value) core_->probability = 0;
        core_->known(record, value);
    }

    // Measure a Pauli product: the state is in the eigenspace (-1)^result afterwards. The result is `wanted` unless
    // that is negative or impossible.
    bool project(const Step& s, std::span<const Factor> product, int wanted = -1) {
        take(product);
        const bool negative = frame_.negative();
        bool c = false;
        uint32_t p = flipped_dormant();
        if (p != kNone) {
            c = wanted < 0 ? core_->coin(s.coin) : (wanted == 1) != negative;
            if constexpr (kForced)
                if (wanted >= 0) core_->probability /= 2;
        } else if (const auto [a, b] = active_part(); a | b) {
            c = core_->measure(a, b, wanted < 0 ? -1 : (wanted == 1) != negative);
            if constexpr (kForced)
                if (wanted >= 0) core_->probability *= c ? core_->minus : 1 - core_->minus;
            const size_t j = std::bit_width(a ? a : b) - 1;
            p = active_[j];
            active_.erase(active_.begin() + j);
            dormant_[p / 64] |= uint64_t{1} << (p % 64);
        }
        if (p != kNone) {
            frame_.to_z(p, c);
            core_->outcome(frame_, p, waiting_);
        }
        // A Pauli that was just measured does nothing to the state. Use it to make the sign of another one's image +, so
        // that the signs do not depend on the whole past.
        if (const Factor f = product[0]; product.size() == 1 && frame_.negative(another(f))) frame_.pauli(f);
        return c != negative;
    }

    // Measure the Pauli f and put the qubit into its +1 eigenstate.
    bool reset(const Step& s, Factor f, int wanted = -1) {
        const bool result = project(s, {&f, 1}, wanted);
        if (result) frame_.pauli(another(f));
        return result;
    }

    static Factor another(Factor f) { return {f.qubit, f.pauli == 'X' ? 'Z' : 'X'}; }

    // Take the image of a product of Paulis, after all rotations that it has to wait for.
    void take(std::span<const Factor> product) {
        find_needed(product);
        std::ranges::reverse(needed_);
        for (int i : needed_) {
            const Step& s = p_.steps[waiting_[i]];
            frame_.take_aside(i);
            apply(s, s.alpha, {0, s.beta});
        }
        if (!needed_.empty()) frame_.take(product);
        // Forget these, and also those that do nothing now and could have happened before all others that wait.
        int left = 0;
        auto next = needed_.begin();
        for (int i = 0; i < static_cast<int>(waiting_.size()); i++) {
            const bool applied = next != needed_.end() && *next == i;
            next += applied;
            bool done = applied || frame_.idle(i, dormant_);
            for (int j = 0; j < left && done && !applied; j++) done = !frame_.anticommute(i, j);
            if (done) continue;
            frame_.move_aside(left, i);
            waiting_[left++] = waiting_[i];
        }
        waiting_.resize(left);
        frame_.shrink(left);
    }

    // Apply alpha + beta P for the operator P at hand.
    void apply(const Step& s, double alpha, Complex beta) {
        core_->rotation(static_cast<uint32_t>(&s - p_.steps.data()));
        if (frame_.negative()) beta = -beta;
        if (const uint32_t p = flipped_dormant(); p != kNone) {
            if (active_.size() == p_.max_active)
                fail(s.line, "more than max_active = " + std::to_string(p_.max_active) + " active qubits are needed");
            frame_.to_z(p, false);
            active_.push_back(p);
            dormant_[p / 64] &= ~(uint64_t{1} << (p % 64));
            core_->grow(alpha, beta);
        } else if (const auto [a, b] = active_part(); a | b) {
            core_->combine(a, b, alpha, beta);
        }
    }

    // A dormant virtual qubit that the operator at hand flips.
    uint32_t flipped_dormant() const {
        const std::span<const uint64_t> x = frame_.x();
        for (uint32_t w = 0; w < x.size(); w++)
            if (const uint64_t hit = x[w] & dormant_[w]) return 64 * w + std::countr_zero(hit);
        return kNone;
    }

    // The operator at hand on the active qubits. (Z on a dormant one is 1.)
    std::pair<uint64_t, uint64_t> active_part() const {
        uint64_t a = 0, b = 0;
        for (size_t j = 0; j < active_.size(); j++) {
            const uint32_t w = active_[j] / 64, i = active_[j] % 64;
            a |= (frame_.x()[w] >> i & 1) << j;
            b |= (frame_.z()[w] >> i & 1) << j;
        }
        return {a, b};
    }

    void jump(const Step& s, uint32_t q, bool event) {
        const Transition& t = p_.transitions[s.data];
        int from = level_[q];
        if (from < 2 && !event && !t.uneven()) return;
        if (from < 2 && !event && !(t.common > 0 && core_->flip(t.common))) {
            // A jump from the level `from`, with the probability `extra` that this level has.
            from = t.extra[1] > 0;
            const double extra = t.extra[from], here = probability(q, from), jumps = extra * here;
            if (!core_->flip(jumps)) {
                // The state is less likely in this level now.
                if (here == 0 || here == 1) return;
                const double keep = std::sqrt((1 - extra) / (1 - jumps)), other = 1 / std::sqrt(1 - jumps);
                const Factor f{q, 'Z'};
                frame_.take({&f, 1});
                apply(s, (keep + other) / 2, from ? (other - keep) / 2 : (keep - other) / 2);
                return;
            }
            reset(s, {q, 'Z'}, from);
        } else if (from < 2) {
            from = reset(s, {q, 'Z'});
        }
        // Where to? A leaked qubit may also stay where it is.
        const double stay = level_[q] ? t.stay[from] : 0;
        int to = 0;
        while (to < Transition::kLevels && !(t.to[from][to] > 0 && core_->flip(t.to[from][to] / (t.rest[from][to] + stay)))) to++;
        if (to == Transition::kLevels) return;
        // The state vector has |0> in the place of a leaked qubit.
        set_level(q, to < 2 ? 0 : to);
        if (to == 1) frame_.pauli({q, 'X'});
    }

    // Of the level v = 0 or 1 of qubit q.
    double probability(uint32_t q, int v) {
        const Factor f{q, 'Z'};
        take({&f, 1});
        if (flipped_dormant() != kNone) return 0.5;
        const auto [a, b] = active_part();
        if (!(a | b)) return frame_.negative() == (v == 1);
        const auto w = core_->split(a, b);
        return w[frame_.negative() != (v == 1)] / (w[0] + w[1]);
    }

    void interact(const Step& s, uint32_t source, uint32_t partner) {
        if ((level_[source] != 2 && level_[source] != 3) || level_[partner] != 0) return;
        const std::array<double, 4>& p = p_.interactions[s.data];
        double rest = 1;
        for (int i = 0; i < 3; i++) {
            if (p[i] > 0 && core_->flip(p[i] / rest)) {
                frame_.pauli({partner, "XYZ"[i]});
                break;
            }
            rest -= p[i];
        }
        if (core_->flip(p[3])) set_level(partner, reset(s, {partner, 'Z'}) ? 3 : 2);
    }

    const Program& p_;
    Frame<W> frame_;
    std::vector<uint8_t> level_;     // per physical qubit: 0 for the levels 0 and 1, or 2, 3, 4
    int leaked_ = 0;                 // the number of qubits with another level than 0
    std::vector<uint64_t> dormant_;  // bit set of virtual qubits
    std::vector<uint32_t> active_;   // the other virtual qubits, in their order in phi
    std::vector<uint32_t> waiting_;  // the steps of the rotations that wait; their Paulis are aside in the frame
    std::vector<int> needed_;        // numbers of some of these
    Core* core_ = nullptr;
    uint64_t* row_ = nullptr;
};

// ---------------------------------------------------------------------------------------------------
// Shots without leakage. In all of them the same qubits are active at each step, and the operators that act on phi are
// the same up to their signs. Every noise event and every random outcome flips a fixed set of these signs and of the
// output bits. So a shot is: XOR the sets of its events and of its coins, then run the operations on phi.

struct Trace {
    struct Op {
        enum Kind : uint8_t { kGrow, kCombine, kMeasure } kind;
        uint32_t step = 0;
        uint64_t a = 0, b = 0;
        double alpha = 0;
        Complex beta{};
        uint32_t sign = kNone;  // the row bit that reverses the sign of beta
    };
    struct Stage {  // some rotations, and then perhaps a measurement
        uint32_t first = 0, last = 0;             // ops
        uint32_t word = 0, shift = 0, mask = 0;   // where the signs of these ops are in a row
        bool empty = false;                       // no qubit is active after this
        uint32_t certain = 0;                     // if not 0: the outcomes of the stages from here to number certain - 1 are
                                                  // +1 unless a sign is flipped, and no qubit is active before and after them
        uint32_t flips = 0, flips_end = 0;        // flips[flips .. flips_end - 1], if its outcome is -1
        uint32_t check = 0, check_end = 0;        // selected[check .. check_end - 1] are final after this
    };
    struct Coins {  // four coins with the values v flip add[v] in one word of a row
        uint32_t word;
        std::array<uint64_t, 16> add{};
    };
    std::vector<Op> ops;
    std::vector<Stage> stages;
    std::vector<std::pair<uint32_t, uint64_t>> flips, selected;  // (word, mask) of a row
    uint32_t selected_now = 0;                                   // so many of `selected` are final before the first stage
    uint32_t coins = 0;
    std::vector<Coins> coin_flips;     // those of coins 4i .. 4i+3 are number coin_start[i] .. coin_start[i + 1] - 1
    std::vector<uint32_t> coin_start;
    uint32_t most_active = 0;
};

// Takes the place of Core in the shot without noise in which all outcomes are +1, and writes down what happens to phi.
//
// It also decides about the order of measurements that commute, and changes the program accordingly: next is always the one
// after which the fewest qubits are active. With coherent errors on all data qubits of a surface code, for example, a
// round of measurements then needs about as many active qubits as the code is wide, and not as many as it has stabilizers.
struct Recorder {
    struct Outcome {
        uint32_t step;
        int op;                       // in `ops`; -1 for a coin
        std::vector<uint32_t> flips;  // what the outcome -1 flips: X_q (q), Z_q (qubits + q), the rotation of step t (2 qubits + t)
    };
    explicit Recorder(Program program) : p(std::move(program)), machine(p), row((p.first_result + p.done.size() + 63) / 64 + 1) { prepare(p); }

    // Returns the error if more than max_active active qubits are needed.
    std::exception_ptr run() {
        try {
            machine.run({}, *this, row.data());
            return nullptr;
        } catch (const std::invalid_argument&) {
            return std::current_exception();
        }
    }

    Program p;
    Machine<Recorder> machine;
    std::vector<uint64_t> row;
    std::vector<Trace::Op> ops;
    std::vector<Outcome> outcomes;
    uint32_t step = 0, rotated = 0, active = 0, most_active = 0;
    uint32_t layer = 0;  // the end of the measurements that commute with the present one

    // May the measurements s and t change places?
    bool commute(const Step& s, const Step& t) const {
        bool same = true;
        for (const Factor& f : p[s.operands])
            for (const Factor& g : p[t.operands]) {
                if (f.qubit != g.qubit) continue;
                if (s.reset || t.reset) return false;
                same ^= f.pauli != g.pauli;
            }
        return same;
    }
    // Does nothing happen at this step but errors of results?
    bool only_results(const Step& s) const {
        const auto results = [&](Slice errors) { return std::ranges::all_of(p[errors], [](const Factor& f) { return f.pauli == 'R'; }); };
        return s.kind == Step::kNoise && results(s.base) &&
               std::all_of(p.faults.begin() + s.events, p.faults.begin() + s.events_end, results);
    }
    // The end of a sequence of steps, from t on, that are measurements which commute with each other, or errors of results.
    uint32_t end_of_layer(uint32_t t) const {
        for (uint32_t end = t;; end++) {
            if (end == p.steps.size()) return end;
            const Step& s = p.steps[end];
            if (s.kind != Step::kMeasure && !only_results(s)) return end;
            for (uint32_t i = t; i < end && s.kind == Step::kMeasure; i++)
                if (p.steps[i].kind == Step::kMeasure && !commute(p.steps[i], s)) return end;
        }
    }
    // Choose the next measurement, bring it to step t, and keep the order of the others.
    void choose(uint32_t t) {
        std::pair<int, size_t> least{INT_MAX, 1};
        uint32_t best = t;
        for (uint32_t i = t; i < layer && least.second > 0; i++) {
            if (p.steps[i].kind != Step::kMeasure) continue;
            if (const auto cost = machine.cost(p[p.steps[i].operands], least); cost < least) least = cost, best = i;
        }
        Step& here = p.steps[t];
        for (uint32_t i = t + 1; i <= best; i++) {
            Step& other = p.steps[i];
            if (other.kind != Step::kMeasure) continue;
            std::swap(here, other);
            std::swap(here.events, other.events);  // these stay
            std::swap(here.events_end, other.events_end);
            if (other.record != kNone) p.done[other.record] = std::max(p.done[other.record], i);
        }
    }

    void at(uint32_t t) {
        step = t;
        if (p.steps[t].kind != Step::kMeasure || !machine.waits()) return;
        if (t >= layer) layer = end_of_layer(t);
        choose(t);
    }
    void rotation(uint32_t t) { rotated = t; }
    bool flip(double) { return false; }  // this and split() are for jumps
    std::array<double, 2> split(uint64_t, uint64_t) { return {0.5, 0.5}; }
    void grow(double alpha, Complex beta) {
        ops.push_back({Trace::Op::kGrow, rotated, 0, 0, alpha, beta});
        most_active = std::max(most_active, ++active);
    }
    void combine(uint64_t a, uint64_t b, double alpha, Complex beta) {
        ops.push_back({Trace::Op::kCombine, rotated, a, b, alpha, beta});
    }
    bool measure(uint64_t a, uint64_t b, int = -1) {
        ops.push_back({Trace::Op::kMeasure, step, a, b});
        outcomes.push_back({step, static_cast<int>(ops.size()) - 1, {}});
        active--;
        return false;
    }
    bool coin(uint32_t) {
        outcomes.push_back({step, -1, {}});
        return false;
    }
    template <uint32_t W>
    void outcome(const Frame<W>& frame, uint32_t p, const std::vector<uint32_t>& waiting) {
        const uint32_t rows = 2 * this->p.qubits;
        for (uint32_t r : frame.flipped_by_x(p)) outcomes.back().flips.push_back(r < rows ? r : rows + waiting[r - rows - 1]);
    }
};

// The shot without noise: with the measurements where the circuit has them or, if this takes fewer active qubits, deferred.
std::unique_ptr<Recorder> reference_shot(Program program, std::optional<bool> defer) {
    const auto count = [&](const Program& p, auto... kinds) -> uint64_t {
        return std::ranges::count_if(p.steps, [&](const Step& s) { return ((s.kind == kinds) || ...) && s.quarters < 0; });
    };
    const bool leaks = count(program, Step::kJump, Step::kInteract) > 0;
    if (defer == true) {
        if (leaks) throw std::invalid_argument("defer: measurements cannot be deferred in a circuit with leakage");
        program = deferred(program);
    }
    auto shot = std::make_unique<Recorder>(std::move(program));
    std::exception_ptr refused = shot->run();
    const uint64_t measurements = count(shot->p, Step::kMeasure), rotations = count(shot->p, Step::kRotate);
    const bool quick = measurements <= 800 && measurements * measurements * rotations <= 200'000'000;  // a second or two at most
    if (!defer && !leaks && quick && (refused || shot->most_active > kFew)) {
        Program other = deferred(shot->p);
        if (!refused) other.max_active = shot->most_active - 1;
        auto later = std::make_unique<Recorder>(std::move(other));
        if (!later->run()) shot = std::move(later), refused = nullptr;
    }
    if (refused) std::rethrow_exception(refused);
    return shot;
}

// Fills in p.selection.
void select(Program& p, const NearCliffordSampler::Options& options) {
    std::vector<uint32_t> last(p.first_result + p.result_bits.size());  // per row bit: the last step that can change it
    for (size_t m = 0; m < p.result_bits.size(); m++)
        for (uint32_t bit : p.result_bits[m]) last[bit] = std::max(last[bit], p.done[m]);
    for (uint32_t m : options.postselect_records) {
        if (m >= p.result_bits.size()) throw std::invalid_argument("postselect_records: there is no such result");
        p.selection.emplace_back(last[p.first_result + m], p.first_result + m);
    }
    for (uint32_t d : options.postselect_detectors) {
        if (d >= p.detectors) throw std::invalid_argument("postselect_detectors: there is no such detector");
        p.selection.emplace_back(last[d], d);
    }
    std::ranges::sort(p.selection);
}

// Fills in Stage::certain. All checks of a perfect factory of magic states are of this kind.
void find_certain(Trace& trace) {
    if (trace.most_active > 12) return;  // this takes time and memory for the state vector, and a Memo is nearly as good
    Phi phi;
    uint32_t start = 0;
    bool certain = true;
    for (uint32_t i = 0; i < trace.stages.size(); i++) {
        for (uint32_t k = trace.stages[i].first; k < trace.stages[i].last && certain; k++) {
            const Trace::Op& op = trace.ops[k];
            if (op.kind == Trace::Op::kGrow) phi.grow(op.alpha, op.beta);
            if (op.kind == Trace::Op::kCombine) phi.combine(op.a, op.b, op.alpha, op.beta);
            if (op.kind != Trace::Op::kMeasure) continue;
            const auto w = phi.split(op.a, op.b);
            certain = w[1] < kImpossible * w[0];
            if (certain) phi.project(op.a, op.b, false, w[0]);
        }
        if (!trace.stages[i].empty) continue;
        if (certain) trace.stages[start].certain = i + 1;
        start = i + 1;
        certain = true;
        phi.reset();
    }
}

// `run` has found the operations on phi; one backward pass finds what each event and each outcome flips. Row bits below
// `outputs` are the output bits. Fills in table.columns, and numbers the coins of the program.
Trace compile_trace(Recorder& run, uint32_t outputs, FaultTable& table) {
    Trace trace;
    Program& p = run.p;
    // What an X or a Z error on each qubit, or a flip of each result, flips from here on. An error before a rotation
    // about P that anticommutes with P is the same error after the opposite rotation: it flips the sign, row bit
    // outputs + (step of the rotation).
    std::vector<BitSet> x(p.qubits), z(p.qubits), rec = p.result_bits, columns(p.events.size()), base(p.groups + size_t{1});
    std::vector<BitSet> effects(run.outcomes.size());
    const auto effect = [&](std::span<const Factor> product) {
        BitSet sum;
        for (const Factor& f : product) {
            if (f.pauli == 'R') flip(sum, rec[f.qubit]);
            else {
                if (f.pauli != 'Z') flip(sum, x[f.qubit]);
                if (f.pauli != 'X') flip(sum, z[f.qubit]);
            }
        }
        return sum;
    };
    // Errors that anticommute with the product now flip `set` as well.
    const auto anticommuting = [&](std::span<const Factor> product, const BitSet& set) {
        for (const Factor& f : product) {
            if (f.pauli != 'X') flip(x[f.qubit], set);
            if (f.pauli != 'Z') flip(z[f.qubit], set);
        }
    };
    std::vector<uint32_t> op_of(p.steps.size(), kNone);  // the rotation that a step has become, if it does anything
    for (uint32_t i = 0; i < run.ops.size(); i++)
        if (run.ops[i].kind != Trace::Op::kMeasure) op_of[run.ops[i].step] = i;
    int outcome = static_cast<int>(run.outcomes.size()) - 1;
    for (uint32_t t = static_cast<uint32_t>(p.steps.size()); t-- > 0;) {
        const Step& s = p.steps[t];
        const std::span<const Factor> on = p[s.operands];
        switch (s.kind) {
            case Step::kGate: {
                const scaler_gate& g = scaler_gates[s.gate];
                std::array<BitSet*, 4> after{&x[on[0].qubit], &z[on[0].qubit], &x[on.back().qubit], &z[on.back().qubit]};
                std::array<BitSet, 4> before;
                for (int i = 0; i < 2 * g.qubits; i++)
                    for (int j = 0; j < 2 * g.qubits; j++)
                        if (g.image[i] >> j & 1) flip(before[i], *after[j]);
                for (int i = 0; i < 2 * g.qubits; i++) after[i]->swap(before[i]);
                break;
            }
            case Step::kFeedback: flip(rec[s.record], effect(on)); break;
            case Step::kRotate:
                if (s.quarters >= 0) {
                    // An error P that anticommutes with the product Q becomes PQ, up to its phase.
                    if (s.quarters % 2) anticommuting(on, effect(on));
                } else if (op_of[t] != kNone) {
                    anticommuting(on, {outputs + t});
                }
                break;
            case Step::kMeasure: {
                if (on.size() == 1) {  // see the end of Machine::project
                    const uint32_t q = on[0].qubit;
                    if (s.reset) x[q].clear(), z[q].clear();
                    else if (on[0].pauli == 'X') x[q].clear();
                    else if (on[0].pauli == 'Z') z[q].clear();
                    else z[q] = x[q];
                }
                const BitSet result = s.record == kNone ? BitSet{} : rec[s.record];
                if (outcome >= 0 && run.outcomes[outcome].step == t) {
                    effects[outcome] = result;
                    for (uint32_t r : run.outcomes[outcome].flips)  // for X_q and Z_q: the error that flips just this one
                        if (r < 2 * p.qubits) flip(effects[outcome], r < p.qubits ? z[r] : x[r - p.qubits]);
                        else if (op_of[r - 2 * p.qubits] != kNone) flip(effects[outcome], {outputs + r - 2 * p.qubits});
                    outcome--;
                }
                anticommuting(on, result);
                break;
            }
            case Step::kNoise:
                for (uint32_t e = s.events; e < s.events_end; e++) columns[e] = effect(p[p.faults[e]]);
                if (s.group) base[s.group] = effect(p[s.base]);
                break;
            default: break;  // only for leaked qubits, or a constant
        }
    }
    for (size_t e = 0; e < columns.size(); e++) flip(columns[e], base[p.events[e].group]);

    // Keep only the signs that something flips, in the order of the operations.
    std::vector<uint32_t> new_bit(p.steps.size(), kNone);
    const auto for_signs = [&](const auto& f) {
        for (std::vector<BitSet>* sets : {&columns, &effects})
            for (BitSet& set : *sets)
                for (uint32_t& bit : set)
                    if (bit >= outputs) f(bit);
    };
    for_signs([&](uint32_t& bit) { new_bit[bit - outputs] = 0; });
    uint32_t bits = outputs;
    for (Trace::Op& op : run.ops)
        if (op.kind != Trace::Op::kMeasure && new_bit[op.step] == 0) op.sign = new_bit[op.step] = bits++;
    for_signs([&](uint32_t& bit) { bit = new_bit[bit - outputs]; });
    for (std::vector<BitSet>* sets : {&columns, &effects})
        for (BitSet& set : *sets) std::ranges::sort(set);
    table.detectors = 64 * ((bits + 63) / 64);
    for (const BitSet& c : columns) {
        table.columns.bits.insert(table.columns.bits.end(), c.begin(), c.end());
        table.columns.start.push_back(table.columns.bits.size());
    }

    // A stage ends with a measurement, or because the signs of its rotations have to fit into 32 bits of one word.
    Trace::Stage stage;
    uint32_t active = 0;
    for (uint32_t i = 0; i < run.ops.size(); i++) {
        active += run.ops[i].kind == Trace::Op::kGrow;
        if (const uint32_t bit = run.ops[i].sign; bit != kNone) {
            if (stage.mask && (bit / 64 != stage.word || bit % 64 - stage.shift == 32)) {
                stage.last = i;
                trace.stages.push_back(stage);
                stage = {i};
            }
            if (!stage.mask) stage.word = bit / 64, stage.shift = bit % 64;
            stage.mask = stage.mask << 1 | 1;
        }
        if (run.ops[i].kind == Trace::Op::kMeasure) {
            stage.last = i + 1;
            stage.empty = --active == 0;
            trace.stages.push_back(stage);
            stage = {i + 1};
        }
    }

    // What the outcomes flip. Number the coins that flip anything first.
    std::vector<uint32_t> coins, last_stage(bits);  // per row bit: 1 + the last stage that can flip it, or 0
    uint32_t at = 0;
    for (size_t i = 0; i < effects.size(); i++) {
        const int op = run.outcomes[i].op;
        if (op >= 0) {
            while (trace.stages[at].last != static_cast<uint32_t>(op) + 1) at++;
            Trace::Stage& measurement = trace.stages[at];
            measurement.flips = static_cast<uint32_t>(trace.flips.size());
            for (uint32_t bit : effects[i]) {
                last_stage[bit] = at + 1;
                if (trace.flips.size() == measurement.flips || trace.flips.back().first != bit / 64) trace.flips.emplace_back(bit / 64, 0);
                trace.flips.back().second |= uint64_t{1} << (bit % 64);
            }
            measurement.flips_end = static_cast<uint32_t>(trace.flips.size());
        } else if (!effects[i].empty()) {
            coins.push_back(static_cast<uint32_t>(i));
        }
    }
    trace.coins = static_cast<uint32_t>(coins.size());
    uint32_t next = trace.coins;
    for (Step& s : p.steps) s.coin = next++;
    for (uint32_t c = 0; c < trace.coins; c++) {
        p.steps[run.outcomes[coins[c]].step].coin = c;
        if (c % 4 == 0) trace.coin_start.push_back(static_cast<uint32_t>(trace.coin_flips.size()));
        for (uint32_t bit : effects[coins[c]]) {
            auto flips = std::find_if(trace.coin_flips.begin() + trace.coin_start.back(), trace.coin_flips.end(),
                                      [&](const Trace::Coins& f) { return f.word == bit / 64; });
            if (flips == trace.coin_flips.end()) flips = trace.coin_flips.insert(flips, {bit / 64});
            for (uint32_t v = 0; v < 16; v++)
                if (v >> (c % 4) & 1) flips->add[v] ^= uint64_t{1} << (bit % 64);
        }
    }
    trace.coin_start.push_back(static_cast<uint32_t>(trace.coin_flips.size()));

    // The selected bits, in the order in which they become final.
    std::vector<std::pair<uint32_t, uint32_t>> selected;  // (last_stage, bit)
    for (const auto& [step, bit] : p.selection) selected.emplace_back(last_stage[bit], bit);
    std::ranges::sort(selected);
    for (const auto& [stage_, bit] : selected) trace.selected.emplace_back(bit / 64, uint64_t{1} << (bit % 64));
    uint32_t final = 0;
    const auto until = [&](uint32_t number) {
        while (final < selected.size() && selected[final].first == number) final++;
        return final;
    };
    trace.selected_now = until(0);
    for (uint32_t i = 0; i < trace.stages.size(); i++) {
        trace.stages[i].check = final;
        trace.stages[i].check_end = until(i + 1);
    }
    trace.ops = std::move(run.ops);
    trace.most_active = run.most_active;
    find_certain(trace);
    return trace;
}

// What happened to phi in earlier shots. The state after a stage is a function of the state before it, of the signs of
// its rotations and of its outcome. So every state gets a number, and a shot that meets only known states and signs needs
// no state vector. When no qubit is active, the history does not matter any more, and the state gets the number of the stage.
//
// If there is no room for a state and its signs, then the number of the next state belongs to a slot that has always been
// free. So there is no entry with this number, and all that follows is unknown, too.
class Memo {
  public:
    static constexpr uint32_t kStart = 1;
    std::vector<uint8_t> outcomes;  // of the stages of this shot

    void start(size_t stages) {
        outcomes.resize(stages);
        if (2 * used_ < table_.size() || table_.size() == kLargest) return;
        table_.assign(2 * table_.size(), {});  // forgets everything
        used_ = 0;
    }
    // The slot of a state and the signs that follow it: known, or free for them.
    uint32_t find(uint32_t state, uint64_t signs) const {
        const uint64_t key = uint64_t{state} << 32 | signs;
        size_t slot = key * kGolden >> 32 & (table_.size() - 1);
        while (table_[slot].key != key && table_[slot].key != 0) slot = (slot + 1) & (table_.size() - 1);
        return static_cast<uint32_t>(slot);
    }
    bool known(uint32_t slot) const { return table_[slot].key != 0; }
    double minus(uint32_t slot) const { return table_[slot].minus; }  // the probability of the outcome -1
    static uint32_t after(uint32_t slot, bool outcome) { return 2 + 2 * slot + outcome; }
    static uint32_t empty(uint32_t stage) { return ~stage; }
    void learn(uint32_t slot, uint32_t state, uint64_t signs, double minus) {
        if (4 * used_ > 3 * table_.size()) return;
        table_[slot] = {uint64_t{state} << 32 | signs, minus};
        used_++;
    }

  private:
    static constexpr size_t kLargest = size_t{1} << 17;
    struct Entry {
        uint64_t key = 0;
        double minus = 0;
    };
    std::vector<Entry> table_ = std::vector<Entry>(256);
    size_t used_ = 0;
};

// Completes a row that holds the constant part and what the events flip. Returns false if the shot is abandoned.
template <class Choices>
bool play(const Trace& trace, Core<Choices>& core, uint64_t* row, Memo* memo) {
    const auto rejected = [&](uint32_t first, uint32_t last) {
        for (uint32_t i = first; i < last; i++)
            if (row[trace.selected[i].first] & trace.selected[i].second) return true;
        return false;
    };
    for (uint32_t c = 0; c < trace.coins; c += 64) {
        uint64_t values = core.coins(c, std::min(64u, trace.coins - c));
        for (uint32_t i = c / 4; i < std::min((trace.coins + 3) / 4, c / 4 + 16); i++, values >>= 4)
            for (uint32_t k = trace.coin_start[i]; k < trace.coin_start[i + 1]; k++)
                row[trace.coin_flips[k].word] ^= trace.coin_flips[k].add[values & 15];
    }
    if (rejected(0, trace.selected_now)) return false;

    // Apply a stage to phi. Returns its outcome, which is `wanted` unless that is negative.
    const auto apply = [&](const Trace::Stage& s, int wanted) {
        for (uint32_t k = s.first; k < s.last; k++) {
            const Trace::Op& op = trace.ops[k];
            if (op.kind == Trace::Op::kMeasure) return core.measure(op.a, op.b, wanted);
            const bool minus = op.sign != kNone && row[op.sign / 64] >> (op.sign % 64) & 1;
            const Complex beta = minus ? -op.beta : op.beta;
            if (op.kind == Trace::Op::kGrow) core.grow(op.alpha, beta);
            else core.combine(op.a, op.b, op.alpha, beta);
        }
        core.minus = 0;
        return false;
    };
    if (memo) memo->start(trace.stages.size());
    uint32_t state = Memo::kStart, slot = 0;
    uint32_t empty = 0, reached = 0;  // no qubit is active before stage `empty`; phi is the state before stage `reached`
    const auto signs_of = [&](const Trace::Stage& s) -> uint64_t { return row[s.word] >> s.shift & s.mask; };
    for (uint32_t i = 0; i < trace.stages.size(); i++) {
        const Trace::Stage& s = trace.stages[i];
        if (s.certain && std::all_of(&s, &trace.stages[s.certain - 1] + 1, [&](const Trace::Stage& t) { return signs_of(t) == 0; })) {
            if (rejected(s.check, trace.stages[s.certain - 1].check_end)) return false;
            empty = s.certain;
            i = empty - 1;
            state = Memo::empty(i);
            continue;
        }
        const uint64_t signs = signs_of(s);
        if (memo) slot = memo->find(state, signs);
        core.at(trace.ops[s.last - 1].step);
        bool outcome;
        if (memo && memo->known(slot)) {
            outcome = core.flip(memo->minus(slot));
        } else {
            if (reached <= empty) {
                core.reset();
                reached = empty;
            }
            for (; memo && reached < i; reached++) apply(trace.stages[reached], memo->outcomes[reached]);
            outcome = apply(s, -1);
            reached++;
            if (memo) memo->learn(slot, state, signs, core.minus);
        }
        if (memo) memo->outcomes[i] = outcome;
        state = Memo::after(slot, outcome);
        if (s.empty) {
            state = Memo::empty(i);
            empty = i + 1;
        }
        if (outcome)
            for (uint32_t k = s.flips; k < s.flips_end; k++) row[trace.flips[k].first] ^= trace.flips[k].second;
        if (rejected(s.check, s.check_end)) return false;
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------

struct NearCliffordSampler::Impl {
    Program program;
    std::vector<uint8_t> jumps;  // per event: whether it is a jump to another level
    std::optional<Trace> trace;  // unless a qubit can jump without an event
    std::optional<EventSampler> events, tilted_events;  // draw the events, and give a row what they flip in the trace
    Alias count;                                        // of the events of a shot
    std::vector<uint64_t> outputs, abandoned;           // rows: the bits that are not signs; the row of an abandoned shot

    struct Worker {
        explicit Worker(const Impl& impl) : last_shot(impl.program.groups + size_t{1}) {
            if (impl.program.qubits <= 64) machine.emplace<1>(impl.program);
            else if (impl.program.qubits <= 128) machine.emplace<2>(impl.program);
            else machine.emplace<3>(impl.program);
        }

        Core<Draw> core;
        std::variant<std::monostate, Machine<Core<Draw>, 1>, Machine<Core<Draw>, 2>, Machine<Core<Draw>>> machine;
        Memo memo;
        std::vector<uint32_t> list;
        std::vector<uint64_t> last_shot;  // per group of events
        uint64_t shot = 0;
        std::vector<uint32_t> count, event;  // for a chunk
        std::vector<uint64_t> rows;
    };

    // Only the first event of each group counts. Puts those that count into the order of the circuit.
    void order(std::span<const uint32_t> events_drawn, Worker& w) const {
        w.shot++;
        w.list.clear();
        for (uint32_t e : events_drawn) {
            const uint32_t g = program.events[e].group;
            if (g && std::exchange(w.last_shot[g], w.shot) == w.shot) continue;
            w.list.push_back(e);
        }
        std::ranges::sort(w.list);
    }

    // Completes a row that holds what the events flip in the trace.
    void finish(std::span<const uint32_t> events_drawn, uint64_t seed, bool general, Worker& w, uint64_t* row) const {
        const uint32_t words = static_cast<uint32_t>(outputs.size());
        w.core.start(seed);
        bool kept;
        if (trace && !general && std::ranges::none_of(events_drawn, [&](uint32_t e) { return jumps[e]; })) {
            kept = play(*trace, w.core, row, &w.memo);
        } else {
            std::fill_n(row, words, 0);
            order(events_drawn, w);
            w.core.reset();
            kept = std::visit(
                [&](auto& machine) {
                    if constexpr (requires { machine.run(w.list, w.core, row); }) return machine.run(w.list, w.core, row);
                    else return false;
                },
                w.machine);
        }
        for (uint32_t i = 0; i < words; i++) row[i] = kept ? row[i] & outputs[i] : abandoned[i];
    }

    // Shots in which some measurements are forced.
    template <uint32_t W>
    struct Forced {
        explicit Forced(const Impl& impl)
            : worker(impl), machine(impl.program), row(impl.outputs.size()), errors(impl.program.result_bits.size()) {}
        Worker worker;  // only puts the events in order
        Machine<Core<Force>, W> machine;
        Core<Force> core;
        std::vector<uint64_t> row;
        std::vector<uint8_t> errors;  // per result: whether it is reported wrong
    };

    // out[i]: the probability that the row bits `bits` are those of number i in `values`, if shot i has the events begin[i] .. begin[i + 1] - 1.
    template <uint32_t W>
    void chance(const std::vector<uint64_t>& begin, std::span<const uint32_t> events_drawn, std::span<const uint64_t> seeds,
                std::span<const uint32_t> bits, std::span<const uint8_t> values, std::vector<double>& out, unsigned threads) const {
        const Demands demands(program, bits);
        parallel_for(
            out.size(), threads, [&] { return Forced<W>(*this); },
            [&](Forced<W>& f, uint64_t i) {
                order(events_drawn.subspan(begin[i], begin[i + 1] - begin[i]), f.worker);
                const std::vector<uint32_t>& list = f.worker.list;
                std::ranges::fill(f.errors, uint8_t{0});
                for (uint32_t e : list) report(program.faults[e], f.errors);
                for (const Step& s : program.steps)
                    if (s.group && s.base.count && std::ranges::none_of(list, [&](uint32_t e) { return program.events[e].group == s.group; }))
                        report(s.base, f.errors);
                const uint8_t* value = values.data() + i * bits.size();
                for (const std::vector<uint32_t>& of : demands.empty)
                    if (parity(of, value)) return;
                f.core.goal.assign(demands.sums.size(), 0);
                for (size_t k = 0; k < demands.sums.size(); k++)
                    f.core.goal[k] = parity(demands.sums[k].of, value) != parity(demands.sums[k].results, f.errors.data());
                std::ranges::fill(f.row, uint64_t{0});
                f.core.reset();
                f.core.start(seeds[i], demands);
                if (f.machine.run(list, f.core, f.row.data())) out[i] = f.core.probability;
            });
    }
    void report(Slice fault, std::vector<uint8_t>& errors) const {
        for (const Factor& f : program[fault])
            if (f.pauli == 'R') errors[f.qubit] ^= 1;
    }
    static bool parity(const std::vector<uint32_t>& places, const uint8_t* bits) {
        bool sum = false;
        for (uint32_t i : places) sum ^= bits[i] & 1;
        return sum;
    }
};

NearCliffordSampler::~NearCliffordSampler() = default;

NearCliffordSampler::NearCliffordSampler(std::string_view text, const Options& options) {
    std::vector<Instruction> circuit = parse_circuit(text);
    const CircuitCounts n = count(circuit);
    if (n.detectors + n.observables + n.measurements > UINT32_MAX / 2) throw std::length_error("the circuit is too long");
    records_ = static_cast<uint32_t>(n.measurements);
    detectors_ = static_cast<uint32_t>(n.detectors);
    observables_ = static_cast<uint32_t>(n.observables);
    layout_ = Layout(detectors_, observables_);

    auto impl = std::make_unique<Impl>();
    Program& p = impl->program;
    const uint32_t outputs = record_offset() + records_;
    FaultTable table;
    {
        const std::unique_ptr<Recorder> reference =
            reference_shot(Builder(std::move(circuit), n, options, 8 * layout_.det_bytes, record_offset()).take(), options.defer);
        // Shots that take long make small chunks, so that several threads can share them.
        for (uint32_t k = 8; k <= reference->most_active && chunk_ > 16; k++) chunk_ /= 2;
        select(reference->p, options);
        bool jumps = false;  // can a qubit leave its level without an event?
        for (uint32_t t = 0; t < reference->p.steps.size(); t++) jumps |= reference->p.steps[t].kind == Step::kJump && reference->p.busy[t] == t;
        if (!jumps) {
            impl->trace = compile_trace(*reference, outputs, table);
            for (uint32_t bit = 0; bit < outputs; bit++)
                if (reference->row[bit / 64] >> (bit % 64) & 1) table.constant.push_back(bit);
        }
        p = std::move(reference->p);
    }
    if (!impl->trace) {
        table.detectors = outputs;
        table.columns.start.resize(p.events.size() + 1);
        for (uint32_t t = 0; t < p.steps.size(); t++) p.steps[t].coin = t;
    }
    for (const Event& e : p.events) {
        table.rate.push_back(e.rate);
        table.group.push_back(e.group);
        impl->jumps.push_back(p.steps[e.place].kind == Step::kJump);
    }
    table.groups = p.groups;
    impl->events.emplace(table);
    if (!options.draw_rate.empty()) impl->tilted_events.emplace(table, options.draw_rate);
    total_rate_ = impl->events->total_rate();
    total_draw_rate_ = impl->tilted_events ? impl->tilted_events->total_draw_rate() : total_rate_;
    impl->count = poisson_table(total_rate_);

    layout_.words = impl->events->layout().words;
    impl->outputs.resize(layout_.words);
    impl->abandoned.resize(layout_.words);
    for (uint32_t bit = 0; bit < outputs; bit++) impl->outputs[bit / 64] |= uint64_t{1} << (bit % 64);
    for (const auto& [step, bit] : p.selection) impl->abandoned[bit / 64] |= uint64_t{1} << (bit % 64);
    impl_ = std::move(impl);
}

const std::vector<NearCliffordSampler::Event>& NearCliffordSampler::events() const { return impl_->program.events; }
int NearCliffordSampler::active_qubits() const { return impl_->trace ? static_cast<int>(impl_->trace->most_active) : -1; }
bool NearCliffordSampler::uneven_jumps() const {
    const Program& p = impl_->program;
    return std::any_of(p.steps.begin(), p.steps.end(),
                       [&](const Step& s) { return s.kind == Step::kJump && p.transitions[s.data].uneven(); });
}

std::string NearCliffordSampler::describe(uint32_t event) const {
    const Program& p = impl_->program;
    if (event >= p.events.size()) throw std::invalid_argument("there is no such event");
    if (impl_->jumps[event]) return "jump " + std::to_string(p.name[p[p.steps[p.events[event].place].operands][0].qubit]);
    std::map<uint32_t, int> paulis;  // by the number of the qubit in the circuit
    std::string text;
    for (const Factor& f : p[p.faults[event]])
        if (f.pauli == 'R') text += "*rec[" + std::to_string(f.qubit) + "]";
        else paulis[p.name[f.qubit]] ^= f.pauli == 'X' ? 1 : f.pauli == 'Z' ? 2 : 3;
    std::string errors;
    for (const auto& [q, pauli] : paulis)
        if (pauli) errors += "*" + std::string(1, "IXZY"[pauli]) + std::to_string(q);
    text = errors + text;
    return text.empty() ? "nothing" : text.substr(1);
}

NearCliffordSampler::Paths NearCliffordSampler::paths() const {
    const Program& p = impl_->program;
    Paths out;
    for (uint32_t t = 0; t < p.steps.size(); t++) {
        const Step& s = p.steps[t];
        if (s.kind == Step::kHerald || s.kind == Step::kJump || s.kind == Step::kInteract)
            throw std::invalid_argument("line " + std::to_string(s.line) + ": errors have no fixed paths through a circuit with leakage");
        if (s.kind != Step::kRotate || s.quarters >= 0) continue;
        out.place.push_back(t);
        out.angle.push_back(std::atan2(-s.beta, s.alpha) * 2 / std::numbers::pi);
    }
    // Backwards: the columns of X and of Z on every qubit, and those of the flips of all results, if they happen now.
    const uint32_t first = record_offset();
    const size_t words = (first + out.angle.size() + 63) / 64;
    using Column = std::vector<uint64_t>;
    const Column none(words, 0);
    std::vector<Column> x(p.qubits, none), z(p.qubits, none), result(records_, none), columns(p.events.size() + out.angle.size(), none);
    const auto add = [](Column& to, const Column& from) {
        for (size_t w = 0; w < to.size(); w++) to[w] ^= from[w];
    };
    for (uint32_t r = 0; r < records_; r++)
        for (uint32_t bit : p.result_bits[r])
            if (bit < first) result[r][bit / 64] ^= uint64_t{1} << (bit % 64);
    const auto of = [&](std::span<const Factor> error) {
        Column sum = none;
        for (const Factor& f : error) {
            if (f.pauli == 'R') add(sum, result[f.qubit]);
            if (f.pauli == 'X' || f.pauli == 'Y') add(sum, x[f.qubit]);
            if (f.pauli == 'Z' || f.pauli == 'Y') add(sum, z[f.qubit]);
        }
        return sum;
    };
    const auto add_to_clashing = [&](std::span<const Factor> product, const Column& more) {  // to all errors that anticommute with it
        for (const Factor& f : product) {
            if (f.pauli != 'X') add(x[f.qubit], more);
            if (f.pauli != 'Z') add(z[f.qubit], more);
        }
    };
    size_t rotation = out.angle.size();
    for (uint32_t t = static_cast<uint32_t>(p.steps.size()); t-- > 0;) {
        const Step& s = p.steps[t];
        const auto on = p[s.operands];
        switch (s.kind) {
            case Step::kGate: {
                const scaler_gate& g = scaler_gates[s.gate];
                std::array<Column, 4> before;
                const auto generator = [&](size_t i) -> Column& { return (i % 2 ? z : x)[on[i / 2].qubit]; };
                for (size_t i = 0; i < 2u * g.qubits; i++) {
                    before[i] = none;
                    for (size_t j = 0; j < 2u * g.qubits; j++)
                        if (g.image[i] >> j & 1) add(before[i], generator(j));
                }
                for (size_t i = 0; i < 2u * g.qubits; i++) generator(i) = std::move(before[i]);
                break;
            }
            case Step::kFeedback: add(result[s.record], of(on)); break;
            case Step::kRotate: {
                Column more = of(on);
                if (s.quarters < 0) {
                    columns[p.events.size() + --rotation] = more;
                    more = none;
                    more[(first + rotation) / 64] = uint64_t{1} << ((first + rotation) % 64);
                } else if (s.quarters % 2 == 0) {
                    break;
                }
                add_to_clashing(on, more);
                break;
            }
            case Step::kMeasure:
                if (s.reset) x[on[0].qubit] = z[on[0].qubit] = none;
                if (s.record != kNone) add_to_clashing(on, Column(result[s.record]));
                break;
            case Step::kNoise:
                for (uint32_t e = s.events; e < s.events_end; e++) columns[e] = of(p[p.faults[e]]);
                break;
            default: break;
        }
    }
    for (const Column& c : columns) {
        for (size_t w = 0; w < words; w++)
            for (uint64_t rest = c[w]; rest; rest &= rest - 1) out.bits.push_back(static_cast<uint32_t>(64 * w + static_cast<size_t>(std::countr_zero(rest))));
        out.start.push_back(out.bits.size());
    }
    return out;
}

void NearCliffordSampler::bytes(uint64_t seed, uint64_t first, uint64_t shots, uint8_t* rec, uint8_t* det, uint8_t* obs,
                                unsigned threads) const {
    if (first % chunk_) throw std::invalid_argument("the first shot must be a multiple of chunk_shots");
    const Impl& impl = *impl_;
    const uint64_t words = layout_.words, d = layout_.det_bytes, o = layout_.obs_bytes, r = (records_ + 7) / 8;
    parallel_for(
        (shots + chunk_ - 1) / chunk_, threads, [&] { return Impl::Worker(impl); },
        [&](Impl::Worker& w, uint64_t i) {
            const uint64_t begin = i * chunk_, n = std::min(chunk_, shots - begin), chunk = (first + begin) / chunk_;
            uint64_t counts[4], others[4];
            seed_state(seed, Stream::kNearClifford, 2 * chunk, counts);
            seed_state(seed, Stream::kNearClifford, 2 * chunk + 1, others);
            w.count.resize(n);
            scaler_draw(counts, impl.count.slots.data(), w.count.data(), impl.count.shift, impl.count.lo, n);
            uint64_t total = 0;
            for (uint32_t c : w.count) total += c;
            w.event.resize(total);
            w.rows.resize(n * words);
            impl.events->sample(others[0], w.count, w.event.data(), nullptr, w.rows.data(), 1);
            const uint32_t* event = w.event.data();
            for (uint64_t k = 0; k < n; event += w.count[k++]) {
                uint64_t* row = &w.rows[k * words];
                impl.finish({event, w.count[k]}, mix(others[1] + k * kGolden), false, w, row);
                const uint8_t* from = reinterpret_cast<const uint8_t*>(row);
                std::copy_n(from, d, det + (begin + k) * d);
                std::copy_n(from + d, o, obs + (begin + k) * o);
                std::copy_n(from + d + o, r, rec + (begin + k) * r);
            }
        });
}

std::vector<uint64_t> NearCliffordSampler::shot_seeds(uint64_t seed, uint64_t first, uint64_t shots) {
    uint64_t st[4];
    seed_state(seed, Stream::kNearCliffordEvents, 0, st);
    std::vector<uint64_t> seeds(shots);
    for (uint64_t i = 0; i < shots; i++) seeds[i] = mix(st[0] + (first + i) * kGolden);
    return seeds;
}

void NearCliffordSampler::sample_events(uint64_t seed, std::span<const uint32_t> counts, uint32_t* events, double* log_ratio,
                                        uint64_t* rows, unsigned threads) const {
    const EventSampler& sampler = impl_->tilted_events ? *impl_->tilted_events : *impl_->events;
    sampler.sample(seed, counts, events, log_ratio, nullptr, threads);
    uint64_t total = 0;
    for (uint32_t c : counts) total += c;
    render(counts, {events, total}, shot_seeds(seed, 0, counts.size()), rows, threads);
}

void NearCliffordSampler::render(std::span<const uint32_t> counts, std::span<const uint32_t> events,
                                 std::span<const uint64_t> seeds, uint64_t* rows, unsigned threads, bool general) const {
    const uint64_t shots = counts.size(), words = layout_.words;
    if (seeds.size() != shots) throw std::invalid_argument("one seed per shot is needed");
    impl_->events->render(0, counts, events, rows, threads);  // checks counts and events, too
    for (uint32_t e : events)
        if (e >= impl_->jumps.size()) throw std::invalid_argument("event out of range");
    std::vector<uint64_t> begin((shots + chunk_ - 1) / chunk_ + 1, 0);  // the first event of each chunk
    for (uint64_t i = 0; i < shots; i++) begin[i / chunk_ + 1] += counts[i];
    for (size_t i = 1; i < begin.size(); i++) begin[i] += begin[i - 1];
    parallel_for(
        begin.size() - 1, threads, [&] { return Impl::Worker(*impl_); },
        [&](Impl::Worker& w, uint64_t c) {
            const uint32_t* event = events.data() + begin[c];
            for (uint64_t i = c * chunk_; i < std::min(shots, (c + 1) * chunk_); event += counts[i++])
                impl_->finish({event, counts[i]}, seeds[i], general, w, rows + i * words);
        });
}

std::vector<double> NearCliffordSampler::chance(std::span<const uint32_t> counts, std::span<const uint32_t> events, std::span<const uint64_t> seeds,
                                                std::span<const uint32_t> bits, std::span<const uint8_t> values, unsigned threads) const {
    const Impl& impl = *impl_;
    const Program& p = impl.program;
    const uint64_t shots = counts.size();
    if (!impl.trace) throw std::invalid_argument("chance: a qubit can leave its level without an event");
    if (seeds.size() != shots || values.size() != shots * bits.size()) throw std::invalid_argument("one seed and one value of every bit per shot are needed");
    std::vector<uint64_t> begin(shots + 1, 0);  // the first event of each shot
    for (uint64_t i = 0; i < shots; i++) begin[i + 1] = begin[i] + counts[i];
    if (begin[shots] != events.size()) throw std::invalid_argument("the counts do not add up to the number of events");
    for (uint32_t e : events)
        if (e >= impl.jumps.size() || impl.jumps[e]) throw std::invalid_argument("event out of range, or a jump to another level");
    for (uint32_t bit : bits)
        if (bit >= record_offset() + records_) throw std::invalid_argument("bit out of range");
    std::vector<double> out(shots);
    if (p.qubits <= 64) impl.chance<1>(begin, events, seeds, bits, values, out, threads);
    else if (p.qubits <= 128) impl.chance<2>(begin, events, seeds, bits, values, out, threads);
    else impl.chance<0>(begin, events, seeds, bits, values, out, threads);
    return out;
}

NearCliffordSampler::Law NearCliffordSampler::law(std::span<const uint32_t> events, bool general, uint64_t limit) const {
    const Impl& impl = *impl_;
    const uint32_t count = static_cast<uint32_t>(events.size()), words = layout_.words;
    std::vector<uint64_t> start(words);
    impl.events->render(0, {&count, 1}, events, start.data(), 1);
    for (uint32_t e : events) {
        if (e >= impl.jumps.size()) throw std::invalid_argument("event out of range");
        general |= impl.jumps[e] != 0;
    }
    if (!impl.trace) general = true;
    Impl::Worker order(impl);
    impl.order(events, order);
    Machine<Core<Enumerate>> machine(impl.program);
    Core<Enumerate> core;
    std::map<std::vector<uint64_t>, double> law;
    uint64_t courses = 0;
    do {
        if (courses++ == limit) throw std::length_error("a shot with these events can take more than " + std::to_string(limit) + " courses");
        std::vector<uint64_t> row = general ? std::vector<uint64_t>(words) : start;
        core.reset();
        const bool kept = general ? machine.run(order.list, core, row.data()) : play(*impl.trace, core, row.data(), nullptr);
        for (uint32_t i = 0; i < words; i++) row[i] = kept ? row[i] & impl.outputs[i] : impl.abandoned[i];
        law[row] += core.probability();
    } while (core.next());
    Law out;
    for (const auto& [row, p] : law) {
        out.rows.insert(out.rows.end(), row.begin(), row.end());
        out.probability.push_back(p);
    }
    return out;
}

}  // namespace scaler
