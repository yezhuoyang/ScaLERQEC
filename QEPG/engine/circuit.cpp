#include "circuit.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <climits>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "scaler_gates.h"

namespace scaler {
namespace {

constexpr uint64_t kMaxNumber = uint64_t{1} << 24;  // Stim's limit for qubits, rec, sweep; also ours for observables
constexpr int kMaxDepth = 100;                      // of nested REPEAT blocks
constexpr int kAny = INT_MAX;

// What the targets of an instruction look like.
enum class Shape : uint8_t {
    kNone, kQubits, kQubitPairs, kClassicalPairs /* pairs, one side may be rec or sweep */, kMeasured /* may have '!' */,
    kMeasuredPairs, kQubitTriples, kProducts, kPaulis, kBits, kRecords, kRecordsOrPaulis,
};

struct Info {
    Op op;
    Shape shape;
    int min_args, max_args;
    bool probabilities;  // the arguments are probabilities, with sum at most 1
    char basis = 'Z';
    int gate = -1;
    std::string_view name{};  // Stim's canonical name
};

const std::unordered_map<std::string_view, Info>& infos() {
    static const std::unordered_map<std::string_view, Info> table = [] {
        std::unordered_map<std::string_view, Info> t{
            {"SPP", {Op::kPauliProductS, Shape::kProducts, 0, 0, false}},
            {"SPP_DAG", {Op::kPauliProductS, Shape::kProducts, 0, 0, false}},
            {"M", {Op::kMeasure, Shape::kMeasured, 0, 1, true, 'Z'}},
            {"MX", {Op::kMeasure, Shape::kMeasured, 0, 1, true, 'X'}},
            {"MY", {Op::kMeasure, Shape::kMeasured, 0, 1, true, 'Y'}},
            {"R", {Op::kReset, Shape::kQubits, 0, 0, false, 'Z'}},
            {"RX", {Op::kReset, Shape::kQubits, 0, 0, false, 'X'}},
            {"RY", {Op::kReset, Shape::kQubits, 0, 0, false, 'Y'}},
            {"MR", {Op::kMeasureReset, Shape::kMeasured, 0, 1, true, 'Z'}},
            {"MRX", {Op::kMeasureReset, Shape::kMeasured, 0, 1, true, 'X'}},
            {"MRY", {Op::kMeasureReset, Shape::kMeasured, 0, 1, true, 'Y'}},
            {"MXX", {Op::kMeasurePair, Shape::kMeasuredPairs, 0, 1, true, 'X'}},
            {"MYY", {Op::kMeasurePair, Shape::kMeasuredPairs, 0, 1, true, 'Y'}},
            {"MZZ", {Op::kMeasurePair, Shape::kMeasuredPairs, 0, 1, true, 'Z'}},
            {"MPP", {Op::kMeasureProduct, Shape::kProducts, 0, 1, true}},
            {"MPAD", {Op::kMeasurePad, Shape::kBits, 0, 1, true}},
            {"X_ERROR", {Op::kXError, Shape::kQubits, 1, 1, true}},
            {"Y_ERROR", {Op::kYError, Shape::kQubits, 1, 1, true}},
            {"Z_ERROR", {Op::kZError, Shape::kQubits, 1, 1, true}},
            {"DEPOLARIZE1", {Op::kDepolarize1, Shape::kQubits, 1, 1, true}},
            {"DEPOLARIZE2", {Op::kDepolarize2, Shape::kQubitPairs, 1, 1, true}},
            {"PAULI_CHANNEL_1", {Op::kPauliChannel1, Shape::kQubits, 3, 3, true}},
            {"PAULI_CHANNEL_2", {Op::kPauliChannel2, Shape::kQubitPairs, 15, 15, true}},
            {"E", {Op::kCorrelatedError, Shape::kPaulis, 1, 1, true}},
            {"ELSE_CORRELATED_ERROR", {Op::kElseCorrelatedError, Shape::kPaulis, 1, 1, true}},
            {"HERALDED_ERASE", {Op::kHeraldedErase, Shape::kMeasured, 1, 1, true}},
            {"HERALDED_PAULI_CHANNEL_1", {Op::kHeraldedPauliChannel1, Shape::kMeasured, 4, 4, true}},
            {"I_ERROR", {Op::kIgnoredNoise, Shape::kQubits, 0, kAny, true}},
            {"II_ERROR", {Op::kIgnoredNoise, Shape::kQubitPairs, 0, kAny, true}},
            {"DETECTOR", {Op::kDetector, Shape::kRecords, 0, kAny, false}},
            {"OBSERVABLE_INCLUDE", {Op::kObservableInclude, Shape::kRecordsOrPaulis, 1, 1, false}},
            {"TICK", {Op::kAnnotation, Shape::kNone, 0, 0, false}},
            {"QUBIT_COORDS", {Op::kAnnotation, Shape::kQubits, 0, kAny, false}},
            {"SHIFT_COORDS", {Op::kAnnotation, Shape::kNone, 0, kAny, false}},
            {"T", {Op::kRotation, Shape::kQubits, 0, 0, false, 'Z'}},
            {"T_DAG", {Op::kRotation, Shape::kQubits, 0, 0, false, 'Z'}},
            {"R_X", {Op::kRotation, Shape::kQubits, 1, 1, false, 'X'}},
            {"R_Y", {Op::kRotation, Shape::kQubits, 1, 1, false, 'Y'}},
            {"R_Z", {Op::kRotation, Shape::kQubits, 1, 1, false, 'Z'}},
            {"R_XX", {Op::kRotationPair, Shape::kQubitPairs, 1, 1, false, 'X'}},
            {"R_YY", {Op::kRotationPair, Shape::kQubitPairs, 1, 1, false, 'Y'}},
            {"R_ZZ", {Op::kRotationPair, Shape::kQubitPairs, 1, 1, false, 'Z'}},
            {"TPP", {Op::kRotationProduct, Shape::kProducts, 0, 0, false}},
            {"TPP_DAG", {Op::kRotationProduct, Shape::kProducts, 0, 0, false}},
            {"R_PAULI", {Op::kRotationProduct, Shape::kProducts, 1, 1, false}},
            {"CH", {Op::kControlledH, Shape::kQubitPairs, 0, 0, false}},
            {"CCX", {Op::kToffoli, Shape::kQubitTriples, 0, 0, false}},
            {"CCZ", {Op::kToffoli, Shape::kQubitTriples, 0, 0, false}},
            {"HERALD_LEAKAGE_EVENT", {Op::kHeraldLeakage, Shape::kQubits, 0, 0, false}},
            {"LEAKAGE", {Op::kLeakage, Shape::kQubits, 1, 1, true}},
            {"LEAKAGE_INTERACTION", {Op::kLeakageInteraction, Shape::kQubitPairs, 4, 4, true}},
            {"LEVEL_TRANSITION", {Op::kLevelTransition, Shape::kQubits, 0, 0, false}},
        };
        for (int g = 0; g < static_cast<int>(std::size(scaler_gates)); g++) {
            const std::string_view n = scaler_gates[g].name;
            const bool classical = n == "CX" || n == "CY" || n == "CZ" || n == "XCZ" || n == "YCZ";
            const Shape pairs = classical ? Shape::kClassicalPairs : Shape::kQubitPairs;
            t[n] = {Op::kUnitary, scaler_gates[g].qubits == 1 ? Shape::kQubits : pairs, 0, 0, false, 'Z', g};
        }
        for (auto& [name, info] : t) info.name = name;
        constexpr std::pair<std::string_view, std::string_view> aliases[] = {
            {"CNOT", "CX"}, {"ZCX", "CX"}, {"ZCY", "CY"}, {"ZCZ", "CZ"}, {"SWAPCZ", "CZSWAP"}, {"CORRELATED_ERROR", "E"},
            {"H_XZ", "H"}, {"MZ", "M"}, {"MRZ", "MR"}, {"RZ", "R"}, {"SQRT_Z", "S"}, {"SQRT_Z_DAG", "S_DAG"},
            {"RXX", "R_XX"}, {"RYY", "R_YY"}, {"RZZ", "R_ZZ"},
        };
        for (const auto& [alias, name] : aliases) t[alias] = Info(t.at(name));
        return t;
    }();
    return table;
}

// The number written in [first, last), or NaN if that is not exactly one number.
double to_double(const char* first, const char* last) {
    double v = 0;
#ifdef __cpp_lib_to_chars
    const auto [p, e] = std::from_chars(first, last, v);
    return p == last && e == std::errc() ? v : NAN;
#else  // an older standard library, as on macOS. strtod expects the decimal point of the current locale
    std::string copy(first, last);
    std::replace(copy.begin(), copy.end(), '.', *std::localeconv()->decimal_point);
    char* p = nullptr;
    errno = 0;
    v = std::strtod(copy.c_str(), &p);
    const bool in_range = errno == 0 || (v != 0 && std::isfinite(v));  // it also complains about numbers below 2.2e-308, which have fewer digits
    return p == copy.c_str() + copy.size() && in_range ? v : NAN;
#endif
}

// ASCII only; the functions of <cctype> depend on the locale.
bool is_digit(char c) { return c >= '0' && c <= '9'; }
char to_upper(char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c; }
bool is_name(char c) { return (to_upper(c) >= 'A' && to_upper(c) <= 'Z') || is_digit(c) || c == '_'; }

// Reads Stim's grammar character by character, the way Stim does.
class Parser {
  public:
    explicit Parser(std::string_view text) : text_(text) {}
    std::vector<Instruction> run() { return block(0, 0); }

  private:
    [[noreturn]] void fail(const std::string& what) const {
        throw std::invalid_argument("line " + std::to_string(line_) + ": " + what);
    }

    bool end() const { return pos_ >= text_.size(); }
    char peek() const { return end() ? '\n' : text_[pos_]; }
    bool accept(char c) {
        if (end() || text_[pos_] != c) return false;
        pos_++;
        return true;
    }
    void expect(char c) {
        if (!accept(c)) fail(std::string("expected '") + c + "' but found " + found());
    }
    std::string found() const {
        if (end()) return "the end of the text";
        if (text_[pos_] == '\n') return "the end of the line";
        const unsigned char c = text_[pos_];
        return c >= ' ' && c < 127 ? "'" + std::string(1, text_[pos_]) + "'" : "the byte " + std::to_string(c);
    }
    void blanks(char also = '\r') {
        while (!end() && (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == also)) pos_++;
    }
    // Move past blanks, comments and line ends.
    void skip_to_instruction() {
        for (;; pos_++) {
            if (peek() == '#') pos_ = std::min(text_.find('\n', pos_), text_.size());
            if (end()) return;
            const char c = text_[pos_];
            if (c == '\n') line_++;
            else if (c != ' ' && c != '\t' && c != '\r' && c != '\v' && c != '\f') return;
        }
    }

    uint64_t integer(uint64_t limit) {
        uint64_t v = 0;
        const char* const first = text_.data() + pos_;
        const auto [p, e] = std::from_chars(first, text_.data() + text_.size(), v);
        if (p == first) fail("expected a number but found " + found());
        if (e != std::errc() || v >= limit) fail("the number " + std::string(first, p) + " is too large");
        pos_ += p - first;
        return v;
    }
    // One argument. An empty one is 0, as in Stim.
    double real() {
        blanks(' ');  // not '\r'; Stim does the same
        const size_t start = pos_;
        while (!end() && std::string_view("0123456789.eE+-").find(text_[pos_]) != std::string_view::npos) pos_++;
        const std::string_view number = text_.substr(start, pos_ - start);
        const bool plus = number.size() > 1 && number[0] == '+' && (is_digit(number[1]) || number[1] == '.');  // from_chars rejects it
        const double v = number.empty() ? 0 : to_double(number.data() + plus, number.data() + number.size());
        if (std::isnan(v)) fail("'" + std::string(number) + "' is not a number, or out of range");
        blanks(' ');
        return v;
    }

    Target target() {
        Target t;
        t.inverted = accept('!');
        const char c = peek();
        if (const char pauli = to_upper(c); pauli >= 'X' && pauli <= 'Z') {
            pos_++;
            t.kind = Target::kPauli;
            t.pauli = pauli;
        } else if (!t.inverted && text_.substr(pos_, 5) == "rec[-") {
            pos_ += 5;
            t.kind = Target::kRecord;
        } else if (!t.inverted && text_.substr(pos_, 6) == "sweep[") {
            pos_ += 6;
            t.kind = Target::kSweep;
        } else if (!is_digit(c)) {
            fail("expected a target but found " + found());
        }
        t.value = static_cast<uint32_t>(integer(kMaxNumber));
        if (t.kind == Target::kRecord || t.kind == Target::kSweep) expect(']');
        if (t.kind == Target::kRecord && t.value == 0) fail("rec[-0] is not a measurement result");
        return t;
    }

    std::string tag() {
        std::string out;
        while (!accept(']')) {
            if (peek() == '\n' || peek() == '\r') fail("the tag is not closed");
            char c = text_[pos_++];
            if (c == '\\') {
                const size_t escape = std::string_view("nrBC").find(peek());
                if (escape == std::string_view::npos) fail("unknown escape sequence in the tag");
                c = "\n\r\\]"[escape];
                pos_++;
            }
            out += c;
        }
        return out;
    }

    void check_arguments(const Instruction& in, const Info& info) const {
        const int n = static_cast<int>(in.args.size()), low = info.min_args, high = info.max_args;
        if (n < low || n > high)
            fail(in.name + " takes " + std::to_string(low) + (low == high ? "" : " to " + std::to_string(high)) +
                 " arguments but was given " + std::to_string(n));
        if (info.probabilities) {
            // The Pauli probabilities of LEAKAGE_INTERACTION exclude each other; the leak after them is independent.
            const int exclusive = in.op == Op::kLeakageInteraction ? 3 : n;
            double sum = 0;
            for (int i = 0; i < n; i++) {
                if (!(in.args[i] >= 0 && in.args[i] <= 1)) fail(in.name + " needs probabilities between 0 and 1");
                if (i < exclusive) sum += in.args[i];
            }
            if (sum > 1.0000001) fail("the probabilities of " + in.name + " add up to more than 1");
        }
        if (in.op == Op::kObservableInclude)
            if (const double k = in.args[0]; !(k >= 0 && k < double(kMaxNumber) && k == std::floor(k)))
                fail("the number of an observable must be an integer from 0 to " + std::to_string(kMaxNumber - 1));
        if (in.op == Op::kLevelTransition && in.tag.empty()) fail("LEVEL_TRANSITION needs a [name]");
    }

    // Kinds of targets, and what pairs, triples and products must satisfy.
    void check_targets(Instruction& in, Shape shape) const {
        for (Target& t : in.targets) {
            bool ok = false, inverted = false, joined = false;  // what is allowed
            switch (shape) {
                case Shape::kNone: break;
                case Shape::kQubits:
                case Shape::kQubitPairs:
                case Shape::kQubitTriples: ok = t.kind == Target::kQubit; break;
                case Shape::kClassicalPairs: ok = t.kind != Target::kPauli; break;
                case Shape::kMeasured:
                case Shape::kMeasuredPairs: ok = t.kind == Target::kQubit, inverted = true; break;
                case Shape::kProducts:
                case Shape::kPaulis: ok = t.kind == Target::kPauli, inverted = joined = true; break;
                case Shape::kBits:
                    ok = t.kind == Target::kQubit && t.value <= 1;
                    t.kind = Target::kPad;
                    break;
                case Shape::kRecords: ok = t.kind == Target::kRecord; break;
                case Shape::kRecordsOrPaulis:
                    ok = t.kind == Target::kRecord || t.kind == Target::kPauli, inverted = true;
                    break;
            }
            if (!ok || (t.inverted && !inverted) || (t.joined && !joined)) fail(in.name + " cannot have such a target");
        }
        const size_t group = shape == Shape::kQubitTriples ? 3
                             : shape == Shape::kQubitPairs || shape == Shape::kClassicalPairs || shape == Shape::kMeasuredPairs
                                 ? 2
                                 : 1;
        if (in.targets.size() % group) fail(in.name + " needs targets in groups of " + std::to_string(group));
        for (size_t i = 0; group > 1 && i < in.targets.size(); i += group)
            for (size_t j = 0; j < group; j++) {
                const Target &a = in.targets[i + j], &b = in.targets[i + (j + 1) % group];
                if (a.kind == b.kind && a.value == b.value) fail(in.name + " cannot act twice on the same target");
                // The classical bit is the control, which is the Z side of the gate.
                if (a.kind != Target::kQubit && in.name != "CZ" && j != (in.name == "XCZ" || in.name == "YCZ"))
                    fail(in.name + " cannot have a classical bit on this side");
            }
        if (shape == Shape::kProducts)
            for (size_t i = 0; i < in.targets.size();) {
                // A product is Hermitian if an even number of pairs of its factors anticommute.
                std::unordered_map<uint32_t, std::array<size_t, 4>> seen;  // per qubit: factors X, Y, Z, all
                size_t anticommuting = 0;
                bool more = true;
                for (; more; i++) {
                    auto& n = seen[in.targets[i].value];
                    anticommuting += n[3]++ - n[in.targets[i].pauli - 'X']++;
                    more = in.targets[i].joined;
                }
                if (anticommuting % 2) fail(in.name + " has a product that is not Hermitian, such as X0*Z0");
            }
    }

    void instruction(Instruction& in, int depth) {
        in.line = line_;
        while (!end() && is_name(text_[pos_])) in.name += to_upper(text_[pos_++]);
        if (in.name.empty()) fail("expected an instruction but found " + found());
        if (accept('[')) in.tag = tag();
        if (in.name == "REPEAT") {
            in.op = Op::kRepeat;
            if (const size_t before = pos_; blanks(), pos_ == before) fail("expected a blank but found " + found());
            in.repeat = integer(uint64_t{1} << 63);
            if (in.repeat == 0) fail("cannot repeat 0 times");
            blanks();
            expect('{');
            if (depth == kMaxDepth) fail("REPEAT blocks are nested too deeply");
            in.body = block(in.line, depth + 1);
            return;
        }
        const auto it = infos().find(in.name);
        if (it == infos().end()) fail("unknown instruction " + in.name);
        const Info& info = it->second;
        in.name = info.name;
        in.op = info.op;
        in.gate = info.gate;
        in.basis = info.basis;
        if (accept('(')) {
            do in.args.push_back(real());
            while (accept(','));
            expect(')');
        }
        check_arguments(in, info);
        if (in.op == Op::kRotation || in.op == Op::kRotationPair || in.op == Op::kRotationProduct)
            in.angle = !in.args.empty() ? in.args[0] : in.name.ends_with("_DAG") ? -0.25 : 0.25;
        targets_.clear();
        while (true) {
            const size_t before = pos_;
            blanks();
            if (peek() == '\n' || peek() == '#') break;
            if (accept('*')) {
                if (targets_.empty()) fail("misplaced '*'");
                targets_.back().joined = true;
                blanks();
            } else if (pos_ == before) {
                fail("expected a blank but found " + found());
            }
            targets_.push_back(target());
        }
        in.targets = targets_;
        check_targets(in, info.shape);
    }

    // Everything up to the '}' that closes the block opened on line `opened`, or up to the end of the text (opened == 0).
    std::vector<Instruction> block(uint32_t opened, int depth) {
        std::vector<Instruction> out;
        if (!opened) out.reserve(std::count(text_.begin(), text_.end(), '\n') + 1);  // about one instruction per line
        for (skip_to_instruction(); !end(); skip_to_instruction()) {
            if (accept('}')) {
                if (!opened) fail("'}' without a REPEAT block");
                return out;
            }
            instruction(out.emplace_back(), depth);
        }
        if (opened) fail("the REPEAT block opened on line " + std::to_string(opened) + " is not closed");
        return out;
    }

    std::string_view text_;
    size_t pos_ = 0;
    uint32_t line_ = 1;
    std::vector<Target> targets_;  // of the current instruction; saves allocations
};

}  // namespace

std::vector<Instruction> parse_circuit(std::string_view text) { return Parser(text).run(); }

namespace {

constexpr uint64_t kMaxOperations = uint64_t{1} << 28;

void add(CircuitCounts& c, const Instruction& in) {
    CircuitCounts once;
    switch (in.op) {
        case Op::kRepeat: once = count(in.body); break;
        case Op::kMeasure:
        case Op::kMeasureReset:
        case Op::kMeasurePad:
        case Op::kHeraldedErase:
        case Op::kHeraldedPauliChannel1:
        case Op::kHeraldLeakage: once.measurements = in.targets.size(); break;
        case Op::kMeasurePair: once.measurements = in.targets.size() / 2; break;
        case Op::kMeasureProduct:
            once.measurements = std::count_if(in.targets.begin(), in.targets.end(), [](const Target& t) { return !t.joined; });
            break;
        case Op::kDetector: once.detectors = 1; break;
        case Op::kObservableInclude: once.observables = static_cast<uint64_t>(in.args[0]) + 1; break;
        default: break;
    }
    for (const Target& t : in.targets)
        if (t.kind == Target::kQubit || t.kind == Target::kPauli) once.qubits = std::max<uint64_t>(once.qubits, t.value + 1);
    once.operations += in.targets.size() + 1;
    // Every other number is at most the number of operations, or below 2^24, so that nothing overflows.
    if (in.repeat > (kMaxOperations - c.operations) / once.operations)
        throw std::invalid_argument("line " + std::to_string(in.line) + ": the circuit is too large: more than 2^28 operations, with all REPEAT blocks unrolled");
    c.operations += in.repeat * once.operations;
    c.measurements += in.repeat * once.measurements;
    c.detectors += in.repeat * once.detectors;
    c.qubits = std::max(c.qubits, once.qubits);
    c.observables = std::max(c.observables, once.observables);
}

}  // namespace

CircuitCounts count(const std::vector<Instruction>& circuit) {
    CircuitCounts c;
    for (const Instruction& in : circuit) add(c, in);
    return c;
}

uint64_t measurements_of(const Instruction& in) {
    CircuitCounts c;
    add(c, in);
    return c.measurements;
}

}  // namespace scaler
