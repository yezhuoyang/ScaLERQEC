#include "clifford.hpp"

#include <algorithm>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace clifford {
namespace {

[[noreturn]] void fail(uint32_t line, const std::string& message) {
    throw std::invalid_argument("line " + std::to_string(line) + ": " + message);
}

enum class Kind : uint8_t {
    kGate,            // one quarter turn about each product in `paulis`, in this order; '_' is the identity
    kControlled,      // "PQ": the first qubit in the state P = -1 applies Q to the second; quarter turns about PQ, P_ and _Q
    kProductGate,     // SPP: a quarter turn about each product of targets
    kMeasure, kReset, kMeasureReset,  // of each target in the basis `paulis`
    kMeasurePair, kMeasureProduct, kPad,
    kPauliError, kDepolarize, kPauliChannel, kCorrelated, kElseCorrelated, kErase, kHeraldedChannel, kNoError,
    kDetector, kObservable, kTick, kQubitCoords,
    kRepeat,
};

struct Rule {
    const char* name;
    Kind kind;
    uint32_t operands;  // so many targets belong together
    const char* paulis;
    size_t min_args = 0, max_args = 0;
};

constexpr size_t kAnyNumber = 255;

// Up to Pauli gates, which do nothing to an error, there are only six one-qubit gates. For example H, H_NXZ and both
// square roots of Y all exchange X and Z errors, as a quarter turn about Y does.
constexpr Rule kRules[] = {
    {"I", Kind::kGate, 1, ""}, {"X", Kind::kGate, 1, ""}, {"Y", Kind::kGate, 1, ""}, {"Z", Kind::kGate, 1, ""},
    {"H", Kind::kGate, 1, "Y"}, {"H_XZ", Kind::kGate, 1, "Y"}, {"H_NXZ", Kind::kGate, 1, "Y"},
    {"SQRT_Y", Kind::kGate, 1, "Y"}, {"SQRT_Y_DAG", Kind::kGate, 1, "Y"},
    {"H_XY", Kind::kGate, 1, "Z"}, {"H_NXY", Kind::kGate, 1, "Z"}, {"S", Kind::kGate, 1, "Z"},
    {"S_DAG", Kind::kGate, 1, "Z"}, {"SQRT_Z", Kind::kGate, 1, "Z"}, {"SQRT_Z_DAG", Kind::kGate, 1, "Z"},
    {"H_YZ", Kind::kGate, 1, "X"}, {"H_NYZ", Kind::kGate, 1, "X"},
    {"SQRT_X", Kind::kGate, 1, "X"}, {"SQRT_X_DAG", Kind::kGate, 1, "X"},
    {"C_XYZ", Kind::kGate, 1, "X Z"}, {"C_NXYZ", Kind::kGate, 1, "X Z"},
    {"C_XNYZ", Kind::kGate, 1, "X Z"}, {"C_XYNZ", Kind::kGate, 1, "X Z"},
    {"C_ZYX", Kind::kGate, 1, "Z X"}, {"C_NZYX", Kind::kGate, 1, "Z X"},
    {"C_ZNYX", Kind::kGate, 1, "Z X"}, {"C_ZYNX", Kind::kGate, 1, "Z X"},

    {"CX", Kind::kControlled, 2, "ZX"}, {"CNOT", Kind::kControlled, 2, "ZX"}, {"ZCX", Kind::kControlled, 2, "ZX"},
    {"CY", Kind::kControlled, 2, "ZY"}, {"ZCY", Kind::kControlled, 2, "ZY"},
    {"CZ", Kind::kControlled, 2, "ZZ"}, {"ZCZ", Kind::kControlled, 2, "ZZ"},
    {"XCX", Kind::kControlled, 2, "XX"}, {"XCY", Kind::kControlled, 2, "XY"}, {"XCZ", Kind::kControlled, 2, "XZ"},
    {"YCX", Kind::kControlled, 2, "YX"}, {"YCY", Kind::kControlled, 2, "YY"}, {"YCZ", Kind::kControlled, 2, "YZ"},
    {"II", Kind::kGate, 2, ""}, {"SWAP", Kind::kGate, 2, "XX YY ZZ"},
    {"ISWAP", Kind::kGate, 2, "XX YY"}, {"ISWAP_DAG", Kind::kGate, 2, "XX YY"},
    {"CXSWAP", Kind::kGate, 2, "ZX Z_ _X XX YY ZZ"}, {"SWAPCX", Kind::kGate, 2, "XX YY ZZ ZX Z_ _X"},
    {"CZSWAP", Kind::kGate, 2, "ZZ Z_ _Z XX YY ZZ"}, {"SWAPCZ", Kind::kGate, 2, "ZZ Z_ _Z XX YY ZZ"},
    {"SQRT_XX", Kind::kGate, 2, "XX"}, {"SQRT_XX_DAG", Kind::kGate, 2, "XX"},
    {"SQRT_YY", Kind::kGate, 2, "YY"}, {"SQRT_YY_DAG", Kind::kGate, 2, "YY"},
    {"SQRT_ZZ", Kind::kGate, 2, "ZZ"}, {"SQRT_ZZ_DAG", Kind::kGate, 2, "ZZ"},
    {"SPP", Kind::kProductGate, 1, ""}, {"SPP_DAG", Kind::kProductGate, 1, ""},

    {"M", Kind::kMeasure, 1, "Z", 0, 1}, {"MZ", Kind::kMeasure, 1, "Z", 0, 1},
    {"MX", Kind::kMeasure, 1, "X", 0, 1}, {"MY", Kind::kMeasure, 1, "Y", 0, 1},
    {"R", Kind::kReset, 1, "Z"}, {"RZ", Kind::kReset, 1, "Z"}, {"RX", Kind::kReset, 1, "X"}, {"RY", Kind::kReset, 1, "Y"},
    {"MR", Kind::kMeasureReset, 1, "Z", 0, 1}, {"MRZ", Kind::kMeasureReset, 1, "Z", 0, 1},
    {"MRX", Kind::kMeasureReset, 1, "X", 0, 1}, {"MRY", Kind::kMeasureReset, 1, "Y", 0, 1},
    {"MXX", Kind::kMeasurePair, 2, "XX", 0, 1}, {"MYY", Kind::kMeasurePair, 2, "YY", 0, 1},
    {"MZZ", Kind::kMeasurePair, 2, "ZZ", 0, 1}, {"MPP", Kind::kMeasureProduct, 1, "", 0, 1},
    {"MPAD", Kind::kPad, 1, "", 0, 1},

    {"X_ERROR", Kind::kPauliError, 1, "X", 1, 1}, {"Y_ERROR", Kind::kPauliError, 1, "Y", 1, 1},
    {"Z_ERROR", Kind::kPauliError, 1, "Z", 1, 1},
    {"DEPOLARIZE1", Kind::kDepolarize, 1, "", 1, 1}, {"DEPOLARIZE2", Kind::kDepolarize, 2, "", 1, 1},
    {"PAULI_CHANNEL_1", Kind::kPauliChannel, 1, "", 3, 3}, {"PAULI_CHANNEL_2", Kind::kPauliChannel, 2, "", 15, 15},
    {"E", Kind::kCorrelated, 1, "", 1, 1}, {"CORRELATED_ERROR", Kind::kCorrelated, 1, "", 1, 1},
    {"ELSE_CORRELATED_ERROR", Kind::kElseCorrelated, 1, "", 1, 1},
    {"HERALDED_ERASE", Kind::kErase, 1, "", 1, 1}, {"HERALDED_PAULI_CHANNEL_1", Kind::kHeraldedChannel, 1, "", 4, 4},
    {"I_ERROR", Kind::kNoError, 1, "", 0, kAnyNumber}, {"II_ERROR", Kind::kNoError, 2, "", 0, kAnyNumber},

    {"DETECTOR", Kind::kDetector, 1, "", 0, kAnyNumber}, {"OBSERVABLE_INCLUDE", Kind::kObservable, 1, "", 1, 1},
    {"TICK", Kind::kTick, 1, ""}, {"SHIFT_COORDS", Kind::kTick, 1, "", 0, kAnyNumber},
    {"QUBIT_COORDS", Kind::kQubitCoords, 1, "", 0, kAnyNumber},
    {"REPEAT", Kind::kRepeat, 1, ""},
};

const Rule* find_rule(const std::string& name) {
    static const auto table = [] {
        std::unordered_map<std::string_view, const Rule*> t;
        for (const Rule& r : kRules) t.emplace(r.name, &r);
        return t;
    }();
    const auto it = table.find(name);
    return it == table.end() ? nullptr : it->second;
}

struct Target {
    enum Kind : uint8_t { kQubit, kPauli, kRecord, kSweep } kind = kQubit;
    char pauli = 0;
    bool inverted = false;  // written with '!'
    bool joined = false;    // by '*' to the next target
    uint32_t value = 0;     // the qubit, k of rec[-k] or k of sweep[k]
    bool classical() const { return kind == kRecord || kind == kSweep; }
};

struct Instruction {
    const Rule* rule;
    uint32_t line;
    std::vector<double> args{};
    std::vector<Target> targets{};
    uint64_t repeat = 1;  // for REPEAT
    std::vector<Instruction> body{};
};

bool is_noise(const Instruction& in) {
    switch (in.rule->kind) {
        case Kind::kMeasure: case Kind::kMeasureReset: case Kind::kMeasurePair: case Kind::kMeasureProduct: case Kind::kPad:
            return !in.args.empty();
        case Kind::kPauliError: case Kind::kDepolarize: case Kind::kPauliChannel: case Kind::kCorrelated:
        case Kind::kElseCorrelated: case Kind::kErase: case Kind::kHeraldedChannel:
            return true;
        default: return std::any_of(in.body.begin(), in.body.end(), is_noise);
    }
}

// Unlike those of <cctype>, these do not depend on the locale.
constexpr bool is_digit(char c) { return c >= '0' && c <= '9'; }
constexpr char upper(char c) { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c; }
constexpr bool is_letter(char c) { return upper(c) >= 'A' && upper(c) <= 'Z'; }

class Reader {
  public:
    explicit Reader(std::string_view text) : text_(text) { number_.imbue(std::locale::classic()); }

    // The instructions up to the end of the text, or up to the '}' of a block that was opened in line `opened`.
    std::vector<Instruction> block(uint32_t opened = 0, int depth = 0) {
        if (depth > 100) fail(line_, "REPEAT blocks are nested more than 100 deep");
        std::vector<Instruction> out;
        for (;;) {
            skip_spaces();
            if (pos_ >= text_.size()) {
                if (opened) fail(opened, "this REPEAT block has no '}'");
                return out;
            }
            if (take('}')) {
                if (!opened) fail(line_, "'}' without REPEAT");
                return out;
            }
            if (take('\n')) line_++;
            else if (peek() == '#') skip_comment();
            else out.push_back(instruction(depth));
        }
    }

  private:
    char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
    bool take(char c) {
        if (pos_ >= text_.size() || text_[pos_] != c) return false;
        pos_++;
        return true;
    }
    void skip_spaces() { while (peek() == ' ' || peek() == '\t' || peek() == '\r') pos_++; }
    void skip_comment() { while (pos_ < text_.size() && peek() != '\n') pos_++; }
    bool line_ends() const { return pos_ >= text_.size() || peek() == '\n' || peek() == '#'; }

    template <class Test>
    std::string word(Test test) {
        const size_t begin = pos_;
        while (pos_ < text_.size() && test(text_[pos_])) pos_++;
        return std::string(text_.substr(begin, pos_ - begin));
    }

    uint64_t whole_number(uint64_t limit) {
        const std::string digits = word(is_digit);
        if (digits.empty()) fail(line_, "expected a number" + found());
        uint64_t v = 0;
        for (char d : digits) {
            v = 10 * v + static_cast<uint64_t>(d - '0');
            if (v > limit) fail(line_, digits + " is too large");
        }
        return v;
    }

    std::string found() const {
        if (line_ends()) return ", but the line ends";
        if (peek() >= ' ' && peek() < 127) return std::string(", found '") + peek() + "'";
        return ", found the byte " + std::to_string(static_cast<unsigned char>(peek()));  // alone it may be invalid UTF-8
    }

    double argument() {
        const std::string text = word([](char c) { return is_digit(c) || c == '+' || c == '-' || c == '.' || c == 'e' || c == 'E'; });
        if (text.empty()) fail(line_, "expected a number" + found());
        double v = 0;
        number_.clear();
        number_.str(text);
        if (!(number_ >> v) || number_.peek() != std::istringstream::traits_type::eof() || !std::isfinite(v))
            fail(line_, "'" + text + "' is not a number, or out of range");
        return v;
    }

    Target target() {
        constexpr uint64_t kLimit = (1 << 24) - 1;  // as in Stim
        Target t;
        t.inverted = take('!');
        const char c = upper(peek());
        if (c == 'X' || c == 'Y' || c == 'Z') {
            pos_++;
            t.kind = Target::kPauli;
            t.pauli = c;
        } else if (!t.inverted && text_.substr(pos_, 5) == "rec[-") {
            pos_ += 5;
            t.kind = Target::kRecord;
        } else if (!t.inverted && text_.substr(pos_, 6) == "sweep[") {
            pos_ += 6;
            t.kind = Target::kSweep;
        } else if (!is_digit(c)) {
            fail(line_, "expected a target" + found());
        }
        t.value = static_cast<uint32_t>(whole_number(kLimit));
        if (t.classical() && !take(']')) fail(line_, "expected ']'" + found());
        return t;
    }

    Instruction instruction(int depth) {
        std::string name = word([](char c) { return is_letter(c) || is_digit(c) || c == '_'; });
        for (char& c : name) c = upper(c);
        if (name.empty()) fail(line_, "expected an instruction" + found());
        Instruction in{find_rule(name), line_};
        if (!in.rule) fail(line_, "unknown instruction " + name);
        if (take('[')) {  // Stim writes ']' and line ends in a tag as escape sequences
            const std::string tag = word([](char c) { return c != ']' && c != '\n'; });
            if (!take(']')) fail(line_, "the tag of " + name + " has no ']'");
            // all other tags mean nothing to us
            const bool turns = name == "S" || name == "S_DAG" || name == "SQRT_Z" || name == "SQRT_Z_DAG";
            if (turns && !tag.empty() && upper(tag[0]) == 'T' && (tag.size() == 1 || tag[1] == ' '))
                fail(line_, name + "[" + tag + "] is a T gate, which is no Clifford gate: logical_error_rate can simulate it");
        }
        if (take('(')) {
            skip_spaces();
            while (peek() != ')') {
                in.args.push_back(argument());
                skip_spaces();
                if (!take(',')) break;
                skip_spaces();
                if (peek() == ')') in.args.push_back(0);  // as Stim reads it
            }
            if (!take(')')) fail(line_, "expected ')'" + found());
        }
        if (in.args.size() < in.rule->min_args || in.args.size() > in.rule->max_args)
            fail(line_, name + " does not take " + std::to_string(in.args.size()) + " arguments");
        if (in.rule->kind == Kind::kRepeat) {
            skip_spaces();
            in.repeat = whole_number(UINT64_MAX / 16);
            if (in.repeat == 0) fail(line_, "REPEAT 0 is not allowed");
            skip_spaces();
            if (!take('{')) fail(line_, "expected '{'" + found());
            in.body = block(line_, depth + 1);
            return in;
        }
        while (!line_ends()) {
            const size_t before = pos_;
            skip_spaces();
            if (line_ends()) break;
            if (take('*')) {
                if (in.targets.empty() || in.targets.back().joined) fail(line_, "'*' without a target before it");
                in.targets.back().joined = true;
                skip_spaces();
            } else if (pos_ == before) {
                fail(line_, "expected a space" + found());
            }
            in.targets.push_back(target());
        }
        return in;
    }

    std::string_view text_;
    size_t pos_ = 0;
    uint32_t line_ = 1;
    std::istringstream number_;
};

// The number of targets in execution order, or `limit` if there are more.
uint64_t size_of(const std::vector<Instruction>& block, uint64_t limit) {
    uint64_t n = 0;
    for (const Instruction& in : block) {
        const uint64_t once = 1 + in.targets.size() + size_of(in.body, limit);
        n += once > limit / in.repeat ? limit : once * in.repeat;
        if (n >= limit) return limit;
    }
    return n;
}

class Builder {
  public:
    explicit Builder(bool noisy) { c_.noisy = noisy; }

    void run(const std::vector<Instruction>& block) {
        for (const Instruction& in : block) {
            if (in.rule->kind != Kind::kRepeat) add(in);
            else for (uint64_t i = 0; i < in.repeat; i++) run(in.body);
        }
    }

    Circuit finish() {
        end_chain();
        std::sort(c_.declared.begin(), c_.declared.end());
        c_.declared.erase(std::unique(c_.declared.begin(), c_.declared.end()), c_.declared.end());
        if (!c_.declared.empty()) c_.observables = c_.declared.back() + 1;
        return std::move(c_);
    }

  private:
    using Product = std::vector<Factor>;

    [[noreturn]] void refuse(const std::string& message) const { fail(in_->line, in_->rule->name + (" " + message)); }

    uint32_t qubit(const Target& t, bool may_invert = false) {
        if (t.kind != Target::kQubit || t.joined || (t.inverted && !may_invert)) refuse("needs plain qubit numbers");
        c_.qubits = std::max(c_.qubits, t.value + 1);
        return t.value;
    }
    uint32_t record(const Target& t) const {
        if (t.kind != Target::kRecord || t.joined) refuse("needs targets like rec[-1]");
        if (t.value == 0 || t.value > c_.measurements)
            refuse("refers to rec[-" + std::to_string(t.value) + "], but there are only " + std::to_string(c_.measurements) + " results so far");
        return c_.measurements - t.value;
    }
    Factor pauli(const Target& t) {
        if (t.kind != Target::kPauli) refuse("needs targets like X5");
        c_.qubits = std::max(c_.qubits, t.value + 1);
        return {t.value, t.pauli};
    }
    // The product of targets that starts at `i`; moves `i` behind it.
    Product product(size_t& i) {
        Product p;
        bool imaginary = false;
        for (bool more = true; more; i++) {
            if (i == in_->targets.size()) refuse("ends with '*'");
            more = in_->targets[i].joined;
            const Factor f = pauli(in_->targets[i]);
            operand(f.qubit);
            const auto same = std::find_if(p.begin(), p.end(), [&](const Factor& g) { return g.qubit == f.qubit; });
            if (same == p.end()) p.push_back(f);
            else if (same->pauli == f.pauli) p.erase(same);
            else {  // XY = iZ and so on
                same->pauli = static_cast<char>('X' + 'Y' + 'Z' - same->pauli - f.pauli);
                imaginary = !imaginary;
            }
        }
        if (imaginary) refuse("needs Hermitian products");
        return p;
    }

    void push(Operation::Kind kind, uint32_t index, std::span<const Factor> factors = {}, std::span<const uint32_t> records = {}) {
        c_.factors.insert(c_.factors.end(), factors.begin(), factors.end());
        c_.records.insert(c_.records.end(), records.begin(), records.end());
        c_.operations.push_back({kind, in_->line, index, static_cast<uint32_t>(c_.factors.size()), static_cast<uint32_t>(c_.records.size())});
    }
    uint32_t site(uint32_t qubit, uint32_t record = Site::kNone) {
        const uint32_t s = static_cast<uint32_t>(c_.sites.size());
        push(Operation::kSite, s);
        c_.sites.push_back({in_->line, qubit, record});
        return s;
    }
    void operand(uint32_t q) { if (!c_.noisy) site(q); }
    void turn(std::string_view paulis, const uint32_t* q) {
        Product p;
        for (size_t j = 0; j < paulis.size(); j++)
            if (paulis[j] != '_') p.push_back({q[j], paulis[j]});
        push(Operation::kQuarterTurn, 0, p);
    }
    uint32_t measure(const Product& p) {
        push(Operation::kMeasurement, c_.measurements, p);
        return c_.measurements++;
    }

    // An outcome of the present channel: errors at some sites. Outcomes that cannot happen, or without errors (E without
    // targets), are left out.
    void outcome(double p, std::initializer_list<std::pair<uint32_t, uint32_t>> errors) {
        if (p <= 0) return;
        for (auto [s, e] : errors) if (e) c_.law.events.push_back(4 * s + e);
        if (c_.law.events.size() > c_.law.outcomes.back()) c_.law.outcome(p);
    }
    double rate(size_t i = 0) const { return in_->args[i]; }
    void check_probabilities() const {
        double sum = 0;
        for (double p : in_->args) {
            if (p < 0 || p > 1) refuse("needs probabilities");
            sum += p;
        }
        if (sum > 1.0000001) refuse("has probabilities with a sum above 1");  // Stim's tolerance
    }
    // A flip of the last measurement result.
    void result_noise(uint32_t q) {
        if (in_->args.empty()) return;
        outcome(rate(), {{site(q, c_.measurements - 1), 1}});
        c_.law.channel();
    }
    void end_chain() {  // of E and ELSE_CORRELATED_ERROR
        if (remaining_ >= 0) c_.law.channel();
        remaining_ = -1;
    }

    void controlled_by_bit(const Target* t) {
        const std::string_view paulis = in_->rule->paulis;
        const int bit = t[0].classical() ? 0 : 1;
        for (int j : {0, 1})
            if (t[j].classical() && paulis[j] != 'Z') refuse("takes a classical bit only as a Z-type control");
        for (int j : {0, 1})
            if (t[j].kind == Target::kRecord) record(t[j]);
        if (t[1 - bit].classical()) return;                       // two bits: a sign
        const Factor f{qubit(t[1 - bit]), paulis[1 - bit]};
        if (t[bit].kind == Target::kRecord) push(Operation::kFeedback, record(t[bit]), {&f, 1});
        // Sweep bits come from outside. Whatever they are, they change no error.
    }

    void add(const Instruction& in) {
        in_ = &in;
        const Rule& rule = *in.rule;
        const std::vector<Target>& t = in.targets;
        if (rule.kind != Kind::kElseCorrelated) end_chain();
        if (is_noise(in) || rule.kind == Kind::kNoError) check_probabilities();
        if (is_noise(in) && c_.not_uniform.empty()) {
            const bool first = c_.law.channels.size() == 1;
            if (rule.kind != Kind::kDepolarize || rule.operands != 1 || (!first && in.args != uniform_))
                c_.not_uniform = rule.name + (" in line " + std::to_string(in.line));
            uniform_ = in.args;
        }
        if (t.size() % rule.operands) refuse("needs pairs of targets");
        for (size_t i = 0; rule.operands == 2 && i < t.size(); i += 2)
            if (t[i].kind == t[i + 1].kind && t[i].value == t[i + 1].value) refuse("needs two different targets");

        switch (rule.kind) {
            case Kind::kGate:
            case Kind::kControlled:
                for (size_t i = 0; i < t.size(); i += rule.operands) {
                    if (rule.kind == Kind::kControlled && (t[i].classical() || t[i + 1].classical())) {
                        controlled_by_bit(&t[i]);
                        continue;
                    }
                    uint32_t q[2] = {};
                    for (uint32_t j = 0; j < rule.operands; j++) operand(q[j] = qubit(t[i + j]));
                    if (rule.kind == Kind::kControlled) {
                        const char both[2] = {rule.paulis[0], rule.paulis[1]};
                        turn({both, 2}, q);
                        turn({both, 1}, q);
                        turn({both + 1, 1}, q + 1);
                    } else {
                        for (const char* p = rule.paulis; *p; p += p[rule.operands] ? rule.operands + 1 : rule.operands) turn({p, rule.operands}, q);
                    }
                }
                break;
            case Kind::kProductGate:
                for (size_t i = 0; i < t.size();) push(Operation::kQuarterTurn, 0, product(i));
                break;
            case Kind::kMeasure:
            case Kind::kMeasureReset:
                for (const Target& target : t) {
                    const Factor f{qubit(target, true), rule.paulis[0]};
                    operand(f.qubit);
                    measure({f});
                    if (rule.kind == Kind::kMeasureReset) push(Operation::kReset, 0, {&f, 1});
                    result_noise(f.qubit);
                }
                break;
            case Kind::kReset:
                for (const Target& target : t) {
                    const Factor f{qubit(target), rule.paulis[0]};
                    push(Operation::kReset, 0, {&f, 1});
                }
                break;
            case Kind::kMeasurePair:
                for (size_t i = 0; i < t.size(); i += 2) {
                    const Product p{{qubit(t[i], true), rule.paulis[0]}, {qubit(t[i + 1], true), rule.paulis[1]}};
                    operand(p[0].qubit);
                    operand(p[1].qubit);
                    measure(p);
                    result_noise(p[0].qubit);
                }
                break;
            case Kind::kMeasureProduct:
                for (size_t i = 0; i < t.size();) {
                    const uint32_t first = t[i].value;
                    measure(product(i));
                    result_noise(first);
                }
                break;
            case Kind::kPad:
                for (const Target& target : t) {
                    if (target.kind != Target::kQubit || target.inverted || target.joined || target.value > 1) refuse("needs targets 0 or 1");
                    measure({});
                    result_noise(Site::kNone);
                }
                break;
            case Kind::kPauliError:
                for (const Target& target : t) {
                    outcome(rate(), {{site(qubit(target)), static_cast<uint32_t>(rule.paulis[0] - 'X' + 1)}});
                    c_.law.channel();
                }
                break;
            case Kind::kDepolarize:
            case Kind::kPauliChannel: {
                const uint32_t outcomes = rule.operands == 1 ? 3 : 15;  // XYZ, or IX, IY, IZ, XI, XX, ... ZZ as in Stim
                for (size_t i = 0; i < t.size(); i += rule.operands) {
                    const uint32_t a = site(qubit(t[i])), b = rule.operands == 2 ? site(qubit(t[i + 1])) : 0;
                    for (uint32_t k = 1; k <= outcomes; k++) {
                        const double p = rule.kind == Kind::kDepolarize ? rate() / outcomes : rate(k - 1);
                        if (rule.operands == 1) outcome(p, {{a, k}});
                        else outcome(p, {{a, k / 4}, {b, k % 4}});
                    }
                    c_.law.channel();
                }
                break;
            }
            case Kind::kElseCorrelated:
            case Kind::kCorrelated:
                if (rule.kind == Kind::kCorrelated) remaining_ = 1;
                else if (remaining_ < 0) refuse("does not follow E or ELSE_CORRELATED_ERROR");
                for (const Target& target : t) {  // one product, with or without '*' between them
                    const Factor f = pauli(target);
                    const uint32_t s = site(f.qubit);
                    if (rate() * remaining_ > 0) c_.law.events.push_back(4 * s + static_cast<uint32_t>(f.pauli - 'X' + 1));
                }
                outcome(rate() * remaining_, {});
                remaining_ *= 1 - rate();
                break;
            case Kind::kErase:
            case Kind::kHeraldedChannel:
                for (const Target& target : t) {
                    const uint32_t q = qubit(target, true), herald = site(q, measure({})), s = site(q);
                    for (uint32_t k = 0; k < 4; k++) outcome(rule.kind == Kind::kErase ? rate() / 4 : rate(k), {{herald, 1}, {s, k}});
                    c_.law.channel();
                }
                break;
            case Kind::kNoError:
            case Kind::kQubitCoords:
                for (const Target& target : t) qubit(target);
                break;
            case Kind::kDetector: {
                std::vector<uint32_t> records;
                for (const Target& target : t) records.push_back(record(target));
                push(Operation::kDetector, c_.detectors++, {}, records);
                break;
            }
            case Kind::kObservable: {
                if (in.args[0] < 0 || in.args[0] >= (1 << 24) || in.args[0] != std::floor(in.args[0])) refuse("needs a whole number below 2^24 as its argument");
                const uint32_t number = static_cast<uint32_t>(in.args[0]);
                std::vector<uint32_t> records;
                Product paulis;
                for (const Target& target : t) {
                    if (target.kind == Target::kPauli && !target.joined) paulis.push_back(pauli(target));
                    else records.push_back(record(target));
                }
                push(Operation::kObservable, number, paulis, records);
                c_.declared.push_back(number);
                break;
            }
            case Kind::kTick:
                if (!t.empty()) refuse("takes no targets");
                break;
            case Kind::kRepeat: break;  // see run
        }
    }

    Circuit c_;
    const Instruction* in_ = nullptr;  // the present instruction
    std::vector<double> uniform_;      // arguments of the last noise instruction
    double remaining_ = -1;            // in a chain of correlated errors: the probability that none has happened yet
};

}  // namespace

Circuit parse(std::string_view text) {
    const std::vector<Instruction> block = Reader(text).block();
    constexpr uint64_t kLimit = 100'000'000;
    if (size_of(block, kLimit) >= kLimit) throw std::invalid_argument("the circuit has more than 100 million targets");
    Builder builder(std::any_of(block.begin(), block.end(), is_noise));
    builder.run(block);
    return builder.finish();
}

}  // namespace clifford
