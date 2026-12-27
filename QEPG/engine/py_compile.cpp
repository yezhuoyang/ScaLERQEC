// Bindings of the parser and the circuit compiler.
#include <algorithm>
#include <set>
#include <string>

#include "compile.hpp"
#include "py_util.hpp"

namespace scaler {
namespace {

void append(BitSets& sets, const BitSet& set) {
    sets.bits.insert(sets.bits.end(), set.begin(), set.end());
    sets.start.push_back(sets.bits.size());
}

BitSets reversed(const BitSets& sets) {
    BitSets out;
    for (size_t i = sets.size(); i-- > 0;) append(out, {sets.bits.begin() + sets.start[i], sets.bits.begin() + sets.start[i + 1]});
    return out;
}

bool is_noise(Op op) {
    switch (op) {
        case Op::kXError:
        case Op::kYError:
        case Op::kZError:
        case Op::kDepolarize1:
        case Op::kDepolarize2:
        case Op::kPauliChannel1:
        case Op::kPauliChannel2:
        case Op::kCorrelatedError:
        case Op::kElseCorrelatedError:
        case Op::kHeraldedErase:
        case Op::kHeraldedPauliChannel1: return true;
        default: return false;
    }
}

py::dict sensitivities(const std::string& text) {
    BitSets x, z, rec, coins;
    std::vector<uint32_t> atom, qubit;
    {
        py::gil_scoped_release release;
        const std::vector<Instruction> circuit = parse_circuit(text);
        refuse_leakage(circuit);
        std::set<BitSet> gauges;
        uint32_t atoms = 0;
        const Sensitivities start = walk_backwards(
            circuit, [&](const Instruction& in, size_t first, size_t n, uint64_t, const Sensitivities& state) {
                gauges.insert(gauge(in, first, n, state));
                if (!is_noise(in.op)) return;
                for (size_t i = first + n; i-- > first;) {
                    const uint32_t q = in.targets[i].value;
                    atom.push_back(atoms);
                    qubit.push_back(q);
                    append(x, state.x[q]);
                    append(z, state.z[q]);
                }
                atoms++;
            });
        gauges.insert(start.z.begin(), start.z.end());
        gauges.erase(BitSet{});
        for (const BitSet& s : gauges) append(coins, s);
        for (const BitSet& s : start.rec) append(rec, s);
        x = reversed(x);
        z = reversed(z);
        std::reverse(atom.begin(), atom.end());
        std::reverse(qubit.begin(), qubit.end());
        for (uint32_t& a : atom) a = atoms - 1 - a;
    }
    py::dict d;
    d["atom"] = to_numpy(std::move(atom));
    d["qubit"] = to_numpy(std::move(qubit));
    const auto put = [&](const std::string& name, BitSets& s) {
        d[(name + "_start").c_str()] = to_numpy(std::move(s.start));
        d[(name + "_bits").c_str()] = to_numpy(std::move(s.bits));
    };
    put("x", x);
    put("z", z);
    put("rec", rec);
    put("coin", coins);
    return d;
}

std::pair<FaultTable, py::dict> compile_sites(const std::string& text, bool shares) {
    Sites s;
    FaultTable table;
    {
        py::gil_scoped_release release;
        table = compile(parse_circuit(text), shares ? Columns::kShares : Columns::kOutcomes, &s);
    }
    py::dict d;
    d["line"] = to_numpy(std::move(s.line));
    d["atom"] = to_numpy(std::move(s.atom));
    d["record"] = to_numpy(std::move(s.record));
    d["outcome"] = to_numpy(std::move(s.outcome));
    d["qubit_start"] = to_numpy(std::move(s.qubits.start));
    d["qubit_bits"] = to_numpy(std::move(s.qubits.bits));
    return {std::move(table), d};
}

bool contains(const std::vector<Instruction>& circuit, bool (*test)(Op)) {
    return std::any_of(circuit.begin(), circuit.end(), [&](const Instruction& in) { return test(in.op) || contains(in.body, test); });
}

py::dict circuit_info(const std::string& text) {
    std::vector<Instruction> circuit;
    CircuitCounts n;
    {
        py::gil_scoped_release release;
        circuit = parse_circuit(text);
        n = count(circuit);
    }
    py::dict d;
    d["qubits"] = n.qubits;
    d["measurements"] = n.measurements;
    d["detectors"] = n.detectors;
    d["observables"] = n.observables;
    d["operations"] = n.operations;
    d["clifford"] = !contains(circuit, [](Op op) {
        return op == Op::kRotation || op == Op::kRotationPair || op == Op::kRotationProduct || op == Op::kControlledH || op == Op::kToffoli;
    });
    d["leakage"] = contains(circuit, [](Op op) {
        return op == Op::kLeakage || op == Op::kLeakageInteraction || op == Op::kLevelTransition || op == Op::kHeraldLeakage;
    });
    return d;
}

// Targets in Stim's notation, with a '*' behind those that are joined to the next one.
std::string to_text(const Target& t) {
    std::string s = t.inverted ? "!" : "";
    if (t.kind == Target::kPauli) s += t.pauli;
    if (t.kind == Target::kRecord) s += "rec[-";
    if (t.kind == Target::kSweep) s += "sweep[";
    s += std::to_string(t.value);
    if (t.kind == Target::kRecord || t.kind == Target::kSweep) s += "]";
    return t.joined ? s + "*" : s;
}

py::list to_python(const std::vector<Instruction>& circuit) {
    py::list out;
    for (const Instruction& in : circuit) {
        if (in.op == Op::kRepeat) {
            out.append(py::make_tuple(in.line, in.name, in.tag, in.repeat, to_python(in.body)));
            continue;
        }
        std::vector<std::string> targets;
        for (const Target& t : in.targets) targets.push_back(to_text(t));
        out.append(py::make_tuple(in.line, in.name, in.tag, in.args, targets));
    }
    return out;
}

}  // namespace

void bind_compile(py::module_& m) {
    m.def("parse_circuit", [](const std::string& text) { return to_python(parse_circuit(text)); }, py::arg("text"),
          "The circuit as a list of (line, name, tag, arguments, targets) and of (line, 'REPEAT', tag, count, body).");
    m.def("circuit_info", &circuit_info, py::arg("text"),
          "The numbers of qubits, measurements, detectors, observables and operations, with all REPEAT blocks unrolled, and whether the "
          "circuit is Clifford and whether it has leakage instructions.");
    m.def(
        "compile_circuit",
        [](const std::string& text, bool merge) { return compile(parse_circuit(text), merge ? Columns::kMerged : Columns::kOutcomes); },
        py::arg("text"), py::arg("merge") = true, py::call_guard<py::gil_scoped_release>(),
        "The fault table of a Clifford circuit with Pauli noise. Without merge, every outcome of a noise channel in the circuit has a "
        "column of its own; see sites.");
    m.def("compile_sites", &compile_sites, py::arg("text"), py::arg("shares") = false,
          "compile_circuit(text, merge=False) and sites(text) at once. With shares, the table has the columns of compile_circuit(text), "
          "but each one divided among the places and outcomes that it comes from.");
    m.def("sites", [](const std::string& text) { return compile_sites(text, false).second; }, py::arg("text"),
          "Where the columns of compile_circuit(text, merge=False) come from: arrays line, atom (number of the noise location, or -1 for the "
          "noise of a measurement), record (the measurement result concerned, or -1), outcome, and qubit_start and qubit_bits.");
    m.def("sensitivities", &sensitivities, py::arg("text"),
          "The output bits that an X or a Z error on each qubit of each noise location flips, those that a flip of each measurement "
          "result flips, and the coins. For tests.");
}

}  // namespace scaler
