// Bindings of the leakage sampler.
#include <map>
#include <string>

#include "circuit.hpp"
#include "leakage.hpp"
#include "py_util.hpp"

namespace scaler {
namespace {

// Whether it is the name of a gate, a measurement or a reset. Clifft would apply such a transition after each of them.
bool is_gate(const std::string& name) {
    try {
        return !parse_circuit(name).empty();
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Clifft's transitions are matrices T[to][from] of jump probabilities between the levels |0>, |1>, leaked
// from |0>, leaked from |1>, and lost. The rest of a column is the probability to stay.
Repump repump(const std::string& name, const Array<double>& matrix) {
    const auto refuse = [&](const std::string& why) {
        throw std::invalid_argument("the transition '" + name + "' " + why);
    };
    if (matrix.ndim() != 2 || matrix.shape(0) != 5 || matrix.shape(1) != 5) refuse("is not a 5 x 5 matrix");
    if (is_gate(name)) refuse("has the name of an instruction; transitions after every gate are not supported");
    const auto t = matrix.unchecked<2>();
    for (int from = 0; from < 5; from++) {
        double sum = 0;
        for (int to = 0; to < 5; to++) {
            if (!(t(to, from) >= 0)) refuse("has an entry that is not a probability");
            sum += t(to, from);
        }
        if (sum > 1 + 1e-9) refuse("has a column that adds up to more than 1");
        if (from < 2 && sum > 0) refuse("acts on qubits that are not leaked, so that it depends on the quantum state");
    }
    if (t(0, 2) != t(0, 3) || t(1, 2) != t(1, 3)) refuse("treats the two leaked levels differently");
    if (t(4, 2) != 0 || t(4, 3) != 0) refuse("loses qubits");
    return {t(0, 2), t(1, 2)};
}

py::array_t<uint64_t> row_array(const LeakageSampler& s, size_t shots) {
    return py::array_t<uint64_t>({static_cast<py::ssize_t>(shots), static_cast<py::ssize_t>(s.layout().words)});
}

}  // namespace

void bind_leakage(py::module_& m) {
    py::class_<LeakageSampler>(m, "LeakageSampler",
                               "Samples a Clifford circuit with Pauli noise and leakage (LEAKAGE, LEAKAGE_INTERACTION, "
                               "LEVEL_TRANSITION, HERALD_LEAKAGE_EVENT in Clifft's sense). The primary events of a shot are "
                               "Pauli errors and leaks.\n"
                               "Output bits are relative to the noiseless shot in which every random result is 0 (before '!'), "
                               "one after the other as they are written. For outputs that are random without noise, Stim's "
                               "reference sample can be another shot.")
        .def(py::init([](const std::string& text, const std::map<std::string, Array<double>>& transitions,
                         double leaked_one, Array<double> draw_rate) {
                 std::map<std::string, Repump> repumps;
                 for (const auto& [name, matrix] : transitions) repumps[name] = repump(name, matrix);
                 const auto rate = to_span(draw_rate);
                 py::gil_scoped_release release;
                 return std::make_unique<LeakageSampler>(text, repumps, leaked_one, rate);
             }),
             py::arg("text"), py::arg("transitions") = std::map<std::string, Array<double>>(),
             py::arg("leaked_one") = 0.5, py::arg("draw_rate") = Array<double>(0))
        .def_property_readonly("layout", &LeakageSampler::layout)
        .def_property_readonly("chunk_shots", &LeakageSampler::chunk_shots)
        .def_property_readonly("total_rate", &LeakageSampler::total_rate)
        .def_property_readonly("total_draw_rate", &LeakageSampler::total_draw_rate)
        .def_property_readonly("rate", [](const LeakageSampler& s) { return to_numpy(s.rate()); })
        .def_property_readonly("group", [](const LeakageSampler& s) { return to_numpy(s.group()); })
        .def_property_readonly("leaks", &LeakageSampler::leaks, "The first `leaks` primary events are leaks.")
        .def_property_readonly("choices", &LeakageSampler::choices, "The number of classical choices; see law().")
        .def_property_readonly(
            "origin",
            [](const LeakageSampler& s) {
                std::vector<uint32_t> line;
                std::vector<int64_t> qubit;
                std::vector<uint8_t> pauli;
                for (const auto& o : s.origin()) {
                    line.push_back(o.line);
                    for (int i = 0; i < 2; i++) {
                        qubit.push_back(o.qubit[i] == LeakageSampler::kNobody ? -1 : int64_t{o.qubit[i]});
                        pauli.push_back(o.pauli[i]);
                    }
                }
                const py::ssize_t n = static_cast<py::ssize_t>(line.size());
                py::dict d;
                d["line"] = to_numpy(std::move(line));
                d["qubit"] = to_numpy(std::move(qubit), {n, 2});
                d["pauli"] = to_numpy(std::move(pauli), {n, 2});
                return d;
            },
            "Where the primary events come from: the line of the circuit, up to two qubits (-1: none), and the error on "
            "them (0 none, 1 X, 2 Z, 3 Y).")
        .def(
            "sample",
            [](const LeakageSampler& s, uint64_t shots, uint64_t seed, uint64_t first, unsigned threads) {
                const py::ssize_t n = static_cast<py::ssize_t>(shots);
                py::array_t<uint8_t> det({n, static_cast<py::ssize_t>(s.layout().det_bytes)});
                py::array_t<uint8_t> obs({n, static_cast<py::ssize_t>(s.layout().obs_bytes)});
                uint8_t *d = det.mutable_data(), *o = obs.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.bytes(seed, first, shots, d, o, threads);
                }
                return py::make_tuple(det, obs);
            },
            py::arg("shots"), py::arg("seed"), py::arg("first") = 0, py::arg("threads") = 0,
            "Bit-packed detectors and observables, as from Sampler.bytes.")
        .def(
            "sample_events",
            [](const LeakageSampler& s, Array<uint32_t> counts, uint64_t seed, unsigned threads) {
                const auto n = to_span(counts);
                uint64_t total = 0;
                for (uint32_t c : n) total += c;
                py::array_t<uint64_t> rows = row_array(s, n.size());
                py::array_t<uint32_t> events(static_cast<py::ssize_t>(total));
                py::array_t<double> log_ratio(static_cast<py::ssize_t>(n.size()));
                uint64_t* r = rows.mutable_data();
                uint32_t* e = events.mutable_data();
                double* l = log_ratio.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.sample_events(seed, n, e, l, r, threads);
                }
                return py::make_tuple(rows, events, log_ratio);
            },
            py::arg("counts"), py::arg("seed"), py::arg("threads") = 0,
            "Shots with the given numbers of primary events: (rows, events, log_ratio), as from EventSampler.sample. With counts from "
            "poisson_counts(total_draw_rate, ..) and the weights exp(log_ratio + total_draw_rate - total_rate), which are 1 without "
            "draw_rate, this is the law of `sample`.\n"
            "Two calls with the same seed are not independent, whatever the counts: take another seed for each stratum.")
        .def(
            "render",
            [](const LeakageSampler& s, Array<uint32_t> counts, Array<uint32_t> events, Array<uint64_t> seeds,
               unsigned threads) {
                const auto n = to_span(counts), e = to_span(events);
                const auto k = to_span(seeds);
                py::array_t<uint64_t> rows = row_array(s, n.size());
                uint64_t* r = rows.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.render(n, e, k, r, threads);
                }
                return rows;
            },
            py::arg("counts"), py::arg("events"), py::arg("seeds"), py::arg("threads") = 0,
            "The shots with exactly the given primary events. Everything else in shot i is a function of its events and of "
            "seeds[i], and each random choice belongs to a place in the circuit.")
        .def_static(
            "shot_seeds",
            [](uint64_t seed, uint64_t shots) { return to_numpy(LeakageSampler::shot_seeds(seed, shots)); },
            py::arg("seed"), py::arg("shots"), "The seeds with which render repeats the shots of sample_events.")
        .def(
            "law",
            [](const LeakageSampler& s, Array<uint32_t> events, Array<uint8_t> choices, bool general) {
                LeakageSampler::Law law = s.law(to_span(events), to_span(choices), general);
                const py::ssize_t words = s.layout().words, n = static_cast<py::ssize_t>(law.rows.size()) / words;
                return py::make_tuple(to_numpy(std::move(law.rows), {n, words}), law.path);
            },
            py::arg("events"), py::arg("choices"), py::arg("general") = false,
            "For tests: (rows, path). Given these events and classical choices, a shot is rows[0] XOR a uniformly random "
            "element of the span of the others. path is 0 without leaks, 1 for the static rule, 2 for the general algorithm.");
}

}  // namespace scaler
