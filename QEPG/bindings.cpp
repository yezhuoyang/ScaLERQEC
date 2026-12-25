// The Python module scalerqec.qepg: the first core of ScaLERQEC. New code samples with QEPG/engine (scalerqec._engine);
// this module is a second implementation of fault propagation, and tests compare the two.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <random>

#include "src/LERcalculator.hpp"
#include "src/hotspot.hpp"

namespace py = pybind11;
using clifford::Circuit;
using clifford::Law;
using clifford::Site;
using QEPG::Graph;

namespace {

using Seed = std::optional<uint64_t>;
using Numbers = std::vector<uint64_t>;
using Matrix = std::vector<std::vector<bool>>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Integers = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

constexpr uint64_t kMaxShots = uint64_t{1} << 40;  // far beyond any memory, but sizes in bytes cannot overflow

uint64_t seed_or_random(const Seed& seed) {
    if (seed) return *seed;
    std::random_device device;
    return uint64_t{device()} << 32 | device();
}

Graph compile(const std::string& text) { return Graph(clifford::parse(text)); }

uint32_t sites_of(const Graph& graph) { return static_cast<uint32_t>(graph.circuit().sites.size()); }

// Samples of all weights, one after the other: in one array with the observable as the last column, or (`separate`) in
// two. Shot s of the result depends only on the seed, on s and on its weight.
template <class T>
std::pair<py::array_t<T>, py::array_t<T>> fixed_weights(const Graph& graph, const Numbers& weight, const Numbers& shots, const Seed& seed, bool separate) {
    LERcalculator::need_one_observable(graph.circuit());
    LERcalculator::need_uniform_noise(graph.circuit());
    if (weight.size() != shots.size()) throw std::invalid_argument("weight and shots need the same length");
    uint64_t total = 0;
    for (uint64_t n : shots) {
        if (n > kMaxShots - total) throw std::invalid_argument("too many shots");
        total += n;
    }
    const size_t detectors = graph.circuit().detectors, row = separate ? detectors : detectors + 1;
    py::array_t<T> joint({static_cast<size_t>(total), row}), alone(static_cast<size_t>(separate ? total : 0));
    uint8_t* const bytes = reinterpret_cast<uint8_t*>(joint.mutable_data());
    const LERcalculator::Output out{bytes, row, separate ? reinterpret_cast<uint8_t*>(alone.mutable_data()) : bytes + detectors, separate ? 1 : row};
    const uint64_t key = seed_or_random(seed);
    {
        py::gil_scoped_release release;
        uint64_t first = 0;
        for (size_t i = 0; i < weight.size(); i++) {
            SAMPLE::FixedWeight faults(sites_of(graph), weight[i]);
            LERcalculator::sample(graph, faults, key, first, shots[i], out);
            first += shots[i];
        }
    }
    return {std::move(joint), std::move(alone)};
}

std::pair<py::array_t<uint8_t>, py::array_t<uint8_t>> independent(const Graph& graph, Law law, uint64_t shots, const Seed& seed) {
    LERcalculator::need_one_observable(graph.circuit());
    if (shots > kMaxShots) throw std::invalid_argument("too many shots");
    const size_t detectors = graph.circuit().detectors;
    py::array_t<uint8_t> det({static_cast<size_t>(shots), detectors}), obs(static_cast<size_t>(shots));
    const LERcalculator::Output out{det.mutable_data(), detectors, obs.mutable_data(), 1};
    const uint64_t key = seed_or_random(seed);
    {
        py::gil_scoped_release release;
        const SAMPLE::Independent faults(std::move(law));
        LERcalculator::sample(graph, faults, key, 0, shots, out);
    }
    return {std::move(det), std::move(obs)};
}

Matrix rows(const py::array_t<bool>& array, size_t begin, size_t end) {
    const auto a = array.unchecked<2>();
    Matrix out(end - begin, std::vector<bool>(static_cast<size_t>(a.shape(1))));
    for (size_t r = begin; r < end; r++)
        for (size_t c = 0; c < out[r - begin].size(); c++) out[r - begin][c] = a(static_cast<py::ssize_t>(r), static_cast<py::ssize_t>(c));
    return out;
}

Law site_law(const Graph& graph, const Doubles& noise_probs, const py::array& a, const py::array& b, const Doubles& p) {
    if (noise_probs.ndim() != 2 || noise_probs.shape(1) != 3) throw std::invalid_argument("noise_probs needs the shape (number of fault sites, 3)");
    const auto sites = [](const py::array& x) {
        if (x.ndim() != 1) throw std::invalid_argument("corr_sources_a, corr_sources_b and corr_probs need one dimension");
        if (x.size() && x.dtype().kind() != 'i' && x.dtype().kind() != 'u') throw std::invalid_argument("corr_sources_a and corr_sources_b need whole numbers");
        return Integers(x);
    };
    if (p.ndim() != 1) throw std::invalid_argument("corr_probs needs one dimension");
    const Integers ia = sites(a), ib = sites(b);
    const auto span = [](const auto& x) { return std::span(x.data(), static_cast<size_t>(x.size())); };
    return LERcalculator::site_law(graph.circuit(), span(noise_probs), span(ia), span(ib), span(p));
}

template <class T>
py::array_t<T> array_of(const std::vector<T>& v) { return py::array_t<T>(static_cast<py::ssize_t>(v.size()), v.data()); }

py::dict faults(const Graph& graph, const std::optional<double>& error_rate, const std::optional<Doubles>& noise_probs,
                const std::optional<py::array>& a, const std::optional<py::array>& b, const std::optional<Doubles>& p) {
    const Circuit& c = graph.circuit();
    const py::array_t<int64_t> no_sites(0);
    const Doubles no_probs(0);
    Law law;
    if (noise_probs) {
        if (error_rate) throw std::invalid_argument("give error_rate or noise_probs, not both");
        law = site_law(graph, *noise_probs, a ? *a : no_sites, b ? *b : no_sites, p ? *p : no_probs);
    } else if (a || b || p) {
        throw std::invalid_argument("corr_sources_a, corr_sources_b and corr_probs need noise_probs");
    } else if (error_rate) {
        law = LERcalculator::uniform_law(c, *error_rate);
    } else if (c.noisy) {
        law = c.law;
    } else {
        throw std::invalid_argument("the circuit has no noise: give error_rate or noise_probs");
    }
    std::vector<uint32_t> channel, line, bits, sites;
    std::vector<uint8_t> paulis;
    std::vector<int64_t> start{0}, site_start{0};
    for (uint32_t i = 0; i + 1 < law.channels.size(); i++) {
        for (uint32_t k = law.channels[i]; k < law.channels[i + 1]; k++) {
            QEPG::Outputs flipped;
            for (uint32_t e = law.outcomes[k]; e < law.outcomes[k + 1]; e++) {
                const uint32_t event = law.events[e];
                sites.push_back(event / 4);
                paulis.push_back(event % 4);
                if (event % 4 != 3) QEPG::flip(flipped, graph.flips_x(event / 4));
                if (event % 4 != 1) QEPG::flip(flipped, graph.flips_z(event / 4));
            }
            channel.push_back(i);
            line.push_back(c.sites[sites.back()].line);
            bits.insert(bits.end(), flipped.begin(), flipped.end());
            start.push_back(static_cast<int64_t>(bits.size()));
            site_start.push_back(static_cast<int64_t>(sites.size()));
        }
    }
    py::dict out;
    out["channel"] = array_of(channel);
    out["line"] = array_of(line);
    out["probability"] = array_of(law.probability);
    out["start"] = array_of(start);
    out["bits"] = array_of(bits);
    out["site_start"] = array_of(site_start);
    out["sites"] = array_of(sites);
    out["paulis"] = array_of(paulis);
    return out;
}

py::dict sites(const Graph& graph) {
    std::vector<uint32_t> line;
    std::vector<int64_t> qubit;
    for (const Site& site : graph.circuit().sites) {
        line.push_back(site.line);
        qubit.push_back(site.qubit == Site::kNone ? -1 : static_cast<int64_t>(site.qubit));
    }
    py::dict out;
    out["line"] = array_of(line);
    out["qubit"] = array_of(qubit);
    return out;
}

}  // namespace

PYBIND11_MODULE(qepg, m) {
    m.doc() = R"doc(Fault propagation in stabilizer circuits: a second, independent implementation.

scalerqec.sampling and scalerqec.rare use a newer and faster engine. This module shares no code with it, and the tests
compare the two. Both read all Clifford gates, measurements, resets and Pauli noise channels of Stim 1.15, REPEAT blocks
and Paulis that are controlled by measurement results. Anything else raises ValueError with the line number.

Fault sites. If the text has noise, its fault sites are the targets of the noise instructions, in their order (a target
of M(p) is a site too: the flip of its result). If it has no noise, there is one site before every qubit of every gate
and of every measurement; resets have none. Errors at a site are 1 = X, 2 = Y, 3 = Z.

Outputs. Detector i is output i and observable j is output (number of detectors) + j. The functions that sample have one
column for the observable and raise ValueError if the circuit declares several. "Flipped" means different from the
circuit without noise, so a detector or observable that is random even without noise raises ValueError.

Random numbers. The same `seed` gives the same samples. Without it, every call is different.)doc";

    py::class_<Circuit>(m, "CliffordCircuit", "A circuit that was read from text.")
        .def(py::init<>())
        .def("compile_from_rewrited_stim_string", [](Circuit& self, const std::string& text) { self = clifford::parse(text); },
             py::arg("prog_str"), "Read a circuit in Stim's language.")
        .def("get_num_detector", [](const Circuit& c) { return c.detectors; }, "The number of detectors.")
        .def("get_num_noise", [](const Circuit& c) { return c.sites.size(); }, "The number of fault sites.")
        .def("get_num_qubit", [](const Circuit& c) { return c.qubits; }, "The largest qubit number plus one.");

    py::class_<Graph>(m, "QEPGGraph", "Which detectors and observables every single fault flips. compile_QEPG() makes one from text.")
        .def(py::init([](const Circuit& circuit, uint64_t num_detector, uint64_t num_noise) {
                 if (num_detector != circuit.detectors || num_noise != circuit.sites.size())
                     throw std::invalid_argument("the circuit has " + std::to_string(circuit.detectors) + " detectors and " +
                                                 std::to_string(circuit.sites.size()) + " fault sites");
                 return Graph(circuit);
             }),
             py::arg("circuit"), py::arg("num_detector"), py::arg("num_noise"), "The two numbers must be those of the circuit.")
        .def("backward_graph_construction", [](const Graph&) {}, "Does nothing: the constructor has done the work. Kept for old programs.")
        .def("get_total_noise", [](const Graph& g) { return g.circuit().sites.size(); }, "The number of fault sites.")
        .def("get_total_detector", [](const Graph& g) { return g.circuit().detectors; }, "The number of detectors.")
        .def("get_total_observable", [](const Graph& g) { return g.circuit().observables; }, "The largest observable index plus one.")
        .def("sites", &sites, "Where the fault sites are: a dict of the arrays `line`, in the text, and `qubit`, -1 for a result of MPAD.")
        .def("faults", &faults, py::kw_only(), py::arg("error_rate") = py::none(), py::arg("noise_probs") = py::none(),
             py::arg("corr_sources_a") = py::none(), py::arg("corr_sources_b") = py::none(), py::arg("corr_probs") = py::none(),
             R"doc(Every single fault that the noise allows, and what it flips.

The noise is that of the text; or DEPOLARIZE1(error_rate) at every site; or the arrays described at
return_samples_nonuniform_to_numpy. Works with any number of observables.

Returns a dict of arrays with one entry per fault:
    channel      number of the noise channel. The channels are independent, and at most one fault of each happens.
    line         line of the noise in the text (or of the gate or measurement, if the text has no noise)
    probability
    start, bits  fault k flips the outputs bits[start[k]:start[k + 1]]
    site_start, sites, paulis   fault k has the errors paulis[i] at sites[i], for i in range(site_start[k], site_start[k + 1]))doc");

    m.def("compile_QEPG", &compile, py::arg("prog_str"), "Read a circuit in Stim's language and find what every single fault flips.");

    m.def("return_detector_matrix", [](const std::string& text) {
              const Graph graph = compile(text);
              LERcalculator::need_one_observable(graph.circuit());
              const uint32_t n = sites_of(graph), detectors = graph.circuit().detectors;
              Matrix out(3 * size_t{n}, std::vector<bool>(detectors + 1));
              for (uint32_t s = 0; s < n; s++)
                  for (uint32_t e = 1; e <= (graph.circuit().sites[s].record == Site::kNone ? 3u : 1u); e++)
                      graph.for_each_flip(4 * s + e, [&](uint32_t bit) { out[(e - 1) * size_t{n} + s][std::min(bit, detectors)].flip(); });
              return out;
          },
          py::arg("prog_str"),
          "What every error flips, as a list of 3 N rows for N fault sites: X errors at all sites, then Y, then Z.\n"
          "The columns are the detectors and, last, the observable.");

    m.def("return_samples", [](const std::string& text, uint64_t weight, uint64_t shots, Seed seed) {
              return rows(fixed_weights<bool>(compile(text), {weight}, {shots}, seed, false).first, 0, shots);
          },
          py::arg("prog_str"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "Samples with errors at exactly `weight` sites; all sets of sites and all errors X, Y, Z are equally likely.\n"
          "Returns a list of `shots` lists of bool: the detectors and, last, the observable.");
    m.def("return_samples_with_fixed_QEPG", [](const Graph& graph, uint64_t weight, uint64_t shots, Seed seed) {
              return rows(fixed_weights<bool>(graph, {weight}, {shots}, seed, false).first, 0, shots);
          },
          py::arg("graph"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(), "return_samples for a compiled circuit.");
    m.def("return_samples_numpy", [](const std::string& text, uint64_t weight, uint64_t shots, Seed seed) {
              return fixed_weights<bool>(compile(text), {weight}, {shots}, seed, false).first;
          },
          py::arg("prog_str"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "return_samples with a bool array of shape (shots, detectors + 1) as its result.");
    m.def("return_samples_with_fixed_QEPG_numpy", [](const Graph& graph, uint64_t weight, uint64_t shots, Seed seed) {
              return fixed_weights<uint8_t>(graph, {weight}, {shots}, seed, true);
          },
          py::arg("graph"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "return_samples for a compiled circuit. Returns uint8 arrays: detectors (shots, detectors) and observable (shots,).");

    m.def("return_samples_many_weights", [](const std::string& text, const Numbers& weight, const Numbers& shots, Seed seed) {
              const auto all = fixed_weights<bool>(compile(text), weight, shots, seed, false).first;
              std::vector<Matrix> out;
              size_t first = 0;
              for (uint64_t n : shots) {
                  out.push_back(rows(all, first, first + n));
                  first += n;
              }
              return out;
          },
          py::arg("prog_str"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "return_samples for several weights: a list with one entry for each weight[i], with shots[i] samples.");
    m.def("return_samples_many_weights_numpy", [](const std::string& text, const Numbers& weight, const Numbers& shots, Seed seed) {
              const auto all = fixed_weights<bool>(compile(text), weight, shots, seed, false).first;
              py::list out;
              size_t first = 0;
              for (uint64_t n : shots) {
                  out.append(all[py::slice(static_cast<py::ssize_t>(first), static_cast<py::ssize_t>(first + n), 1)].attr("copy")());
                  first += n;
              }
              return out;
          },
          py::arg("prog_str"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "return_samples_numpy for several weights: a list with one array for each weight[i], with shots[i] samples.");
    m.def("return_samples_many_weights_separate_obs", [](const std::string& text, const Numbers& weight, const Numbers& shots, Seed seed) {
              return fixed_weights<bool>(compile(text), weight, shots, seed, true);
          },
          py::arg("prog_str"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "Samples for several weights, one weight after the other: the first shots[0] rows have weight[0], and so on.\n"
          "Returns bool arrays: detectors (sum of shots, detectors) and observable (sum of shots,).");
    m.def("return_samples_many_weights_separate_obs_with_QEPG", [](const Graph& graph, const Numbers& weight, const Numbers& shots, Seed seed) {
              return fixed_weights<bool>(graph, weight, shots, seed, true);
          },
          py::arg("graph"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "return_samples_many_weights_separate_obs for a compiled circuit.");

    m.def("return_samples_with_noise_vector", [](const std::string& text, uint64_t weight, uint64_t shots, Seed seed) {
              const Graph graph = compile(text);
              const uint64_t key = seed_or_random(seed);
              Matrix results = rows(fixed_weights<bool>(graph, {weight}, {shots}, key, false).first, 0, shots);
              SAMPLE::FixedWeight faults(sites_of(graph), weight);
              std::vector<std::vector<std::pair<uint32_t, uint32_t>>> errors(shots);
              SAMPLE::Events events;
              for (uint64_t s = 0; s < shots; s++) {  // the same faults again: they depend only on the key and on s
                  SAMPLE::Stream stream(key, s);
                  faults.draw(stream, events);
                  for (uint32_t event : events) errors[s].emplace_back(event / 4, event % 4);
              }
              return std::make_pair(std::move(errors), std::move(results));
          },
          py::arg("prog_str"), py::arg("weight"), py::arg("shots"), py::arg("seed") = py::none(),
          "return_samples together with the errors: (errors, samples), where errors[s] is a list of (site, 1 for X, 2 for Y, 3 for Z).");

    m.def("return_samples_Monte_separate_obs_with_QEPG", [](const Graph& graph, double error_rate, uint64_t shot, Seed seed) {
              return independent(graph, LERcalculator::uniform_law(graph.circuit(), error_rate), shot, seed);
          },
          py::arg("graph"), py::arg("error_rate"), py::arg("shot"), py::arg("seed") = py::none(),
          "Samples with DEPOLARIZE1(error_rate) at every fault site. If the text has DEPOLARIZE1 noise with one rate everywhere,\n"
          "error_rate takes the place of that rate; other noise in the text raises ValueError.\n"
          "Returns uint8 arrays: detectors (shot, detectors) and observable (shot,).");
    m.def("return_samples_nonuniform_to_numpy", [](const Graph& graph, const Doubles& noise_probs, const py::array& a, const py::array& b, const Doubles& p, uint64_t shot, Seed seed) {
              return independent(graph, site_law(graph, noise_probs, a, b, p), shot, seed);
          },
          py::arg("graph"), py::arg("noise_probs"), py::arg("corr_sources_a"), py::arg("corr_sources_b"), py::arg("corr_probs"),
          py::arg("shot"), py::arg("seed") = py::none(),
          "Samples with noise that the caller describes; noise in the text only says where the fault sites are.\n"
          "At site s one of the errors X, Y, Z happens with the probabilities noise_probs[s]. In addition DEPOLARIZE2(corr_probs[i])\n"
          "acts on the sites corr_sources_a[i] and corr_sources_b[i]. All of these are independent.\n"
          "Returns uint8 arrays: detectors (shot, detectors) and observable (shot,).");

    using noiselabel::NoiseLabel;
    using noiselabel::NoiseLabelMap;
    using noiselabel::NoiseType;
    py::enum_<NoiseType>(m, "NoiseType", "Which part of syndrome extraction a fault belongs to.")
        .value("DATA_QUBIT_ERROR", NoiseType::DATA_QUBIT_ERROR, "Type 0: on a data qubit with no syndrome gate ahead, or before the first one of the circuit")
        .value("GHOST_ERROR", NoiseType::GHOST_ERROR, "Type I: on a data qubit in between; the checks that are ahead, in this round or a later one, see it")
        .value("HOOK_ERROR", NoiseType::HOOK_ERROR, "Type II: on an ancilla that has a syndrome gate ahead before it is measured or reset")
        .value("MEASUREMENT_ERROR", NoiseType::MEASUREMENT_ERROR, "Type III: on an ancilla that has none ahead, or a flip of its result");
    py::class_<NoiseLabel>(m, "NoiseLabel", "The label of one fault site.")
        .def_readonly("noise_index", &NoiseLabel::noise_index)
        .def_readonly("qubit", &NoiseLabel::qubit)
        .def_readonly("type", &NoiseLabel::type)
        .def_readonly("is_data", &NoiseLabel::is_data)
        .def("__repr__", [](const NoiseLabel& l) {
            return "<NoiseLabel idx=" + std::to_string(l.noise_index) + " q=" + std::to_string(l.qubit) + " type=" + noise_type_name(l.type) + (l.is_data ? " data>" : " ancilla>");
        });
    const auto counts = [](const NoiseLabelMap& map) {
        std::array<size_t, 4> n{};
        for (const NoiseLabel& l : map.labels) n[static_cast<size_t>(l.type)]++;
        return n;
    };
    py::class_<NoiseLabelMap>(m, "NoiseLabelMap", "The labels of all fault sites of a circuit, made by auto_label().")
        .def("get", [](const NoiseLabelMap& map, size_t i) { return map.labels.at(i); }, py::arg("noise_index"), "The NoiseLabel of a site.")
        .def("get_type", [](const NoiseLabelMap& map, size_t i) { return map.labels.at(i).type; }, py::arg("noise_index"), "The NoiseType of a site.")
        .def("get_indices", [](const NoiseLabelMap& map, NoiseType type) {
                 std::vector<int64_t> out;
                 for (const NoiseLabel& l : map.labels) if (l.type == type) out.push_back(l.noise_index);
                 return out;
             }, py::arg("type"), "The sites with this type.")
        .def("category_counts", counts, "The number of sites of type 0, I, II and III.")
        .def("size", [](const NoiseLabelMap& map) { return map.labels.size(); }, "The number of fault sites.")
        .def("__len__", [](const NoiseLabelMap& map) { return map.labels.size(); })
        .def("__repr__", [counts](const NoiseLabelMap& map) {
            const auto n = counts(map);
            return "<NoiseLabelMap n=" + std::to_string(map.labels.size()) + " type0=" + std::to_string(n[0]) + " typeI=" + std::to_string(n[1]) +
                   " typeII=" + std::to_string(n[2]) + " typeIII=" + std::to_string(n[3]) + ">";
        });
    m.def("auto_label", &noiselabel::auto_label, py::arg("circuit"), py::arg("num_data_qubits"),
          R"doc(Label every fault site of a circuit; qubits 0 .. num_data_qubits - 1 are the data qubits, the others are ancillas.

A syndrome gate is a gate between a data qubit and an ancilla.
    Ancilla: hook error if the ancilla has a syndrome gate ahead before its next measurement or reset, else measurement error.
    Data qubit: ghost error if it has a syndrome gate ahead, unless the site lies before the first syndrome gate or after the
    last ancilla measurement of the circuit; else data qubit error.)doc");
}
