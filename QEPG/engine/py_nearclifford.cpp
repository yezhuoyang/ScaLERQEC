// Bindings of the sampler for Clifford + T circuits.
#include "nearclifford.hpp"
#include "py_util.hpp"

namespace scaler {
namespace {

using ssize = py::ssize_t;

template <class T>
py::array_t<T> matrix(uint64_t rows, uint64_t columns) {
    return py::array_t<T>({static_cast<ssize>(rows), static_cast<ssize>(columns)});
}

template <class T, class F>
py::array_t<T> per_event(const NearCliffordSampler& s, const F& f) {
    std::vector<T> v;
    for (const auto& e : s.events()) v.push_back(static_cast<T>(f(e)));
    return to_numpy(std::move(v));
}

}  // namespace

void bind_nearclifford(py::module_& m) {
    using Event = NearCliffordSampler::Event;
    py::class_<NearCliffordSampler>(m, "NearCliffordSampler", R"(Exact sampler for circuits of Clifford gates and a few T gates or other rotations, with
measurements, feedback, noise and leakage.

circuit: Stim's language, except heralded noise on qubits that may be leaked, sweep bits other than 0 and Pauli targets of
  OBSERVABLE_INCLUDE; and from Clifft's dialect T, T_DAG, R_X, R_Y, R_Z, R_XX, R_YY, R_ZZ, TPP, TPP_DAG, R_PAULI, CH, CCX, CCZ,
  LEAKAGE, LEAKAGE_INTERACTION, LEVEL_TRANSITION and HERALD_LEAKAGE_EVENT, with the meaning that they have there.
transitions: for LEVEL_TRANSITION[name], a dict from names to 4x4 or 5x5 matrices T[to][from] of jump probabilities between the
  levels 0, 1, leaked from 0, leaked from 1, lost. A name of an instruction is refused.
leaked_readout: the probabilities that a measurement of a leaked (from 0, from 1) or lost qubit reads 1, before an inversion by '!'.
max_active: a circuit that needs more active qubits is refused. With k of them, a shot takes memory and time proportional to 2^k.
defer: copy all measurement results to more qubits and measure these at the end, in the best order. The law of the results is the
  same. Not possible with leakage. None: try it if more than 6 active qubits, or more than max_active, are needed otherwise and
  the circuit is not long, and do it if it takes fewer.
postselect_records, postselect_detectors: a shot is given up as soon as one of these is 1. Its row then has all of these bits
  set, and no others.
draw_rate: for sample_events, draw the events with these rates instead of `rate`.

Detectors and observables are raw parities of measurement results. They are not flips relative to a noiseless shot, as in Stim's
detector sampler, because the results of such circuits may be random without noise.)")
        .def(py::init([](const std::string& circuit, std::map<std::string, std::vector<std::vector<double>>> transitions,
                         std::array<double, 3> leaked_readout, bool reset_restores_lost, uint32_t max_active,
                         std::optional<bool> defer, std::vector<uint32_t> postselect_records, std::vector<uint32_t> postselect_detectors,
                         const Array<double>& draw_rate) {
                 const NearCliffordSampler::Options options{std::move(transitions), leaked_readout, reset_restores_lost, max_active, defer,
                                                            std::move(postselect_records), std::move(postselect_detectors),
                                                            to_vector(draw_rate)};
                 py::gil_scoped_release release;
                 return std::make_unique<NearCliffordSampler>(circuit, options);
             }),
             py::arg("circuit"), py::arg("transitions") = std::map<std::string, std::vector<std::vector<double>>>(),
             py::arg("leaked_readout") = std::array<double, 3>{0.5, 0.5, 0.5}, py::arg("reset_restores_lost") = false,
             py::arg("max_active") = 20, py::arg("defer") = py::none(), py::arg("postselect_records") = std::vector<uint32_t>(),
             py::arg("postselect_detectors") = std::vector<uint32_t>(), py::arg("draw_rate") = Array<double>(0))
        .def_property_readonly("records", &NearCliffordSampler::records)
        .def_property_readonly("detectors", &NearCliffordSampler::detectors)
        .def_property_readonly("observables", &NearCliffordSampler::observables)
        .def_property_readonly("layout", &NearCliffordSampler::layout,
                               "Detector i is bit i of a row, observable j is bit 8 * det_bytes + j.")
        .def_property_readonly("record_offset", &NearCliffordSampler::record_offset,
                               "Measurement result m is bit record_offset + m of a row.")
        .def_property_readonly("chunk_shots", &NearCliffordSampler::chunk_shots)
        .def_property_readonly("active_qubits", &NearCliffordSampler::active_qubits,
                               "The largest number of active qubits in shots without leakage; -1 if all shots are simulated gate by gate.")
        .def_property_readonly("uneven_jumps", &NearCliffordSampler::uneven_jumps,
                               "Whether a qubit jumps from 0 and from 1 with different probabilities. Such jumps are no events.")
        .def_property_readonly("total_rate", &NearCliffordSampler::total_rate,
                               "The number of primary noise events in a shot is Poisson distributed with this mean.")
        .def_property_readonly("total_draw_rate", &NearCliffordSampler::total_draw_rate)
        .def_property_readonly("rate", [](const NearCliffordSampler& s) { return per_event<double>(s, [](const Event& e) { return e.rate; }); },
                               "Of each kind of event.")
        .def_property_readonly("group", [](const NearCliffordSampler& s) { return per_event<uint32_t>(s, [](const Event& e) { return e.group; }); },
                               "Of the events of a group > 0 only the first one of a shot counts.")
        .def_property_readonly("place", [](const NearCliffordSampler& s) { return per_event<uint32_t>(s, [](const Event& e) { return e.place; }); },
                               "Equal for events of the same target of the same instruction.")
        .def_property_readonly("line", [](const NearCliffordSampler& s) { return per_event<uint32_t>(s, [](const Event& e) { return e.line; }); },
                               "The line of the circuit that each event comes from.")
        .def("describe", &NearCliffordSampler::describe, py::arg("event"),
             "What an event does, such as 'X3*Z4', 'rec[7]' (flips a result), 'jump 5' (qubit 5 leaks) or 'nothing'.")
        .def(
            "sample",
            [](const NearCliffordSampler& s, uint64_t shots, uint64_t seed, uint64_t first, unsigned threads) {
                auto rec = matrix<uint8_t>(shots, (s.records() + 7) / 8), det = matrix<uint8_t>(shots, s.layout().det_bytes),
                     obs = matrix<uint8_t>(shots, s.layout().obs_bytes);
                uint8_t *r = rec.mutable_data(), *d = det.mutable_data(), *o = obs.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.bytes(seed, first, shots, r, d, o, threads);
                }
                return py::make_tuple(rec, det, obs);
            },
            py::arg("shots"), py::arg("seed"), py::arg("first") = 0, py::arg("threads") = 0,
            "Shots first .. first + shots - 1 of the stream `seed`, as (measurement results, detectors, observables): one row per "
            "shot, 8 bits per byte, the first bit lowest. `first` must be a multiple of chunk_shots.")
        .def(
            "sample_events",
            [](const NearCliffordSampler& s, const Array<uint32_t>& counts, uint64_t seed, unsigned threads) {
                const auto n = to_span(counts);
                uint64_t total = 0;
                for (uint32_t c : n) total += c;
                auto rows = matrix<uint64_t>(n.size(), s.layout().words);
                py::array_t<uint32_t> events(static_cast<ssize>(total));
                py::array_t<double> log_ratio(static_cast<ssize>(n.size()));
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
            "Shots with counts[i] primary noise events each, as (rows, events, log_ratio): the events of all shots one after the "
            "other, and the sum of log(rate / draw_rate) over the events of each shot. With counts from "
            "poisson_counts(total_draw_rate, ..) and the weights exp(log_ratio + total_draw_rate - total_rate), which are 1 without "
            "draw_rate, this is the law of `sample`. The rows are render(counts, events, shot_seeds(seed, len(counts))). "
            "Two calls with the same seed are not independent, whatever the counts: take another seed for each stratum.")
        .def(
            "render",
            [](const NearCliffordSampler& s, const Array<uint32_t>& counts, const Array<uint32_t>& events,
               const Array<uint64_t>& seeds, unsigned threads, bool general) {
                const auto n = to_span(counts), e = to_span(events);
                const auto x = to_span(seeds);
                auto rows = matrix<uint64_t>(n.size(), s.layout().words);
                uint64_t* r = rows.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.render(n, e, x, r, threads, general);
                }
                return rows;
            },
            py::arg("counts"), py::arg("events"), py::arg("seeds"), py::arg("threads") = 0, py::arg("general") = false,
            "Shots with exactly these events. All other random choices of shot i are functions of seeds[i] and of their place in "
            "the circuit. general=True simulates all shots gate by gate, as those with leakage are; the rows are the same.")
        .def_static(
            "shot_seeds",
            [](uint64_t seed, uint64_t shots) { return to_numpy(NearCliffordSampler::shot_seeds(seed, 0, shots)); },
            py::arg("seed"), py::arg("shots"), "The seeds with which render repeats the shots of sample_events.")
        .def(
            "chance",
            [](const NearCliffordSampler& s, const Array<uint32_t>& counts, const Array<uint32_t>& events, const Array<uint64_t>& seeds,
               const Array<uint32_t>& bits, const Array<uint8_t>& values, unsigned threads) {
                const auto n = to_span(counts), e = to_span(events), b = to_span(bits);
                const auto x = to_span(seeds);
                const std::span<const uint8_t> v{values.data(), static_cast<size_t>(values.size())};
                std::vector<double> out;
                {
                    py::gil_scoped_release release;
                    out = s.chance(n, e, x, b, v, threads);
                }
                return to_numpy(std::move(out));
            },
            py::arg("counts"), py::arg("events"), py::arg("seeds"), py::arg("bits"), py::arg("values"), py::arg("threads") = 0,
            "The probability that the row bits `bits` of shot i, which has exactly the given events, are values[i]. The results that "
            "decide these bits are not drawn, their probabilities are multiplied; the other random results are functions of seeds[i]. "
            "The sampler must have been made without postselection.")
        .def(
            "paths",
            [](const NearCliffordSampler& s) {
                NearCliffordSampler::Paths p = s.paths();
                return py::make_tuple(to_numpy(std::move(p.start)), to_numpy(std::move(p.bits)), to_numpy(std::move(p.place)), to_numpy(std::move(p.angle)));
            },
            "What errors flip when they move through the Clifford gates, as (start, bits, place, angle). Column i has the entries bits[start[i]:start[i + 1]]: "
            "row bits of detectors and observables, and record_offset + k if the error anticommutes with the Pauli product P of rotation k where it meets "
            "this one. First the columns of all events, then those of the errors P after every rotation. `place` and `angle` describe the "
            "rotations. Not for circuits with leakage.")
        .def(
            "law",
            [](const NearCliffordSampler& s, const Array<uint32_t>& events, bool general, uint64_t limit) {
                const auto e = to_span(events);
                NearCliffordSampler::Law law;
                {
                    py::gil_scoped_release release;
                    law = s.law(e, general, limit);
                }
                const ssize n = static_cast<ssize>(law.probability.size()), words = s.layout().words;
                return py::make_tuple(to_numpy(std::move(law.rows), {n, words}), to_numpy(std::move(law.probability)));
            },
            py::arg("events") = Array<uint32_t>(0), py::arg("general") = false, py::arg("limit") = UINT64_MAX,
            "All possible rows of a shot with exactly these events, and their probabilities. n random choices can lead to 2^n courses "
            "of the shot: more than `limit` of them raise a ValueError.");
}

}  // namespace scaler
