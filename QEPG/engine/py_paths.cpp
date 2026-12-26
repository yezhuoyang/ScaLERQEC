// Bindings of the sampler for circuits that go on in different ways, depending on their results.
#include <memory>
#include <string>

#include "paths.hpp"
#include "py_util.hpp"

namespace scaler {
namespace {

constexpr std::array<const char*, 9> kEnds{"next", "ask", "compute", "call", "return", "fail", "discard", "fail at limit", "discard at limit"};

Piece::End end_from(const std::string& name) {
    for (size_t i = 0; i < kEnds.size(); i++)
        if (name == kEnds[i]) return static_cast<Piece::End>(i);
    throw std::invalid_argument("a piece cannot end with " + name);
}

}  // namespace

void bind_paths(py::module_& m) {
    using namespace py::literals;
    py::class_<PathSampler>(m, "PathSampler", "Samples a graph of circuits in which results decide how a shot goes on. See paths.hpp.")
        .def(py::init<bool>(), "keep"_a = false, "With `keep`, shots keep their paths and what is recorded.")
        .def("__len__", &PathSampler::size)
        .def("add", &PathSampler::add, "The number of a new piece.")
        .def(
            "define",
            [](PathSampler& s, uint32_t number, const FaultTable& table, const Array<uint32_t>& inputs, const Array<uint32_t>& constant,
               const std::string& end, uint32_t signs, uint32_t carried, uint32_t key, uint64_t observables, std::array<uint32_t, 2> next,
               uint32_t value, uint32_t outputs, uint32_t recorded, bool loud) {
                Piece p;
                p.signs = signs, p.carried = carried, p.key = key, p.observables = observables, p.end = end_from(end), p.next = next;
                p.value = value, p.outputs = outputs, p.recorded = recorded, p.loud = loud;
                s.define(number, p, table, to_span(inputs), to_span(constant));
            },
            "number"_a, "table"_a, "inputs"_a, "constant"_a, "end"_a, "signs"_a, "carried"_a, "key"_a = 0, "observables"_a = 0,
            "next"_a = std::array<uint32_t, 2>{}, "value"_a = 0, "outputs"_a = 0, "recorded"_a = 0, "loud"_a = false)
        .def(
            "learn",
            [](PathSampler& s, uint32_t number, const Array<uint64_t>& key, const Array<uint64_t>& outputs) {
                s.learn(number, to_span(key), to_span(outputs));
            },
            "number"_a, "key"_a, "outputs"_a, "An entry for the table of a piece that ends with \"compute\".")
        .def("link", &PathSampler::link, "call"_a, "value"_a, "next"_a, "Where a call goes on after this value.");

    py::class_<PathSampler::Run>(m, "PathRun", "Some shots of a PathSampler: those with the numbers first ... first + shots - 1.")
        .def(py::init<uint64_t, uint64_t, uint64_t>(), "seed"_a, "first"_a, "shots"_a)
        .def("go_on", &PathSampler::Run::go_on, "sampler"_a, "threads"_a = 0, py::call_guard<py::gil_scoped_release>(),
             "Plays every shot until it has ended, or until the sampler does not know how it goes on.")
        .def(
            "questions",
            [](const PathSampler::Run& run, const PathSampler& sampler) {
                py::list out;
                for (auto& [piece, row] : run.questions(sampler)) out.append(py::make_tuple(piece, to_numpy(row)));
                return out;
            },
            "sampler"_a,
            "What the shots wait for, as (piece, words). No words: a definition. After \"compute\": the entry for this key. After \"call\": the "
            "link for this value.")
        .def_property_readonly("outcomes",
                               [](const PathSampler::Run& run) {
                                   py::list out;
                                   for (const auto& [o, shots] : run.outcomes())
                                       out.append(py::make_tuple(kEnds[o.end], o.clean, o.observables, o.values, shots));
                                   return out;
                               },
                               "How shots have ended: (end, whether there was no fault, which observables there are, their values, shots).")
        .def_property_readonly("visits", [](const PathSampler::Run& run) { return to_numpy(run.visits()); },
                               "How often shots have come to each piece.")
        .def_property_readonly(
            "paths",
            [](const PathSampler::Run& run) {
                py::list out;
                for (const auto& [answers, p] : run.paths()) {
                    std::vector<bool> bits(answers.first);
                    for (size_t i = 0; i < bits.size(); i++) bits[i] = answers.second[i / 64] >> i % 64 & 1;
                    const auto shots = static_cast<py::ssize_t>(p.numbers.size()), words = static_cast<py::ssize_t>(p.records.size()) / shots;
                    out.append(py::make_tuple(py::tuple(py::cast(bits)), p.observables, to_numpy(p.numbers), to_numpy(p.values),
                                              to_numpy(p.clean), to_numpy(p.records, {shots, words})));
                }
                return out;
            },
            "The shots that have come to the end of the program, for every path: the answers on it, which observables there are, and then for "
            "every shot its number, its observables, whether it had no fault, and its record.");
}

}  // namespace scaler
