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
    m.attr("ENDS") = py::tuple(py::cast(kEnds));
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
            "repeat",
            [](PathSampler& s, uint32_t number, uint32_t like, const std::string& end, std::array<uint32_t, 2> next, uint32_t value,
               uint32_t outputs) {
                Piece p = s.piece(like);
                p.end = end_from(end), p.next = next, p.value = value, p.outputs = outputs;
                s.define(number, p, like);
            },
            "number"_a, "like"_a, "end"_a, "next"_a = std::array<uint32_t, 2>{}, "value"_a = 0, "outputs"_a = 0,
            "Defines a piece that does the same as the piece `like`, but goes on in its own way. It needs nearly no memory.")
        .def(
            "learn",
            [](PathSampler& s, uint32_t number, const Array<uint64_t>& key, const Array<uint64_t>& outputs) {
                s.learn(number, to_span(key), to_span(outputs));
            },
            "number"_a, "key"_a, "outputs"_a, "An entry for the table of a piece that ends with \"compute\".")
        .def("link", &PathSampler::link, "call"_a, "value"_a, "next"_a, "Where a call goes on after this value.")
        .def_property_readonly(
            "kinds",
            [](const PathSampler& s) {
                py::list out;
                for (const auto& [rate, grouped] : s.kinds()) out.append(py::make_tuple(rate, grouped));
                return out;
            },
            "The kinds of faults in the pieces that are defined until now: the rate, and whether they are in groups of which only the first "
            "event counts.")
        .def("kind", &PathSampler::kind, "rate"_a, "grouped"_a, "The number of a kind, which is a new one if there was none.");

    py::class_<PathSampler::Run>(m, "PathRun", "Some shots of a PathSampler: those with the numbers first ... first + shots - 1.")
        .def(py::init<uint64_t, uint64_t, uint64_t, double>(), "seed"_a, "first"_a, "shots"_a, "scale"_a = 1.0)
        .def_static(
            "given",
            [](const Array<uint64_t>& seeds, const Array<uint32_t>& counts, const Array<uint32_t>& events, const Array<uint64_t>& starts,
               double scale, bool passed, bool route) {
                const auto trace = route ? PathSampler::Run::kRoute : passed ? PathSampler::Run::kPassed : PathSampler::Run::kNothing;
                return PathSampler::Run(to_span(seeds), to_span(counts), to_span(events), to_span(starts), scale, trace);
            },
            "seeds"_a, "counts"_a, "events"_a, "starts"_a, "scale"_a = 1.0, "passed"_a = false, "route"_a = false,
            "One shot for every seed, with given faults: the next counts[i] of the events. The faults of kind k on the path have the numbers "
            "from starts[k] on. Those that do not fit below starts[k + 1] happen by chance. `passed` and `route` say what to write down.")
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
        .def_property_readonly(
            "each",
            [](const PathSampler::Run& run) {
                const auto& e = run.each();
                return py::make_tuple(to_numpy(e.ends), to_numpy(e.clean).attr("astype")("bool"), to_numpy(e.observables), to_numpy(e.values));
            },
            "If the faults are given, for every shot: how it has ended (a number in ENDS), whether it had no fault, which observables there "
            "are, and their values.")
        .def_property_readonly(
            "extent", [](const PathSampler::Run& run) { return py::make_tuple(to_numpy(run.each().coins), to_numpy(run.each().late).attr("astype")("bool")); },
            "If the faults are given, for every shot: how many coins it has used, and whether faults without a given number could happen.")
        .def_property_readonly(
            "passed",
            [](const PathSampler::Run& run) {
                size_t kinds = 0;
                for (const auto& row : run.each().passed) kinds = std::max(kinds, row.size());
                std::vector<uint32_t> all;
                for (const auto& row : run.each().passed) {
                    all.insert(all.end(), row.begin(), row.end());
                    all.resize(all.size() + kinds - row.size());
                }
                return to_numpy(all, {static_cast<py::ssize_t>(run.each().passed.size()), static_cast<py::ssize_t>(kinds)});
            },
            "If it was asked for: how many faults of each kind there are on the path of each shot.")
        .def_property_readonly(
            "route",
            [](const PathSampler::Run& run) {
                std::vector<uint64_t> shots{0}, steps{0};
                std::vector<uint32_t> pieces, columns, events;
                for (const auto& row : run.each().route) {
                    for (size_t i = 0; i < row.size();) {
                        pieces.push_back(row[i]);
                        const size_t end = i + 2 + 2 * size_t{row[i + 1]};
                        for (i += 2; i < end; i += 2) columns.push_back(row[i]), events.push_back(row[i + 1]);
                        steps.push_back(columns.size());
                    }
                    shots.push_back(pieces.size());
                }
                return py::make_tuple(to_numpy(shots), to_numpy(pieces), to_numpy(steps), to_numpy(columns), to_numpy(events));
            },
            "If it was asked for, the way of every shot: (shots, pieces, steps, columns, events). Shot i has passed pieces[shots[i] : shots[i + "
            "1]]. In step j, one of these pieces, the faults steps[j] : steps[j + 1] have happened. Each has its column in the table of the "
            "piece, and its number among the given events, or 2^32 - 1 if it happened by chance.")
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
