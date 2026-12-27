// Python bindings: the extension module scalerqec._engine.
#include <map>
#include <string>

#include "faults.hpp"
#include "parallel.hpp"
#include "py_util.hpp"
#include "sampler.hpp"
#include "scaler_kernel.h"

using namespace scaler;

namespace {

// Run one kernel on copies of the given arrays and return the arrays afterwards. For tests.
std::map<std::string, std::vector<uint64_t>> run_kernel(const std::string& name,
                                                        const std::map<std::string, uint64_t>& scalars,
                                                        const std::map<std::string, std::vector<uint64_t>>& arrays) {
    std::map<std::string, std::vector<uint64_t>> wide(arrays);
    std::map<std::string, std::vector<uint32_t>> narrow;
    for (const char* key : {"wd", "dst", "cnt", "ev", "grp"})
        if (auto it = wide.find(key); it != wide.end()) {
            narrow[key].assign(it->second.begin(), it->second.end());
            wide.erase(it);
        }
    auto s = [&](const char* k) { return scalars.at(k); };
    auto a = [&](const char* k) { return wide.at(k).data(); };
    auto b = [&](const char* k) { return narrow.at(k).data(); };
    if (name == "scatter")
        scaler_scatter(a("st"), a("ctab"), a("tab"), b("wd"), a("mk"), a("out"), s("cshift"), s("lo"), s("shift"),
                       s("smask"), s("words"), s("stride"));
    else if (name == "draw") scaler_draw(a("st"), a("tab"), b("dst"), s("shift"), s("lo"), s("n"));
    else if (name == "sum") scaler_sum(b("cnt"), a("res"), s("shots"));
    else if (name == "dedupe")
        scaler_dedupe(b("cnt"), b("grp"), a("stamp"), b("ev"), s("shots"), s("epoch"), s("null"));
    else if (name == "apply")
        scaler_apply(b("cnt"), b("ev"), b("wd"), a("mk"), a("out"), s("shots"), s("words"), s("stride"));
    else if (name == "weigh") scaler_weigh(b("cnt"), b("ev"), a("lw"), a("res"), s("shots"));
    else throw std::invalid_argument("unknown kernel " + name);
    for (const auto& [key, v] : narrow) wide[key].assign(v.begin(), v.end());
    return wide;
}

// The array that the caller wants to have filled, or a new one.
py::array_t<uint8_t> output(const py::object& given, const char* name, uint64_t shots, uint32_t bytes) {
    const py::ssize_t n = static_cast<py::ssize_t>(shots), m = static_cast<py::ssize_t>(bytes);
    if (given.is_none()) return py::array_t<uint8_t>({n, m});
    if (py::isinstance<py::array_t<uint8_t, py::array::c_style>>(given)) {
        auto a = py::reinterpret_borrow<py::array_t<uint8_t>>(given);
        if (a.writeable() && a.ndim() == 2 && a.shape(0) == n && a.shape(1) == m) return a;
    }
    throw std::invalid_argument(std::string(name) + " must be a writeable, contiguous uint8 array of shape (" +
                                std::to_string(n) + ", " + std::to_string(m) + ")");
}

}  // namespace

PYBIND11_MODULE(_engine, m) {
    m.doc() = "Fault tables of noisy Clifford circuits, and exact samplers for them.";
    between_items = [] {  // Ctrl-C ends a long call
        const py::gil_scoped_acquire acquire;
        if (PyErr_CheckSignals() != 0) throw py::error_already_set();
    };

    py::class_<FaultTable>(m, "FaultTable")
        .def(py::init([](uint32_t detectors, uint32_t observables, Array<uint64_t> start, Array<uint32_t> bits,
                         Array<double> rate, Array<uint32_t> group, Array<uint64_t> coin_start,
                         Array<uint32_t> coin_bits, Array<uint32_t> constant) {
                 FaultTable t;
                 t.detectors = detectors;
                 t.observables = observables;
                 t.columns = {to_vector(start), to_vector(bits)};
                 t.rate = to_vector(rate);
                 t.group = to_vector(group);
                 if (t.group.empty()) t.group.assign(t.rate.size(), 0);
                 for (uint32_t g : t.group) t.groups = std::max(t.groups, g);
                 t.coins = {to_vector(coin_start), to_vector(coin_bits)};
                 t.constant = to_vector(constant);
                 return t;
             }),
             py::arg("detectors"), py::arg("observables"), py::arg("start"), py::arg("bits"), py::arg("rate"),
             py::arg("group"), py::arg("coin_start"), py::arg("coin_bits"), py::arg("constant"))
        .def_readonly("detectors", &FaultTable::detectors)
        .def_readonly("observables", &FaultTable::observables)
        .def_readonly("groups", &FaultTable::groups)
        .def_property_readonly("start", [](const FaultTable& t) { return to_numpy(t.columns.start); })
        .def_property_readonly("bits", [](const FaultTable& t) { return to_numpy(t.columns.bits); })
        .def_property_readonly("rate", [](const FaultTable& t) { return to_numpy(t.rate); })
        .def_property_readonly("group", [](const FaultTable& t) { return to_numpy(t.group); })
        .def_property_readonly("coin_start", [](const FaultTable& t) { return to_numpy(t.coins.start); })
        .def_property_readonly("coin_bits", [](const FaultTable& t) { return to_numpy(t.coins.bits); })
        .def_property_readonly("constant", [](const FaultTable& t) { return to_numpy(t.constant); });

    py::class_<Layout>(m, "Layout")
        .def_readonly("det_bytes", &Layout::det_bytes)
        .def_readonly("obs_bytes", &Layout::obs_bytes)
        .def_readonly("words", &Layout::words);

    py::class_<Sampler>(m, "Sampler")
        .def(py::init<const FaultTable&>(), py::arg("table"))
        .def_property_readonly("layout", &Sampler::layout)
        .def_property_readonly("chunk_shots", &Sampler::chunk_shots)
        .def_property_readonly("blocks", &Sampler::blocks)
        .def_property_readonly("steps", &Sampler::steps)
        .def(
            "rows",
            [](const Sampler& s, uint64_t shots, uint64_t seed, uint64_t first, unsigned threads) {
                py::array_t<uint64_t> out({static_cast<py::ssize_t>(shots), static_cast<py::ssize_t>(s.layout().words)});
                uint64_t* data = out.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.rows(seed, first, shots, data, threads);
                }
                return out;
            },
            py::arg("shots"), py::arg("seed"), py::arg("first") = 0, py::arg("threads") = 0)
        .def(
            "bytes",
            [](const Sampler& s, uint64_t shots, uint64_t seed, uint64_t first, unsigned threads, py::object det_out,
               py::object obs_out) {
                auto det = output(det_out, "det", shots, s.layout().det_bytes);
                auto obs = output(obs_out, "obs", shots, s.layout().obs_bytes);
                uint8_t *d = det.mutable_data(), *o = obs.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.bytes(seed, first, shots, d, o, threads);
                }
                return py::make_tuple(det, obs);
            },
            py::arg("shots"), py::arg("seed"), py::arg("first") = 0, py::arg("threads") = 0,
            py::arg("det") = py::none(), py::arg("obs") = py::none())
        .def(
            "nonzero_rows",
            [](const Sampler& s, uint64_t shots, uint64_t seed, uint64_t first, unsigned threads) {
                std::vector<uint64_t> rows;
                {
                    py::gil_scoped_release release;
                    rows = s.nonzero_rows(seed, first, shots, threads);
                }
                const py::ssize_t w = s.layout().words, n = static_cast<py::ssize_t>(rows.size()) / w;
                return to_numpy(std::move(rows), {n, w});
            },
            py::arg("shots"), py::arg("seed"), py::arg("first") = 0, py::arg("threads") = 0);

    py::class_<EventSampler>(m, "EventSampler")
        .def(py::init([](const FaultTable& t, Array<double> draw_rate) { return EventSampler(t, to_span(draw_rate)); }),
             py::arg("table"), py::arg("draw_rate") = Array<double>(0))
        .def_property_readonly("layout", &EventSampler::layout)
        .def_property_readonly("total_rate", &EventSampler::total_rate)
        .def_property_readonly("total_draw_rate", &EventSampler::total_draw_rate)
        .def(
            "sample",
            [](const EventSampler& s, Array<uint32_t> counts, uint64_t seed, unsigned threads) {
                const auto n = to_span(counts);
                uint64_t total = 0;
                for (uint32_t c : n) total += c;
                const py::ssize_t shots = static_cast<py::ssize_t>(n.size());
                py::array_t<uint64_t> rows({shots, static_cast<py::ssize_t>(s.layout().words)});
                py::array_t<uint32_t> events(static_cast<py::ssize_t>(total));
                py::array_t<double> log_ratio(shots);
                uint64_t* r = rows.mutable_data();
                uint32_t* e = events.mutable_data();
                double* l = log_ratio.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.sample(seed, n, e, l, r, threads);
                }
                return py::make_tuple(rows, events, log_ratio);
            },
            py::arg("counts"), py::arg("seed"), py::arg("threads") = 0,
            "Shots with the given numbers of fault events: (rows, events, log_ratio).\n"
            "Two calls with the same seed are not independent, whatever the counts: take another seed for each stratum.")
        .def(
            "render",
            [](const EventSampler& s, Array<uint32_t> counts, Array<uint32_t> events, uint64_t seed, unsigned threads) {
                const auto n = to_span(counts), e = to_span(events);
                py::array_t<uint64_t> rows({static_cast<py::ssize_t>(n.size()), static_cast<py::ssize_t>(s.layout().words)});
                uint64_t* r = rows.mutable_data();
                {
                    py::gil_scoped_release release;
                    s.render(seed, n, e, r, threads);
                }
                return rows;
            },
            py::arg("counts"), py::arg("events"), py::arg("seed") = 0, py::arg("threads") = 0);

    m.def(
        "poisson_counts",
        [](double mean, uint64_t shots, uint64_t seed) { return to_numpy(poisson_counts(mean, shots, seed)); },
        py::arg("mean"), py::arg("shots"), py::arg("seed"));
    m.def("run_kernel", &run_kernel, py::arg("name"), py::arg("scalars"), py::arg("arrays"));
    m.def(
        "alias_table",
        [](Array<double> weights, int min_bits) {
            const Alias t = alias_from(to_span(weights), min_bits);
            return py::make_tuple(to_numpy(t.slots), t.shift, t.lo);
        },
        py::arg("weights"), py::arg("min_bits") = 1);
    m.def(
        "poisson_table",
        [](double mean) {
            const Alias t = poisson_table(mean);
            return py::make_tuple(to_numpy(t.slots), t.shift, t.lo);
        },
        py::arg("mean"));

    bind_compile(m);
    bind_leakage(m);
    bind_nearclifford(m);
    bind_bposd(m);
    bind_checked(m);
    bind_walks(m);
    bind_mixer(m);
    bind_sectors(m);
    bind_paths(m);
}
