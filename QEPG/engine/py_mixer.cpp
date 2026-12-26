// Python bindings of the exact calculation with bits that come and go.
#include "mixer.hpp"
#include "py_util.hpp"

namespace scaler {

void bind_mixer(py::module_& m) {
    py::class_<Mixer>(m, "Mixer", "The probabilities of all patterns of a few bits, while independent faults flip them and while bits come and go.")
        .def(py::init<unsigned>(), py::arg("expected") = 0)
        .def_property_readonly("bits", &Mixer::bits)
        .def("grow", &Mixer::grow, py::arg("count") = 1, "New highest bits, which are 0.")
        .def(
            "close",
            [](Mixer& x, unsigned bit, bool value) {
                py::gil_scoped_release release;
                x.close(bit, value);
            },
            py::arg("bit"), py::arg("value"), "Keep the patterns in which this bit has this value, and forget the bit.")
        .def(
            "mix",
            [](Mixer& x, Array<uint64_t> masks, Array<double> odds, unsigned threads) {
                const auto a = to_span(masks);
                const auto b = to_span(odds);
                py::gil_scoped_release release;
                x.mix(a, b, threads);
            },
            py::arg("masks"), py::arg("odds"), py::arg("threads") = 0, "Fault number i flips the bits masks[i] with probability odds[i].")
        .def(
            "choose",
            [](Mixer& x, Array<uint64_t> masks, Array<double> odds) {
                const auto a = to_span(masks);
                const auto b = to_span(odds);
                py::gil_scoped_release release;
                x.choose(a, b);
            },
            py::arg("masks"), py::arg("odds"), "At most one of these faults happens.")
        .def("values", [](const Mixer& x) { return to_numpy(x.values()); }, "The probability of every pattern.");
}

}  // namespace scaler
