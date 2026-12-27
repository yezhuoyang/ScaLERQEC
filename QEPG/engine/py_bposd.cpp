// Python bindings of the BP+OSD decoder. They check the shape and the content of their arguments.
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "bposd.hpp"
#include "py_util.hpp"

namespace scaler {

void bind_bposd(py::module_& m) {
    py::class_<BpOsd>(m, "BpOsd", "BP+OSD for bit-packed syndromes; see scalerqec.bp_osd")
        .def(py::init([](uint32_t detectors, uint32_t observables, const Array<uint64_t>& start, const Array<uint32_t>& bits,
                         const Array<double>& probability, std::vector<uint32_t> iterations, std::vector<double> scale, uint32_t order,
                         uint32_t further, bool parallel, uint32_t osd, bool avx2) {
                 BitSets errors{to_vector(start), to_vector(bits)};
                 if (errors.start.empty() || errors.start.front() != 0 || errors.start.back() != errors.bits.size() ||
                     !std::is_sorted(errors.start.begin(), errors.start.end()))
                     throw std::invalid_argument("start must rise from 0 to the number of bits");
                 if (osd > static_cast<uint32_t>(BpOsd::Osd::kNone)) throw std::invalid_argument("osd must be 0, 1, 2 or 3");
                 return BpOsd(detectors, observables, errors, to_span(probability),
                              {std::move(iterations), std::move(scale), order, further, parallel, static_cast<BpOsd::Osd>(osd), avx2});
             }),
             py::arg("detectors"), py::arg("observables"), py::arg("start"), py::arg("bits"), py::arg("probability"),
             py::arg("iterations"), py::arg("scale"), py::arg("order"), py::arg("further") = 0, py::arg("parallel") = false, py::arg("osd") = 0, py::arg("avx2") = true)
        .def(
            "decode",
            [](const BpOsd& self, const Array<uint8_t>& det, unsigned threads, bool weigh) -> py::object {
                if (det.ndim() != 2 || det.shape(1) != static_cast<py::ssize_t>((self.detectors() + 7) / 8))
                    throw std::invalid_argument("expected one row of " + std::to_string((self.detectors() + 7) / 8) + " bytes for each shot");
                py::array_t<uint8_t> obs({det.shape(0), static_cast<py::ssize_t>((self.observables() + 7) / 8)});
                py::array_t<int64_t> weight(weigh ? det.shape(0) : 0);
                const uint8_t* in = det.data();
                uint8_t* out = obs.mutable_data();
                int64_t* to = weigh ? weight.mutable_data() : nullptr;
                {
                    py::gil_scoped_release release;
                    self.decode(in, out, static_cast<uint64_t>(det.shape(0)), threads, to);
                }
                if (weigh) return py::make_tuple(obs, weight);
                return obs;
            },
            "The predicted observables. With weigh=True also the weight of the errors found for each shot, in units of 2^-20, or -1 if no errors explain it",
            py::arg("det"), py::arg("threads") = 1, py::arg("weigh") = false);
}

}  // namespace scaler
