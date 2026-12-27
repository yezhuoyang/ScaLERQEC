// Python bindings of the processor for proved programs, and of the matching decoder that such a program checks.
#include <string>
#include <utility>
#include <vector>

#include "checked.hpp"
#include "py_util.hpp"

namespace scaler {

template <class Decoder>
static void check_row(const Decoder& self, const Array<uint8_t>& det) {
    if (det.ndim() != 1 || det.size() != static_cast<py::ssize_t>((self.detectors() + 7) / 8))
        throw std::invalid_argument("expected " + std::to_string((self.detectors() + 7) / 8) + " bytes for a syndrome");
}

// Runs `decode(obs, verdict, steps, shots)` for the rows of `det`, without the lock of Python, and returns its three results.
template <class F>
static py::tuple decoded(const Array<uint8_t>& det, uint32_t observables, F decode) {
    py::array_t<uint8_t> obs({det.shape(0), static_cast<py::ssize_t>((observables + 7) / 8)}), verdict(det.shape(0));
    py::array_t<uint64_t> steps(det.shape(0));
    uint8_t *out = obs.mutable_data(), *to = verdict.mutable_data();
    uint64_t* count = steps.mutable_data();
    {
        py::gil_scoped_release release;
        decode(out, to, count, static_cast<uint64_t>(det.shape(0)));
    }
    return py::make_tuple(obs, verdict, steps);
}

// The method `decode` of the decoders that check proposals.
template <class Decoder>
static void bind_decode(py::class_<Decoder>& decoder) {
    decoder.def(
        "decode",
        [](const Decoder& self, const Array<uint8_t>& det, unsigned threads) {
            if (det.ndim() != 2 || det.shape(1) != static_cast<py::ssize_t>((self.detectors() + 7) / 8))
                throw std::invalid_argument("expected one row of " + std::to_string((self.detectors() + 7) / 8) + " bytes for each shot");
            return decoded(det, self.observables(), [&](uint8_t* obs, uint8_t* verdict, uint64_t* steps, uint64_t shots) {
                self.decode(det.data(), obs, verdict, steps, shots, threads);
            });
        },
        "The predicted observables, the verdict for each shot (0: accepted, 1: refused, 2: the program did not end), and the number of "
        "instructions of the program",
        py::arg("det"), py::arg("threads") = 1);
}

static std::vector<MatchingRule> rules_from(const Array<uint32_t>& rules) {
    if (rules.ndim() != 2 || rules.shape(1) != 3) throw std::invalid_argument("expected a cause, an edge and a weight for each rule");
    std::vector<MatchingRule> list;
    for (py::ssize_t i = 0; i < rules.shape(0); i++) list.push_back({rules.at(i, 0), rules.at(i, 1), rules.at(i, 2)});
    return list;
}

void bind_checked(py::module_& m) {
    py::class_<Processor>(m, "Processor", "Executes the RV32IM code of proved programs; see scalerqec.certified")
        .def(py::init([](const Array<uint32_t>& code) { return Processor(to_span(code)); }), py::arg("code"))
        .def(
            "run",
            [](const Processor& self, const Array<uint32_t>& memory, uint64_t limit) {
                std::vector<uint32_t> words = to_vector(memory);
                const Processor::Result r = self.run(words, limit);
                static constexpr const char* ends[] = {"stopped", "fault", "limit"};
                return py::make_tuple(ends[static_cast<int>(r.end)], to_numpy(std::vector<uint32_t>(r.reg.begin(), r.reg.end())),
                                      to_numpy(std::move(words)), r.steps);
            },
            "Start with this memory. Returns how it ended, the registers, the memory, and the number of instructions", py::arg("memory"),
            py::arg("limit") = UINT64_MAX)
        .def(
            "decode",
            [](const Processor& self, const Array<uint32_t>& memory, size_t place, const Array<uint8_t>& det, uint32_t observables,
               unsigned threads) {
                if (det.ndim() != 2) throw std::invalid_argument("expected one row of bytes for each shot");
                return decoded(det, observables, [&](uint8_t* obs, uint8_t* verdict, uint64_t* steps, uint64_t shots) {
                    self.decode(to_span(memory), place, det.data(), static_cast<size_t>(det.shape(1)), obs, (observables + 7) / 8, verdict, steps,
                                shots, threads);
                });
            },
            "Decode syndromes. Every shot starts with this memory, and with the syndrome in the words from `place` on. Returns the predicted "
            "observables, the verdict for each shot (0: an answer, 1: refused, 2: the program did not end), and the number of instructions",
            py::arg("memory"), py::arg("place"), py::arg("det"), py::arg("observables"), py::arg("threads") = 1);

    py::class_<CheckedMatching> matching(m, "CheckedMatching", "Matching with a proof of each answer; see scalerqec.certified");
    matching.attr("longest") = CheckedMatching::longest;
    matching
        .def(py::init([](uint32_t detectors, uint32_t observables, const Array<uint32_t>& from, const Array<uint32_t>& to,
                         const Array<uint32_t>& weight, const Array<uint32_t>& flips, const Array<uint32_t>& code) {
                 return CheckedMatching({detectors, observables, to_span(from), to_span(to), to_span(weight), to_span(flips)}, to_span(code));
             }),
             py::arg("detectors"), py::arg("observables"), py::arg("source"), py::arg("target"), py::arg("weight"), py::arg("flips"),
             py::arg("code"))

        .def(
            "propose",
            [](const CheckedMatching& self, const Array<uint8_t>& det) {
                check_row(self, det);
                return to_numpy(self.propose(det.data()));
            },
            "The proposal for one syndrome, in the words that the program reads", py::arg("det"))
        .def(
            "image",
            [](const CheckedMatching& self, const Array<uint8_t>& det, const Array<uint32_t>& proposal) {
                check_row(self, det);
                return to_numpy(self.image(det.data(), to_span(proposal)));
            },
            "The memory at the start of the program", py::arg("det"), py::arg("proposal"));
    bind_decode(matching);

    py::class_<CheckedCorrelated> correlated(m, "CheckedCorrelated", "Matching in two passes with a proof of each answer; see scalerqec.certified");
    correlated
        .def(py::init([](uint32_t detectors, uint32_t observables, const Array<uint32_t>& from, const Array<uint32_t>& to,
                         const Array<uint32_t>& weight, const Array<uint32_t>& flips, const Array<uint32_t>& rules, const Array<uint32_t>& code) {
                 return CheckedCorrelated({detectors, observables, to_span(from), to_span(to), to_span(weight), to_span(flips)},
                                          rules_from(rules), to_span(code));
             }),
             "The rules are sorted by their causes", py::arg("detectors"), py::arg("observables"), py::arg("source"), py::arg("target"),
             py::arg("weight"), py::arg("flips"), py::arg("rules"), py::arg("code"))
        .def_property_readonly("longest", &CheckedCorrelated::longest)
        .def(
            "propose",
            [](const CheckedCorrelated& self, const Array<uint8_t>& det) {
                check_row(self, det);
                auto [first, second] = self.propose(det.data());
                return py::make_tuple(to_numpy(std::move(first)), to_numpy(std::move(second)));
            },
            "The proposals of both passes for one syndrome", py::arg("det"))
        .def(
            "image",
            [](const CheckedCorrelated& self, const Array<uint8_t>& det, const Array<uint32_t>& first, const Array<uint32_t>& second) {
                check_row(self, det);
                return to_numpy(self.image(det.data(), {to_vector(first), to_vector(second)}));
            },
            "The memory at the start of the program", py::arg("det"), py::arg("first"), py::arg("second"));
    bind_decode(correlated);
}

}  // namespace scaler
