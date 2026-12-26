// Random shots of a compiled circuit, as bytes 0 and 1. bindings.cpp puts them into NumPy arrays.
//
// The functions of the Python module have one column for the logical observable, so they need a circuit with one. The
// noise of a call must be the noise of the text, or the caller must say what replaces it; it is never dropped.
#pragma once
#include <algorithm>
#include <cstdint>
#include <span>

#include "QEPG.hpp"
#include "sampler.hpp"

namespace LERcalculator {

// Throws std::invalid_argument if the circuit declares several observables.
void need_one_observable(const clifford::Circuit& circuit);

// Throws std::invalid_argument if the text has noise other than DEPOLARIZE1 with the same rate everywhere. Without that
// noise, "all sets of w faults are equally likely" is not true.
void need_uniform_noise(const clifford::Circuit& circuit);

// DEPOLARIZE1(rate) at every site. If the text has such noise, `rate` takes the place of the rate in the text.
clifford::Law uniform_law(const clifford::Circuit& circuit, double rate);

// At site s the errors X, Y, Z with the probabilities xyz[3 * s], xyz[3 * s + 1], xyz[3 * s + 2], and DEPOLARIZE2(p[i]) at
// the sites a[i] and b[i]. All of it is independent. The noise in the text only says where the sites are.
clifford::Law site_law(const clifford::Circuit& circuit, std::span<const double> xyz, std::span<const int64_t> a,
                       std::span<const int64_t> b, std::span<const double> p);

// Detector i of shot s goes to detectors[s * row + i], the observable to observable[s * step].
struct Output {
    uint8_t* detectors;
    size_t row;
    uint8_t* observable;
    size_t step;
};

// Shots first .. first + shots - 1 of the random numbers `seed`. `faults` is a FixedWeight or an Independent.
template <class Faults>
void sample(const QEPG::Graph& graph, Faults& faults, uint64_t seed, uint64_t first, uint64_t shots, const Output& out) {
    const uint32_t n = graph.circuit().detectors;
    SAMPLE::Events events;
    for (uint64_t s = first; s < first + shots; s++) {
        uint8_t* detectors = out.detectors + s * out.row;
        uint8_t observable = 0;
        std::fill_n(detectors, n, uint8_t{0});
        SAMPLE::Stream stream(seed, s);
        faults.draw(stream, events);
        for (uint32_t event : events)
            graph.for_each_flip(event, [&](uint32_t bit) { (bit < n ? detectors[bit] : observable) ^= 1; });
        out.observable[s * out.step] = observable;
    }
}

}  // namespace LERcalculator
