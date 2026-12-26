#include "LERcalculator.hpp"

#include <stdexcept>
#include <string>

namespace LERcalculator {

using clifford::Circuit;
using clifford::Law;
using clifford::Site;

namespace {

double probability(double p, const char* name) {
    if (!(p >= 0 && p <= 1)) throw std::invalid_argument(std::string(name) + " needs probabilities between 0 and 1");
    return p;
}

}  // namespace

void need_one_observable(const Circuit& circuit) {
    if (circuit.declared.size() < 2) return;
    std::string numbers;
    for (uint32_t j : circuit.declared) numbers += (numbers.empty() ? "" : ", ") + std::to_string(j);
    throw std::invalid_argument("the circuit has several observables (" + numbers + "), but this function has one column for "
                                "the observable: use QEPGGraph.faults() or scalerqec.sampling, or compile a circuit with one of them");
}

void need_uniform_noise(const Circuit& circuit) {
    if (!circuit.not_uniform.empty())
        throw std::invalid_argument("this function needs the same single-qubit depolarizing noise at every fault site, but the circuit "
                                    "has " + circuit.not_uniform + ": use return_samples_nonuniform_to_numpy or scalerqec.sampling");
}

Law uniform_law(const Circuit& circuit, double rate) {
    need_uniform_noise(circuit);
    probability(rate, "error_rate");
    Law law;
    for (uint32_t s = 0; s < circuit.sites.size(); s++) {
        for (uint32_t e = 1; e <= 3 && rate > 0; e++) {
            law.events.push_back(4 * s + e);
            law.outcome(rate / 3);
        }
        law.channel();
    }
    return law;
}

Law site_law(const Circuit& circuit, std::span<const double> xyz, std::span<const int64_t> a, std::span<const int64_t> b,
             std::span<const double> p) {
    const size_t sites = circuit.sites.size();
    if (xyz.size() != 3 * sites) throw std::invalid_argument("noise_probs needs one row for each of the " + std::to_string(sites) + " fault sites");
    if (a.size() != b.size() || a.size() != p.size()) throw std::invalid_argument("corr_sources_a, corr_sources_b and corr_probs need the same length");
    Law law;
    for (uint32_t s = 0; s < sites; s++) {
        const double* q = &xyz[3 * s];
        for (uint32_t e = 1; e <= 3; e++) {
            if (probability(q[e - 1], "noise_probs") == 0) continue;
            if (circuit.sites[s].record != Site::kNone && e != 1)
                throw std::invalid_argument("site " + std::to_string(s) + " is a flip of a measurement result: only its first probability may be above 0");
            law.events.push_back(4 * s + e);
            law.outcome(q[e - 1]);
        }
        if (q[0] + q[1] + q[2] > 1 + 1e-12) throw std::invalid_argument("row " + std::to_string(s) + " of noise_probs has a sum above 1");
        law.channel();
    }
    for (size_t i = 0; i < a.size(); i++) {
        for (int64_t s : {a[i], b[i]}) {
            if (s < 0 || static_cast<uint64_t>(s) >= sites) throw std::invalid_argument("pair " + std::to_string(i) + " has a site that does not exist");
            if (circuit.sites[static_cast<size_t>(s)].record != Site::kNone) throw std::invalid_argument("pair " + std::to_string(i) + " has a site that is a flip of a measurement result");
        }
        if (a[i] == b[i]) throw std::invalid_argument("pair " + std::to_string(i) + " needs two different sites");
        for (uint32_t k = 1; k < 16 && probability(p[i], "corr_probs") > 0; k++) {
            if (k / 4) law.events.push_back(4 * static_cast<uint32_t>(a[i]) + k / 4);
            if (k % 4) law.events.push_back(4 * static_cast<uint32_t>(b[i]) + k % 4);
            law.outcome(p[i] / 15);
        }
        law.channel();
    }
    return law;
}

}  // namespace LERcalculator
