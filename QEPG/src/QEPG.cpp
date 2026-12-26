#include "QEPG.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace QEPG {

using clifford::Factor;
using clifford::Operation;
using clifford::Site;

void flip(Outputs& set, std::span<const uint32_t> other) {
    if (other.empty()) return;
    Outputs result;
    result.reserve(set.size() + other.size());
    std::set_symmetric_difference(set.begin(), set.end(), other.begin(), other.end(), std::back_inserter(result));
    set = std::move(result);
}

namespace {

// What an X or a Z error on each qubit, and a flip of each measurement result, would flip at one point of the circuit.
struct Sensitivity {
    std::vector<Outputs> x, z, record;

    Outputs of(std::span<const Factor> product) const {
        Outputs sum;
        for (const Factor& f : product) {
            if (f.pauli != 'Z') flip(sum, x[f.qubit]);
            if (f.pauli != 'X') flip(sum, z[f.qubit]);
        }
        return sum;
    }
    // Every error that anticommutes with the product also flips `outputs`.
    void add_anticommuting(std::span<const Factor> product, const Outputs& outputs) {
        for (const Factor& f : product) {
            if (f.pauli != 'X') flip(x[f.qubit], outputs);
            if (f.pauli != 'Z') flip(z[f.qubit], outputs);
        }
    }
};

// `random` are outputs that a stabilizer of the state flips. A stabilizer changes nothing, so they are random.
void refuse_random(const Outputs& random, const clifford::Circuit& c, const std::string& where) {
    if (random.empty()) return;
    const uint32_t out = random.front();
    const std::string name = out < c.detectors ? "detector " + std::to_string(out) : "observable " + std::to_string(out - c.detectors);
    throw std::invalid_argument(name + " is random even without noise: it anticommutes with the " + where);
}

}  // namespace

// With s(E) for the outputs that the error E flips from some point on, a step back over an operation is:
//   quarter turn about P:       s(E) ^= s(P) for every E that anticommutes with P
//   measurement of P, result r: s(E) ^= s(flip of r) for every E that anticommutes with P
//   reset of a qubit:           s(E) = nothing for every E on it
// Signs never matter, so s is linear, and it is enough to know s for X and Z on each qubit and for each result.
Graph::Graph(clifford::Circuit circuit) : circuit_(std::move(circuit)) {
    const clifford::Circuit& c = circuit_;
    Sensitivity s{std::vector<Outputs>(c.qubits), std::vector<Outputs>(c.qubits), std::vector<Outputs>(c.measurements)};
    const Outputs nothing;
    const auto store = [&](const Outputs& row) {
        bits_.insert(bits_.end(), row.begin(), row.end());
        start_.push_back(bits_.size());
    };
    start_.reserve(2 * c.sites.size() + 1);
    for (size_t i = c.operations.size(); i-- > 0;) {
        const Operation& op = c.operations[i];
        const std::span<const Factor> product = c.factors_of(i);
        switch (op.kind) {
            case Operation::kQuarterTurn: s.add_anticommuting(product, s.of(product)); break;
            case Operation::kMeasurement:
                refuse_random(s.of(product), c, "measurement in line " + std::to_string(op.line));
                s.add_anticommuting(product, s.record[op.index]);
                break;
            case Operation::kReset:
                refuse_random(s.of(product), c, "reset in line " + std::to_string(op.line));
                s.x[product[0].qubit].clear();
                s.z[product[0].qubit].clear();
                break;
            case Operation::kFeedback: flip(s.record[op.index], s.of(product)); break;
            case Operation::kDetector:
            case Operation::kObservable: {
                const Outputs out{op.kind == Operation::kDetector ? op.index : c.detectors + op.index};
                for (uint32_t r : c.records_of(i)) flip(s.record[r], out);
                s.add_anticommuting(product, out);
                break;
            }
            case Operation::kSite: {
                const Site& site = c.sites[op.index];
                store(site.record == Site::kNone ? s.x[site.qubit] : s.record[site.record]);
                store(site.record == Site::kNone ? s.z[site.qubit] : nothing);
                break;
            }
        }
    }
    for (uint32_t q = 0; q < c.qubits; q++) refuse_random(s.z[q], c, "initial state |0> of qubit " + std::to_string(q));
}

}  // namespace QEPG
