#include "hotspot.hpp"

#include <algorithm>

namespace noiselabel {

using clifford::Factor;
using clifford::Operation;
using clifford::Site;

const char* noise_type_name(NoiseType type) {
    constexpr const char* kNames[] = {"data_qubit_error", "ghost_error", "hook_error", "measurement_error"};
    return kNames[static_cast<size_t>(type)];
}

NoiseLabelMap auto_label(const clifford::Circuit& c, uint32_t data_qubits) {
    const auto data = [&](size_t i) {  // the number of data qubits in the Pauli product of operation i
        const auto product = c.factors_of(i);
        return std::count_if(product.begin(), product.end(), [&](const Factor& f) { return f.qubit < data_qubits; });
    };
    const auto is_syndrome_gate = [&](size_t i) {
        return c.operations[i].kind == Operation::kQuarterTurn && data(i) > 0 && data(i) < std::ssize(c.factors_of(i));
    };
    const auto measures_ancilla = [&](size_t i) {
        return c.operations[i].kind == Operation::kMeasurement && data(i) < std::ssize(c.factors_of(i));
    };
    size_t first_gate = c.operations.size();
    bool any_measured = false;
    for (size_t i = c.operations.size(); i-- > 0;) {
        if (is_syndrome_gate(i)) first_gate = i;
        any_measured |= measures_ancilla(i);
    }

    NoiseLabelMap map{std::vector<NoiseLabel>(c.sites.size())};
    std::vector<bool> gate_ahead(c.qubits);  // is there a syndrome gate before the next measurement or reset of the qubit?
    bool measured_ahead = !any_measured;     // is an ancilla measured later?
    for (size_t i = c.operations.size(); i-- > 0;) {
        const Operation& op = c.operations[i];
        measured_ahead |= measures_ancilla(i);
        if (op.kind == Operation::kMeasurement || op.kind == Operation::kReset || is_syndrome_gate(i))
            for (const Factor& f : c.factors_of(i)) gate_ahead[f.qubit] = op.kind == Operation::kQuarterTurn;
        if (op.kind != Operation::kSite) continue;
        const Site& site = c.sites[op.index];
        const bool is_data = site.qubit < data_qubits, ahead = site.record == Site::kNone && gate_ahead[site.qubit];
        NoiseType type = ahead ? NoiseType::HOOK_ERROR : NoiseType::MEASUREMENT_ERROR;
        if (is_data) type = ahead && measured_ahead && i > first_gate ? NoiseType::GHOST_ERROR : NoiseType::DATA_QUBIT_ERROR;
        map.labels[op.index] = {op.index, site.qubit == Site::kNone ? -1 : static_cast<int64_t>(site.qubit), type, is_data};
    }
    return map;
}

}  // namespace noiselabel
