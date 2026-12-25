// Which part of syndrome extraction a fault belongs to: labels for the hotspot analysis (scalerqec.Analysis.hotspot).
#pragma once
#include <cstdint>
#include <vector>

#include "clifford.hpp"

namespace noiselabel {

// An ancilla qubit collects a parity of data qubits by gates between data and ancilla ("syndrome gates") and is then
// measured. One such cycle of an ancilla ends with its measurement or its next reset.
enum class NoiseType : uint8_t {
    DATA_QUBIT_ERROR,   // type 0: on a data qubit with no syndrome gate ahead, or before the first one of the circuit
    GHOST_ERROR,        // type I: on a data qubit in between; the checks that are ahead, in this round or a later one, see it
    HOOK_ERROR,         // type II: on an ancilla with syndrome gates ahead in this cycle; can spread to data qubits
    MEASUREMENT_ERROR,  // type III: on an ancilla after its last syndrome gate of the cycle, or a flip of its result
};

const char* noise_type_name(NoiseType type);  // "data_qubit_error" and so on

struct NoiseLabel {
    int64_t noise_index;  // the fault site
    int64_t qubit;        // -1 for a flip of an MPAD result
    NoiseType type;
    bool is_data;
};

struct NoiseLabelMap {
    std::vector<NoiseLabel> labels;  // of every fault site
};

// Qubits 0 .. data_qubits - 1 are the data qubits, all others are ancillas.
NoiseLabelMap auto_label(const clifford::Circuit& circuit, uint32_t data_qubits);

}  // namespace noiselabel
