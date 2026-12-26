// Stim's circuit language, parsed, together with the non-Clifford and leakage instructions of
// Clifft's dialect of it. Each consumer rejects the instructions that it does not support.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace scaler {

enum class Op : uint8_t {
    kUnitary,  // a gate of scaler_gates.h
    kPauliProductS,  // SPP, SPP_DAG
    kMeasure,        // M, MX, MY
    kReset,          // R, RX, RY
    kMeasureReset,   // MR, MRX, MRY
    kMeasurePair,    // MXX, MYY, MZZ
    kMeasureProduct,  // MPP
    kMeasurePad,     // MPAD
    kXError, kYError, kZError,
    kDepolarize1, kDepolarize2,
    kPauliChannel1, kPauliChannel2,
    kCorrelatedError, kElseCorrelatedError,
    kHeraldedErase, kHeraldedPauliChannel1,
    kIgnoredNoise,  // I_ERROR, II_ERROR
    kDetector, kObservableInclude,
    kAnnotation,  // TICK, QUBIT_COORDS, SHIFT_COORDS
    kRepeat,
    // Clifft's dialect. Rotations are exp(-i pi angle P / 2) with `angle` in half turns; T is angle 1/4.
    kRotation,         // T, T_DAG, R_X, R_Y, R_Z: about `basis` of each target
    kRotationPair,     // R_XX, R_YY, R_ZZ: about `basis` on both qubits of each pair
    kRotationProduct,  // TPP, TPP_DAG, R_PAULI: about each Pauli product
    kControlledH,      // CH
    kToffoli,          // CCX, CCZ
    kLeakage, kLeakageInteraction, kLevelTransition,
    kHeraldLeakage,    // HERALD_LEAKAGE_EVENT: records whether each target is leaked
};

struct Target {
    enum Kind : uint8_t { kQubit, kPauli, kRecord, kSweep, kPad };
    Kind kind = kQubit;
    char pauli = 0;         // X, Y or Z for kPauli
    bool inverted = false;  // written with '!'
    bool joined = false;    // written with '*' between this target and the next one
    uint32_t value = 0;     // qubit; k for rec[-k]; bit for sweep[k]; 0 or 1 for kPad
};

struct Instruction {
    Op op = Op::kAnnotation;
    std::string name;            // Stim's canonical name: CX rather than CNOT or ZCX
    int gate = -1;               // index into scaler_gates for kUnitary
    char basis = 'Z';            // for measurements, resets and rotations
    double angle = 0;            // for rotations, in half turns
    std::string tag;             // NAME[tag]
    std::vector<double> args;    // NAME(args)
    std::vector<Target> targets;
    uint64_t repeat = 1;         // kRepeat: how often to run `body`
    std::vector<Instruction> body;
    uint32_t line = 0;

    double arg(size_t i = 0) const { return i < args.size() ? args[i] : 0.0; }
};

// Reads the text as Stim 1.15 does. Throws std::invalid_argument with the line number if it is malformed: checks
// everything that one line shows by itself, such as names, argument counts and ranges, target kinds and pairing.
// The differences from Stim are on purpose:
//   * rejected here, but by Stim only when it samples: a classical bit on the wrong side of a gate, a Pauli product
//     that is not Hermitian (X0*Z0), and rec[-0] (Stim never notices it in CZ rec[-0] rec[-1], which does nothing);
//   * rejected here, ignored by Stim: arguments of REPEAT, a stray '*' in E and ELSE_CORRELATED_ERROR, '!' on only one of two
//     equal targets of a pair;
//   * REPEAT blocks nested deeper than 100, observable numbers from 2^24 on and arguments that underflow are rejected;
//   * arguments with more than 63 characters are read, while Stim rejects them;
//   * a tag that is still open at the end of the text is an error (Stim does not return).
// An empty argument is 0, as in Stim: X_ERROR() 0 has probability 0. The other instructions follow the same rules.
std::vector<Instruction> parse_circuit(std::string_view text);

struct CircuitCounts {
    uint64_t qubits = 0;  // largest qubit number + 1
    uint64_t measurements = 0;
    uint64_t detectors = 0;
    uint64_t observables = 0;  // largest observable number + 1
    uint64_t operations = 0;   // instructions, targets and rounds of REPEAT, all unrolled: the length of a pass over the circuit
};
// Throws if there are more than 2^28 operations. Simulating them would take too much time and memory; below that, none of
// the numbers above needs more than 32 bits.
CircuitCounts count(const std::vector<Instruction>& circuit);

// The number of measurement results that one instruction appends to the record (all rounds, for REPEAT).
uint64_t measurements_of(const Instruction& instruction);

}  // namespace scaler
