// A Stim circuit as the list of operations that fault propagation needs, and the places where faults can happen.
//
// This is the first core of ScaLERQEC (Python module scalerqec.qepg). It is kept as a second implementation that tests
// compare QEPG/engine with. So it shares no code with the engine, and it refuses what it cannot do.
#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace clifford {

struct Factor {  // one operator of a Pauli product
    uint32_t qubit;
    char pauli;  // 'X', 'Y' or 'Z'
};

struct Operation {
    enum Kind : uint8_t {
        kQuarterTurn,  // exp(-i pi/4 P) for the Pauli product P: an error that anticommutes with P is multiplied by P.
                       // Every Clifford gate is a sequence of these, up to Pauli gates, which do nothing to an error.
        kMeasurement,  // of a Pauli product (the identity for MPAD and heralds); `index` is the number of the result
        kReset,        // of one qubit, to the +1 eigenstate of its factor
        kFeedback,     // the Pauli product is applied if measurement result `index` is 1
        kDetector,     // number `index`, the parity of `records`
        kObservable,   // number `index`: the results `records` and the Pauli product join it
        kSite,         // fault site `index`
    };
    Kind kind;
    uint32_t line;  // of the text
    uint32_t index;
    uint32_t factors, records;  // where its own end in Circuit; see factors_of, records_of
};

// A place where an error can happen: an X, Y or Z error on `qubit`. Or, if `record` is not kNone, a flip of that
// measurement result alone; it is called an X error, and nothing else can happen there.
struct Site {
    static constexpr uint32_t kNone = UINT32_MAX;
    uint32_t line;
    uint32_t qubit;  // kNone for MPAD
    uint32_t record = kNone;
};

// Independent noise channels, each with exclusive outcomes; what their probabilities lack to 1 is "nothing happens".
struct Law {
    std::vector<uint32_t> channels{0};  // channel c has the outcomes channels[c] .. channels[c + 1] - 1
    std::vector<uint32_t> outcomes{0};  // outcome k has the events outcomes[k] .. outcomes[k + 1] - 1
    std::vector<double> probability;    // of outcome k
    std::vector<uint32_t> events;       // 4 * site + (1, 2, 3 for an X, Y, Z error)

    void outcome(double p) {  // ends the outcome that consists of the events added since the last call
        probability.push_back(p);
        outcomes.push_back(static_cast<uint32_t>(events.size()));
    }
    void channel() { channels.push_back(static_cast<uint32_t>(probability.size())); }  // ends a channel, likewise
};

struct Circuit {
    std::vector<Operation> operations;  // in execution order, REPEAT unrolled
    std::vector<Factor> factors;
    std::vector<uint32_t> records;
    uint32_t qubits = 0;             // largest qubit number + 1
    uint32_t measurements = 0;
    uint32_t detectors = 0;
    uint32_t observables = 0;            // largest observable number + 1
    std::vector<uint32_t> declared;      // the numbers in OBSERVABLE_INCLUDE, sorted, each once
    std::vector<Site> sites;
    bool noisy = false;                  // the text has noise: the sites are its targets, and `law` is their noise.
    Law law;                             // Otherwise there is a site before every operand of a gate or measurement.
    std::string not_uniform;             // the first noise that is not DEPOLARIZE1 with one rate everywhere, or empty

    std::span<const Factor> factors_of(size_t op) const {
        const size_t begin = op ? operations[op - 1].factors : 0;
        return {factors.data() + begin, operations[op].factors - begin};
    }
    std::span<const uint32_t> records_of(size_t op) const {
        const size_t begin = op ? operations[op - 1].records : 0;
        return {records.data() + begin, operations[op].records - begin};
    }
};

// Reads circuit text in Stim's language: all Clifford gates, measurements, resets and Pauli noise channels of Stim 1.15,
// classically controlled Paulis, REPEAT, tags, comments. Throws std::invalid_argument, with the line number, for
// everything else.
Circuit parse(std::string_view text);

}  // namespace clifford
