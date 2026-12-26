// Tests of QEPG/src without Python, to be run with the address and undefined behaviour sanitizers. The physics (every
// gate, every fault) is compared with Stim in tests/test_qepg.
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include "LERcalculator.hpp"
#include "hotspot.hpp"

using clifford::Circuit;
using clifford::parse;
using QEPG::Graph;
using QEPG::Outputs;

void require(bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("failed: " + what);
}

void must_refuse(const std::string& text, const std::string& reason) {
    try {
        Graph(parse(text));
    } catch (const std::invalid_argument& e) {
        require(std::string(e.what()).find(reason) != std::string::npos, "message '" + std::string(e.what()) + "' for: " + text);
        return;
    }
    throw std::runtime_error("accepted: " + text);
}

Outputs flips(const Graph& graph, uint32_t site, uint32_t error) {
    Outputs out;
    graph.for_each_flip(4 * site + error, [&](uint32_t bit) { QEPG::flip(out, std::array{bit}); });
    return out;
}

const std::string kRepetition =  // distance 3, three rounds; qubits 0, 1, 2 are data
    "R 0 1 2 3 4\n"
    "REPEAT 3 {\n    CX 0 3 1 4\n    CX 1 3 2 4\n    MR 3 4\n    DETECTOR(0) rec[-2]\n    DETECTOR(1) rec[-1]\n}\n"
    "M 0 1 2\nOBSERVABLE_INCLUDE(0) rec[-1]  # rec[-2] would do as well\n";

void test_parser() {
    must_refuse("H 0\nFOO 1", "line 2: unknown instruction FOO");
    must_refuse("M 0\nDETECTOR rec[-2]", "line 2");
    must_refuse("M 0\n\nDETECTOR rec[0]", "line 3");
    must_refuse("CX 0", "pairs");
    must_refuse("CX 0 0", "different");
    must_refuse("H 16777216", "too large");
    must_refuse("H 99999999999999999999999999", "too large");
    must_refuse("REPEAT 2 {\nH 0\n", "line 1");
    must_refuse("H 0\n}", "line 2");
    must_refuse("REPEAT 0 {\n}", "REPEAT 0");
    must_refuse("REPEAT 1000000000000000 {\nH 0\n}", "100 million");
    must_refuse("X_ERROR(1.5) 0", "probabilities");
    must_refuse("X_ERROR(nan) 0", "expected a number, found 'n'");
    must_refuse("X_ERROR(1e999) 0", "out of range");
    must_refuse("PAULI_CHANNEL_1(0.5, 0.5, 0.5) 0", "sum above 1");
    must_refuse("MPP X0*Z0", "Hermitian");
    must_refuse("ELSE_CORRELATED_ERROR(0.1) X0", "does not follow");
    must_refuse(std::string("H 0\0", 4), "expected a space, found the byte 0");
    must_refuse("\n\xef\xbb\xbfH 0", "line 2: expected an instruction, found the byte 239");
    must_refuse("H[tag 0", "']'");
    must_refuse("R 0\nH 0\nM 0\nDETECTOR rec[-1]", "detector 0 is random even without noise: it anticommutes with the reset in line 1");
    must_refuse("MX 0\nOBSERVABLE_INCLUDE(2) rec[-1]", "observable 2 is random");
    must_refuse("MX 0\nR 0\nDETECTOR rec[-1]", "detector 0 is random");
    std::string deep;
    for (int i = 0; i < 200; i++) deep += "REPEAT 1 {\n";
    must_refuse(deep, "nested");

    for (const char* text : {"", "\n\r\n  # a comment", "TICK\nQUBIT_COORDS(1, 2) 7\nSHIFT_COORDS(0, 0, 1)"})
        require(parse(text).sites.empty(), "circuits without fault sites");
    const Circuit c = parse("r 0 1\r\nREPEAT 2 {\r\n  repeat 3 {\n h[a # b] 0 # c\n }\n}\nCNOT 0 1 1 0\nMR !0 1\nDETECTOR rec[-1] rec[-1]\nOBSERVABLE_INCLUDE(5) rec[-1]");
    require(c.sites.size() == 6 + 4 + 2, "sites of a circuit without noise");
    require(c.sites[6].line == 7 && c.sites[6].qubit == 0, "line numbers with CRLF");
    require(c.qubits == 2 && c.measurements == 2 && c.detectors == 1 && c.observables == 6, "counts");
    const Circuit noisy = parse("H 0\nDEPOLARIZE1(0.25) 0 1\nH 1\n");
    require(noisy.noisy && noisy.sites.size() == 2 && noisy.law.probability.size() == 6 && noisy.not_uniform.empty(), "sites of a noisy circuit");
    require(parse("DEPOLARIZE1(0.25) 0\nM(0.1) 0").not_uniform == "M in line 2", "noise that is not uniform");
}

// Broken text must end in an exception, never in anything worse.
void test_parser_on_broken_text() {
    const std::string text = kRepetition + "MPP(0.1) X0*X1 !Z2\nCX rec[-1] 3 sweep[2] 1\nE(0.1) X0 Y1\nELSE_CORRELATED_ERROR(0.2) Z2\nSPP X0*Y1\nHERALDED_ERASE(0.01) 2\n";
    const std::string letters = std::string(" \n#()[]{}*!-.0123456789XZrecREPEATM\t,\r\xe9") + '\0';
    SAMPLE::Stream random(1, 0);
    int accepted = 0;
    for (int trial = 0; trial < 20000; trial++) {
        std::string broken = text;
        for (uint64_t k = 0; k <= random.below(3); k++) {
            const size_t at = random.below(broken.size()), length = random.below(8);
            if (random.below(2)) broken.erase(at, length);
            else broken[at] = letters[random.below(letters.size())];
        }
        try {
            Graph graph(parse(broken));
            accepted++;
        } catch (const std::invalid_argument& e) {
            for (const char* c = e.what(); *c; c++) require(*c >= ' ' && *c < 127, "messages are plain text");
        }
    }
    require(accepted > 100 && accepted < 15000, "some broken texts are still circuits");
}

void test_graph() {
    const Graph one(parse("R 0 1\nH 0\nCX 0 1\nMXX 0 1\nMZZ 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(3) rec[-1]"));
    // Sites: H 0, CX 0, CX 1, MXX 0, MXX 1, MZZ 0, MZZ 1. Detector 0 is XX, detector 1 and output 2 + 3 are ZZ.
    require(flips(one, 0, 1) == Outputs{0} && flips(one, 0, 3).empty(), "error before H");
    require(flips(one, 1, 1).empty() && flips(one, 1, 3) == Outputs{0}, "error on a control");
    require(flips(one, 2, 1) == Outputs{1, 5} && flips(one, 2, 3).empty(), "error on a target");
    require(flips(one, 3, 1) == Outputs{1, 5} && flips(one, 3, 2) == Outputs{0, 1, 5} && flips(one, 3, 3) == Outputs{0}, "error before MXX");
    require(flips(one, 5, 1) == Outputs{1, 5} && flips(one, 5, 3).empty(), "error between the measurements");

    const Graph feedback(parse("R 0 1\nX_ERROR(0.1) 0\nM(0.2) 0\nCX rec[-1] 1\nM 1\nDETECTOR rec[-1]"));
    require(flips(feedback, 0, 1) == Outputs{0} && flips(feedback, 1, 1) == Outputs{0}, "feedback carries an error");
    const Graph pauli(parse("RX 0\nZ_ERROR(0.1) 0\nOBSERVABLE_INCLUDE(0) X0"));
    require(flips(pauli, 0, 3) == Outputs{0} && flips(pauli, 0, 1).empty(), "Pauli operator as an observable");
}

template <class Faults>
std::map<SAMPLE::Events, int> histogram(Faults&& faults, int shots) {
    std::map<SAMPLE::Events, int> count;
    SAMPLE::Events events;
    for (int s = 0; s < shots; s++) {
        SAMPLE::Stream stream(5, static_cast<uint64_t>(s));
        faults.draw(stream, events);
        std::sort(events.begin(), events.end());
        count[events]++;
    }
    return count;
}

void near(int count, double expected, const std::string& what) {
    require(std::abs(count - expected) < 5 * std::sqrt(expected) + 1, what + ": " + std::to_string(count) + " instead of " + std::to_string(expected));
}

void test_samplers() {
    const auto pairs = histogram(SAMPLE::FixedWeight(4, 2), 54000);
    require(pairs.size() == 54, "6 pairs of 4 sites with 9 errors each");
    for (const auto& [events, count] : pairs) near(count, 1000, "faults of weight 2");
    require(histogram(SAMPLE::FixedWeight(3, 0), 10).begin()->first.empty(), "weight 0");
    for (const auto& [events, count] : histogram(SAMPLE::FixedWeight(3, 3), 27000)) near(count, 1000, "all sites");

    const Circuit c = parse("PAULI_CHANNEL_1(0.5, 0, 0.5) 0\nX_ERROR(0.25) 1\nM(1) 2\nX_ERROR(0) 0");
    require(c.law.channels.size() == 5 && c.law.probability.size() == 4, "a law with certain and impossible faults");
    const auto shots = histogram(SAMPLE::Independent(c.law), 80000);
    require(shots.size() == 4, "certain faults happen, impossible ones do not");
    near(shots.at({1, 5, 9}), 10000, "X0 X1 and a flip");
    near(shots.at({1, 9}), 30000, "X0 and a flip");
    near(shots.at({3, 5, 9}), 10000, "Z0 X1 and a flip");
    require(histogram(SAMPLE::Independent(clifford::Law{}), 10).size() == 1, "no noise");
    // An error without targets is no fault, but the next one of its chain only happens if it did not.
    const Circuit chain = parse("E(0.25)\nELSE_CORRELATED_ERROR(0.5) X0\nE(1)");
    require(chain.law.probability == std::vector<double>{0.375} && chain.sites.size() == 1, "correlated errors without targets");
    near(histogram(SAMPLE::Independent(chain.law), 80000).at({1}), 30000, "the second error of a chain");

    int count[3] = {};
    SAMPLE::Stream stream(3, 4);
    for (int i = 0; i < 300000; i++) count[stream.below(3)]++;
    for (int n : count) near(n, 100000, "Stream::below");
}

void test_output() {
    for (uint32_t detectors : {0u, 1u, 63u, 64u, 65u, 128u, 129u}) {
        std::string text = "R 0\nM 0\n";
        for (uint32_t i = 0; i < detectors; i++) text += "DETECTOR rec[-1]\n";
        const Graph graph(parse(text + "OBSERVABLE_INCLUDE(0) rec[-1]"));
        std::vector<uint8_t> bytes(200 * (detectors + 1), 7);
        const LERcalculator::Output out{bytes.data(), detectors + 1, bytes.data() + detectors, detectors + 1};
        SAMPLE::Independent faults(LERcalculator::uniform_law(graph.circuit(), 0.75));
        LERcalculator::sample(graph, faults, 9, 0, 200, out);
        size_t ones = 0;
        for (size_t s = 0; s < 200; s++)
            for (size_t i = 0; i <= detectors; i++) {
                require(bytes[s * (detectors + 1) + i] == bytes[s * (detectors + 1)] && bytes[s * (detectors + 1)] < 2, "all outputs of a shot are equal");
                ones += bytes[s * (detectors + 1) + i];
            }
        near(static_cast<int>(ones / (detectors + 1)), 100, "rate of the output");
    }
    const Graph empty(parse(""));
    uint8_t observable = 7;
    SAMPLE::FixedWeight none(0, 0);
    LERcalculator::sample(empty, none, 1, 0, 1, {nullptr, 0, &observable, 1});
    require(observable == 0, "circuit without fault sites");
}

void test_labels() {
    std::array<int, 4> count{};
    for (const auto& label : noiselabel::auto_label(parse(kRepetition), 3).labels) count[static_cast<size_t>(label.type)]++;
    require(count == std::array<int, 4>{4, 11, 12, 6}, "labels of a repetition code with three rounds");
}

int main() {
    try {
        test_parser();
        test_parser_on_broken_text();
        test_graph();
        test_samplers();
        test_output();
        test_labels();
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    std::cout << "QEPG/src: all checks passed\n";
}
