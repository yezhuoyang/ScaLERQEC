// Runs the C++ engine without Python, so that address, undefined-behaviour and thread sanitizers see
// all of its code. The laws of the samplers, the decoder and the chains are tested in tests/test_engine; here the point is memory
// safety, independence of threads, and that broken input is refused and never crashes.
//     engine_tests [circuit files ...]
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include "bposd.hpp"
#include "checked.hpp"
#include "compile.hpp"
#include "leakage.hpp"
#include "mixer.hpp"
#include "nearclifford.hpp"
#include "parallel.hpp"
#include "sampler.hpp"
#include "sectors.hpp"
#include "walks.hpp"

using namespace scaler;

namespace {

std::mt19937_64 rng(20261223);
uint64_t below(uint64_t n) { return rng() % n; }
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("failed: " + what);
}

// Every item is done once, with one state per thread, and an error in any thread reaches the caller.
void exercise_parallel_for() {
    for (const unsigned threads : {0u, 1u, 2u, 7u}) {
        for (const uint64_t items : {0, 1, 2, 5, 1000}) {
            std::vector<std::atomic<int>> done(items);
            std::atomic<unsigned> states{0};
            parallel_for(items, threads, [&] { return states++; }, [&](unsigned& state, uint64_t i) {
                state++;
                done[i]++;
            });
            for (const auto& times : done) require(times == 1, "every item is done once");
            require(threads == 0 || states <= threads, "not more threads than asked for");
        }
        for (const uint64_t bad : {0, 3, 99}) {
            bool seen = false;
            try {
                parallel_for(100, threads, [] { return 0; }, [&](int, uint64_t i) {
                    if (i == bad) throw std::domain_error("bad item");
                });
            } catch (const std::domain_error&) {
                seen = true;
            }
            require(seen, "errors reach the caller");
        }
    }
    std::set<std::thread::id> threads;
    std::mutex mutex;
    parallel_for(60, 0, [] { return 0; }, [&](int, uint64_t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        std::lock_guard lock(mutex);
        threads.insert(std::this_thread::get_id());
    });
    require(threads.size() > 1 || std::thread::hardware_concurrency() < 2, "slow items are shared by several threads");

    between_items = [] { throw std::domain_error("stop"); };  // as after Ctrl-C
    for (const unsigned used : {0u, 1u, 3u}) {
        std::atomic<int> done{0};
        bool stopped = false;
        try {
            parallel_for(1000, used, [] { return 0; }, [&](int, uint64_t) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                done++;
            });
        } catch (const std::domain_error&) {
            stopped = true;
        }
        require(stopped && done < 1000, "the caller can stop the work");
    }
    between_items = [] {};
}

BitSets random_sets(size_t sets, uint32_t bits, size_t largest) {
    BitSets s;
    for (size_t i = 0; i < sets; i++) {
        for (size_t k = bits ? below(largest + 1) : 0; k > 0; k--) s.bits.push_back(static_cast<uint32_t>(below(bits)));
        s.start.push_back(s.bits.size());
    }
    return s;
}

FaultTable random_table() {
    FaultTable t;
    t.detectors = static_cast<uint32_t>(below(200));
    t.observables = static_cast<uint32_t>(below(70));
    const uint32_t bits = t.detectors + t.observables;
    const size_t columns = below(3) ? below(300) : below(6000);
    t.columns = random_sets(columns, bits, 1 + below(9));
    t.groups = static_cast<uint32_t>(below(5));
    const double scale = std::pow(10.0, -static_cast<double>(below(7)));
    for (size_t c = 0; c < columns; c++) {
        t.rate.push_back(below(10) ? scale * static_cast<double>(1 + below(1000)) / 1000 : 0.0);
        t.group.push_back(static_cast<uint32_t>(below(t.groups + 1)));
    }
    t.coins = random_sets(below(6), bits, 4);
    t.constant = random_sets(1, bits, 5).bits;
    return t;
}

// Shots that Sampler fills step by step, because they are long: the same columns in every period, but for a few rates.
FaultTable long_table() {
    FaultTable t;
    t.detectors = static_cast<uint32_t>(4000 + below(6000));
    t.observables = static_cast<uint32_t>(below(70));
    const uint32_t period = static_cast<uint32_t>(64 * (1 + below(10)));
    const BitSets shape = random_sets(1 + below(60), period + static_cast<uint32_t>(below(600)), 5);
    for (uint32_t from = 0; from < t.detectors; from += period)
        for (size_t c = 0; c < shape.size(); c++) {
            for (uint64_t i = shape.start[c]; i < shape.start[c + 1]; i++)
                if (from + shape.bits[i] < t.detectors) t.columns.bits.push_back(from + shape.bits[i]);
            if (t.observables && c % 7 == 0) t.columns.bits.push_back(t.detectors + static_cast<uint32_t>(c) % t.observables);
            t.columns.start.push_back(t.columns.bits.size());
            t.rate.push_back((below(500) ? 1e-3 : 2e-3) * static_cast<double>(1 + c % 5));
            t.group.push_back(0);
        }
    const uint32_t bits = t.detectors + t.observables;
    if (below(6) == 0) t.group.front() = t.group.back() = t.groups = 1;
    if (below(6) == 0) t.coins = random_sets(3, bits, 4);
    if (below(6) == 0) t.constant = random_sets(1, bits, 5).bits;
    return t;
}

// All ways to get the same shots must agree, with one thread and with several.
void exercise(const FaultTable& table) {
    const Sampler sampler(table);
    const Layout& l = sampler.layout();
    const uint64_t shots = 1 + below(3000), first = below(3) * sampler.chunk_shots(), seed = rng();
    std::vector<uint64_t> a(shots * l.words, ~uint64_t{0}), b(shots * l.words);
    sampler.rows(seed, first, shots, a.data(), 1);
    sampler.rows(seed, first, shots, b.data(), 4);
    require(a == b, "rows depend on threads");
    std::vector<uint8_t> det(shots * l.det_bytes), obs(shots * l.obs_bytes);
    sampler.bytes(seed, first, shots, det.data(), obs.data(), 3);
    std::vector<uint64_t> kept;
    for (uint64_t s = 0; s < shots; s++) {
        const auto* row = reinterpret_cast<const uint8_t*>(a.data() + s * l.words);
        require(std::equal(row, row + l.det_bytes, det.data() + s * l.det_bytes), "bytes: detectors");
        require(std::equal(row + l.det_bytes, row + l.det_bytes + l.obs_bytes, obs.data() + s * l.obs_bytes), "bytes: observables");
        bool any = false;
        for (uint32_t w = 0; w < l.words; w++) any |= a[s * l.words + w] != 0;
        if (any) kept.insert(kept.end(), a.begin() + s * l.words, a.begin() + (s + 1) * l.words);
    }
    require(sampler.nonzero_rows(seed, first, shots, 2) == kept, "nonzero_rows");

    if (table.rate.empty()) return;
    std::vector<double> draw(table.rate);
    for (double& r : draw)
        if (r > 0) r *= static_cast<double>(1 + below(20)) / 10;
    double total = 0;
    for (double r : table.rate) total += r;
    if (total == 0) return;
    for (const std::vector<double>& rates : {std::vector<double>{}, draw}) {
        const EventSampler events(table, rates);
        std::vector<uint32_t> counts(1 + below(2000));
        uint64_t sum = 0;
        for (uint32_t& c : counts) sum += c = static_cast<uint32_t>(below(4) ? below(6) : below(100));
        std::vector<uint32_t> drawn(sum);
        std::vector<double> ratio(counts.size());
        std::vector<uint64_t> x(counts.size() * l.words), y(x), z(x);
        events.sample(seed, counts, drawn.data(), ratio.data(), x.data(), 1);
        events.sample(seed, counts, nullptr, nullptr, y.data(), 4);
        require(x == y, "event sampler depends on threads or outputs");
        for (uint32_t c : drawn) require(c < table.rate.size() && table.rate[c] > 0, "impossible event");
        if (table.coins.size()) continue;  // coins come from another stream in render
        events.render(seed, counts, drawn, z.data(), 2);
        require(x == z, "render differs from sample");
    }
}

// Every kind of instruction that the compiler accepts.
const char* kCircuits[] = {
    "",
    "TICK",
    "DETECTOR\nOBSERVABLE_INCLUDE(3)",
    "M(0.1) 0 !1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]",
    "R 0 1 2\nX_ERROR(0.1) 0 1\nDEPOLARIZE1(0.2) 0 1 2\nCX 0 1 1 2\nDEPOLARIZE2(0.3) 0 1\nM 0 1 2\nDETECTOR(1, 2) rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-3]",
    "H 0\nCX 0 1\nMXX(0.01) 0 1\nMZZ 0 !1\nMYY 0 1\nMPP(0.1) X0*X1 !Z0*Z1\nDETECTOR rec[-1] rec[-4]\nDETECTOR rec[-2]",
    "PAULI_CHANNEL_1(0.1, 0.2, 0.7) 0\nPAULI_CHANNEL_2(0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.01,0.02,0.03,0.04,0.05,0.06) 0 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]",
    "E(0.2) X0 Z1\nELSE_CORRELATED_ERROR(0.5) Y0\nELSE_CORRELATED_ERROR(1) Z0 X1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]",
    "HERALDED_ERASE(0.3) 0 1\nHERALDED_PAULI_CHANNEL_1(0.1, 0.1, 0.1, 0.1) 1\nMPAD(0.2) 0 1\nM 0\nDETECTOR rec[-1] rec[-6]\nDETECTOR rec[-2]\nDETECTOR rec[-4]",
    "R 0\nREPEAT 5 {\n  X_ERROR(0.01) 0\n  REPEAT 3 {\n    S 0\n    MR(0.02) 0\n    CX rec[-1] 0\n  }\n  DETECTOR rec[-1] rec[-2]\n  SHIFT_COORDS(0, 1)\n}\nOBSERVABLE_INCLUDE(0) rec[-1]",
    "RX 0\nRY 1\nZ_ERROR(0.5) 0\nY_ERROR(0.75) 1\nMX 0\nMY !1\nMRX 0\nMRY 1\nDETECTOR rec[-3]\nDETECTOR rec[-4]\nOBSERVABLE_INCLUDE(0) X0 Z1",
    "DEPOLARIZE1(0) 0\nX_ERROR(0) 1\nPAULI_CHANNEL_1(0, 0, 0) 0\nPAULI_CHANNEL_1(0.1, 0, 0) 1\nPAULI_CHANNEL_1(0.2, 0, 0.3) 0\nDEPOLARIZE2(0) 0 1\nDEPOLARIZE1(0.75) 0\nM(0) 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]",
};

// Circuits with leakage. Both of the samplers below accept them.
const char* kLeaky[] = {
    "R 0 1 2\nLEAKAGE(0.3) 0 1\nLEVEL_TRANSITION[some] 0\nCX 0 1 1 2\nLEAKAGE_INTERACTION(0.1, 0.1, 0.1, 0.2) 0 1\nHERALD_LEAKAGE_EVENT 0 1\nM 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-4]",
    "H 0\nCX 0 1\nLEAKAGE(0.5) 0 1\nLEVEL_TRANSITION[zero] 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
    "R 0 1\nREPEAT 20 {\n  H 0\n  LEAKAGE(0.05) 0 1\n  DEPOLARIZE1(0.01) 0 1\n  SPP X0*Z1\n  SQRT_XX 0 1\n  MR(0.01) 0\n  CX rec[-1] 1\n  DETECTOR rec[-1]\n}\nMX 1\nOBSERVABLE_INCLUDE(1) rec[-1]",
    "LEAKAGE(1) 0\nX_ERROR(1) 1\nE(0.2) X1 Z2\nELSE_CORRELATED_ERROR(0.5) Y0\nLEVEL_TRANSITION[some] 0 1 2\nMR 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nDETECTOR rec[-3]",
};
const char* kRotations[] = {
    "RX 0\nT 0\nCX 0 1\nR_Z(0.3) 1\nR_XX(0.1) 0 1\nTPP X0*Y1\nR_PAULI(0.7) Z0*Z1*X2\nT_DAG 2\nDEPOLARIZE1(0.1) 0 1 2\nMX 0\nM(0.01) 1 2\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-3]",
    "H 0 1 2\nMPP X0*X1 Z1*Z2\nCCX 0 1 2\nLEAKAGE(0.2) 0\nCCZ 0 1 2\nCH 0 1\nLEVEL_TRANSITION[some] 0\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-4]",
    "R 0 1\nREPEAT 6 {\n  H 0\n  T 0\n  CX 0 1\n  MR 1\n  CX rec[-1] 0\n  Z_ERROR(0.05) 0\n}\nMX 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]",
};

// Seeds and threads must not matter, and render must repeat what sample_events drew.
template <class S>
void exercise_events(const S& sampler, const std::vector<uint64_t>& seeds, uint64_t seed) {
    std::vector<uint32_t> counts(seeds.size());
    uint64_t sum = 0;
    if (sampler.total_draw_rate() > 0)
        for (uint32_t& c : counts) sum += c = static_cast<uint32_t>(below(5));
    std::vector<uint32_t> events(sum), again(sum);
    std::vector<double> ratio(counts.size());
    std::vector<uint64_t> x(counts.size() * sampler.layout().words), y(x), z(x);
    sampler.sample_events(seed, counts, events.data(), ratio.data(), x.data(), 1);
    sampler.sample_events(seed, counts, again.data(), ratio.data(), y.data(), 4);
    require(x == y && events == again, "sample_events depends on threads");
    sampler.render(counts, events, seeds, z.data(), 3);
    require(x == z, "render differs from sample_events");
}

void run_leakage(const std::string& text) {
    const LeakageSampler sampler(text, {{"zero", {1, 0}}, {"some", {0.3, 0.5}}}, below(2) ? 0.5 : 0.8);
    const Layout& l = sampler.layout();
    const uint64_t shots = 1 + (below(20) ? below(100) : below(3000)), first = below(3) * sampler.chunk_shots(), seed = rng();
    std::vector<uint8_t> det(shots * l.det_bytes, 255), obs(shots * l.obs_bytes, 255), det4(det.size()), obs4(obs.size());
    sampler.bytes(seed, first, shots, det.data(), obs.data(), 1);
    sampler.bytes(seed, first, shots, det4.data(), obs4.data(), 4);
    require(det == det4 && obs == obs4, "leakage: bytes depend on threads");
    exercise_events(sampler, LeakageSampler::shot_seeds(seed, 1 + (below(20) ? below(100) : below(3000))), seed);
}

void run_near_clifford(const std::string& text) {
    std::vector<std::vector<double>> some(5, std::vector<double>(5));
    some[0][2] = some[0][3] = 0.3, some[1][2] = some[1][3] = 0.5, some[3][1] = 0.1, some[4][2] = 0.05;
    std::vector<std::vector<double>> zero(5, std::vector<double>(5));
    zero[0][2] = zero[0][3] = 1;
    NearCliffordSampler::Options options;
    options.transitions = {{"some", some}, {"zero", zero}};
    options.leaked_readout = {0.5, 0.9, 0.1};
    if (below(2)) options.postselect_detectors = {0};
    const bool leaks = text.find("LEAKAGE") != std::string::npos || text.find("LEVEL_TRANSITION") != std::string::npos;
    if (!leaks && below(4)) options.defer = true;
    const NearCliffordSampler sampler(text, options);
    const Layout& l = sampler.layout();
    const uint64_t shots = 1 + below(300), first = below(3) * sampler.chunk_shots(), seed = rng();
    std::vector<uint8_t> rec(shots * ((sampler.records() + 7) / 8), 255), det(shots * l.det_bytes, 255), obs(shots * l.obs_bytes, 255);
    std::vector<uint8_t> rec4(rec.size()), det4(det.size()), obs4(obs.size());
    sampler.bytes(seed, first, shots, rec.data(), det.data(), obs.data(), 1);
    sampler.bytes(seed, first, shots, rec4.data(), det4.data(), obs4.data(), 4);
    require(rec == rec4 && det == det4 && obs == obs4, "near-Clifford: bytes depend on threads");
    const std::vector<uint64_t> seeds = NearCliffordSampler::shot_seeds(seed, 0, 1 + below(300));
    exercise_events(sampler, seeds, seed);
    std::vector<uint64_t> fast(seeds.size() * l.words), slow(fast);
    const std::vector<uint32_t> none(seeds.size());
    sampler.render(none, {}, seeds, fast.data(), 2);
    sampler.render(none, {}, seeds, slow.data(), 2, true);
    require(fast == slow, "near-Clifford: the two algorithms differ");
    for (uint32_t e = 0; e < sampler.events().size(); e++) require(!sampler.describe(e).empty(), "description");
    if (leaks) return;
    const NearCliffordSampler::Paths paths = sampler.paths();
    require(paths.start.size() == sampler.events().size() + paths.angle.size() + 1 && paths.start.back() == paths.bits.size() && paths.place.size() == paths.angle.size(), "paths: sizes");
    for (uint32_t bit : paths.bits) require(bit < sampler.record_offset() + paths.angle.size(), "paths: a bit that does not exist");
    if (!options.postselect_detectors.empty() || sampler.detectors() + sampler.observables() == 0 || sampler.events().empty()) return;
    std::vector<uint32_t> bits;
    for (uint32_t d = 0; d < sampler.detectors(); d++) bits.push_back(d);
    for (uint32_t k = 0; k < sampler.observables(); k++) bits.push_back(static_cast<uint32_t>(8 * l.det_bytes) + k);
    const uint32_t event = static_cast<uint32_t>(below(sampler.events().size()));
    const std::vector<uint32_t> counts(4, 1), same(4, event);
    const std::vector<uint64_t> four{1, 2, 3, 4};
    std::vector<uint8_t> values(4 * bits.size());
    for (uint8_t& v : values) v = static_cast<uint8_t>(below(2));
    const std::vector<double> chance = sampler.chance(counts, same, four, bits, values, 1);
    require(chance == sampler.chance(counts, same, four, bits, values, 3), "chance depends on the threads");
    for (double p : chance) require(p >= 0 && p <= 1 + 1e-9, "chance is a probability");
}

void run_circuit(const std::string& text) {
    const std::vector<Instruction> circuit = parse_circuit(text);
    const FaultTable merged = compile(circuit);
    Sites sites;
    const FaultTable single = compile(circuit, Columns::kOutcomes, &sites);
    require(sites.line.size() == single.rate.size() && sites.qubits.size() == single.rate.size(), "sites");
    // The same faults as in `merged`, and no less of any, also where a channel has outcomes that never happen.
    Sites origins;
    const FaultTable shares = compile(circuit, Columns::kShares, &origins);
    require(origins.line.size() == shares.rate.size() && origins.qubits.size() == shares.rate.size(), "sites of shares");
    double all = 0, sum = 0;
    for (double rate : merged.rate) all += rate;
    for (double rate : shares.rate) require(std::isfinite(rate) && rate > 0, "a share is a rate"), sum += rate;
    require(std::abs(all - sum) <= 1e-9 * all, "the shares add up");
    exercise(merged);
    exercise(single);
}

double executed(const std::vector<Instruction>& block) {
    double n = 0;
    for (const Instruction& in : block) n += in.op == Op::kRepeat ? static_cast<double>(in.repeat) * (1 + executed(in.body)) : 1;
    return n;
}

// Damaged circuits must be refused with an exception or compile to something that runs.
size_t fuzz(const std::string& text, size_t rounds, void (*run)(const std::string&)) {
    static const std::string kPieces[] = {"rec[-1]", "rec[-99]", " ", "\n", "}", "REPEAT 2 {", "(", ")", ",", "!", "*", "X0", "4294967295", "-1", "1e400", "0.3", "nan", "[", "]", "#", "M", "CX 0 0", "sweep[1]"};
    size_t refused = 0;
    for (size_t r = 0; r < rounds; r++) {
        std::string s = text;
        for (size_t k = 1 + below(3); k > 0; k--) {
            const size_t at = below(s.size() + 1);
            if (below(2) && at < s.size()) s.erase(at, 1 + below(4));
            else s.insert(at, kPieces[below(std::size(kPieces))]);
        }
        try {
            const std::vector<Instruction> circuit = parse_circuit(s);
            const CircuitCounts size = count(circuit);
            // Huge qubit numbers and repeat counts are legal but slow: parsing them is enough.
            if (size.qubits > 1000 || size.observables > 1000 || executed(circuit) > 10000) continue;
            run(s);
        } catch (const std::invalid_argument&) {
            refused++;
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) + " in the damaged circuit\n" + s);
        }
    }
    return refused;
}

template <class F>
void require_refusal(const F& call, const std::string& what) {
    try {
        call();
    } catch (const std::invalid_argument& e) {
        require(std::string(e.what()).find(what) != std::string::npos, "the refusal \"" + std::string(e.what()) + "\" is about: " + what);
        return;
    }
    throw std::runtime_error("failed: refuse " + what);
}

// A decoder whose error j flips observable j, so that a prediction is a whole correction. It must explain its syndrome, and
// neither the generic code nor the threads nor the other shots of the batch may change it.
void exercise_bposd() {
    const uint32_t detectors = std::vector<uint32_t>{0, 1, 20, 63, 64, 65, 300}[below(7)];
    std::vector<std::set<uint32_t>> columns(detectors ? below(400) : 0);
    for (auto& column : columns)
        for (uint64_t k = 0; k <= below(6); k++) column.insert(static_cast<uint32_t>(below(detectors)));
    std::sort(columns.begin(), columns.end(), [](const auto& a, const auto& b) { return *a.begin() < *b.begin(); });
    const uint32_t errors = static_cast<uint32_t>(columns.size());
    BitSets sets;
    std::vector<double> p;
    for (uint32_t j = 0; j < errors; j++) {
        sets.bits.insert(sets.bits.end(), columns[j].begin(), columns[j].end());
        sets.bits.push_back(detectors + j);
        sets.start.push_back(sets.bits.size());
        p.push_back(below(5) ? 0.01 : static_cast<double>(1 + below(500)) / 1000);
    }
    BpOsd::Options options{{}, {}, static_cast<uint32_t>(below(30))};
    options.osd = static_cast<BpOsd::Osd>(below(3));
    if (options.osd == BpOsd::Osd::kExhaustive) options.order %= 8;
    for (uint64_t k = 0; k <= below(5); k++) {
        options.iterations.push_back(static_cast<uint32_t>(1 + below(20)));
        options.scale.push_back(static_cast<double>(below(11)) / 10);
    }
    const BpOsd decoder(detectors, errors, sets, p, options);
    options.avx2 = false;
    const BpOsd generic(detectors, errors, sets, p, options);

    const uint64_t shots = std::vector<uint64_t>{0, 1, 15, 17, 200, 1023, 1025}[below(7)];
    const size_t det_bytes = (detectors + 7) / 8, obs_bytes = (errors + 7) / 8;
    std::vector<uint8_t> det(shots * det_bytes), obs(shots * obs_bytes), again(shots * obs_bytes);
    const auto flip = [&](uint8_t* syndrome, uint32_t j) {
        for (const uint32_t d : columns[j]) syndrome[d / 8] ^= 1 << (d % 8);
    };
    for (uint64_t i = 0; i < shots && errors; i++)
        for (uint64_t k = below(30); k > 0; k--) flip(&det[i * det_bytes], static_cast<uint32_t>(below(errors)));
    decoder.decode(det.data(), obs.data(), shots, 1);
    generic.decode(det.data(), again.data(), shots, 3);
    require(obs == again, "bposd: the generic code or the threads change a prediction");
    std::vector<int64_t> weight(shots);
    decoder.decode(det.data(), again.data(), shots, 2, weight.data());
    require(obs == again, "bposd: asking for the weight changes a prediction");
    for (uint64_t i = 0; i < shots; i++) {
        for (uint32_t j = 0; j < errors; j++)
            if (obs[i * obs_bytes + j / 8] >> (j % 8) & 1) weight[i] -= std::lround((std::log1p(-p[j]) - std::log(p[j])) * 0x1p20);
        require(weight[i] == 0, "bposd: the weight is not that of the errors found");
    }
    std::fill(again.begin(), again.end(), uint8_t{0xff});
    for (uint64_t i = 0; i < shots; i += 1 + below(100)) {
        decoder.decode(det.data() + i * det_bytes, again.data() + i * obs_bytes, 1, 0);
        require(std::equal(obs.data() + i * obs_bytes, obs.data() + (i + 1) * obs_bytes, again.data() + i * obs_bytes), "bposd: the other shots change a prediction");
    }
    const auto explains = [&](const std::vector<uint8_t>& found, uint64_t i) {
        std::vector<uint8_t> rest(det.begin() + static_cast<std::ptrdiff_t>(i * det_bytes), det.begin() + static_cast<std::ptrdiff_t>((i + 1) * det_bytes));
        for (uint32_t j = 0; j < errors; j++)
            if (found[i * obs_bytes + j / 8] >> (j % 8) & 1) flip(rest.data(), j);
        return std::all_of(rest.begin(), rest.end(), [](uint8_t b) { return b == 0; });
    };
    for (uint64_t i = 0; i < shots; i++) require(explains(obs, i), "bposd: a correction does not explain its syndrome");
    options.osd = BpOsd::Osd::kNone;
    BpOsd(detectors, errors, sets, p, options).decode(det.data(), again.data(), shots, 1, weight.data());
    for (uint64_t i = 0; i < shots; i++) require(explains(again, i) == (weight[i] >= 0), "bposd: belief propagation alone must say when it has no solution");
    if (detectors % 8 && shots) {
        det.back() |= 0x80;
        require_refusal([&] { decoder.decode(det.data(), obs.data(), shots, 1); }, "shot " + std::to_string(shots - 1) + " has bits after the last detector");
    }
}

void refuse_bposd() {
    const auto build = [](std::vector<uint32_t> bits, std::vector<uint64_t> start, std::vector<double> p, BpOsd::Options options) {
        return BpOsd(3, 1, BitSets{std::move(start), std::move(bits)}, p, std::move(options));
    };
    const BpOsd::Options good{{8}, {0.8}, 20};
    const BpOsd decoder = build({0, 1, 3, 1}, {0, 3, 4}, {0.1, 0.5}, good);  // no error flips detector 2
    std::vector<uint8_t> det(3000), obs(3000);
    decoder.decode(det.data(), obs.data(), det.size(), 2);
    det[1500] = det[2999] = 4;
    for (const unsigned threads : {1u, 2u, 5u}) require_refusal([&] { decoder.decode(det.data(), obs.data(), det.size(), threads); }, "shot 1500");
    std::vector<int64_t> weight(det.size());
    decoder.decode(det.data(), obs.data(), det.size(), 2, weight.data());
    for (size_t i = 0; i < weight.size(); i++) require(weight[i] == (det[i] ? -1 : 0), "bposd: a shot that no errors explain must be marked, and only that one");
    require_refusal([&] { build({1, 0}, {0, 2}, {0.1}, good); }, "ascending order");
    require_refusal([&] { build({1, 1}, {0, 2}, {0.1}, good); }, "ascending order");
    require_refusal([&] { build({1, 4}, {0, 2}, {0.1}, good); }, "must exist");
    require_refusal([&] { build({1, 0}, {0, 1, 2}, {0.1, 0.1}, good); }, "sorted by their first detector");
    require_refusal([&] { build({3}, {0, 1}, {0.1}, good); }, "flip a detector");
    require_refusal([&] { build({1}, {0, 1}, {}, good); }, "needs a probability");
    for (const double p : {0.0, -0.1, 0.51, std::nan("")}) require_refusal([&] { build({1}, {0, 1}, {p}, good); }, "probability must be");
    require_refusal([&] { build({1}, {0, 1}, {0.1}, {{0}, {0.8}, 20}); }, "one iteration");
    require_refusal([&] { build({1}, {0, 1}, {0.1}, {{8}, {0.8, 1}, 20}); }, "every start needs");
    require_refusal([&] { build({1}, {0, 1}, {0.1}, {{}, {}, 20}); }, "one start");
    for (const double a : {-0.1, 1.1, std::nan("")}) require_refusal([&] { build({1}, {0, 1}, {0.1}, {{8}, {a}, 20}); }, "scale");
    require_refusal([&] { build({1}, {0, 1}, {0.1}, {{8}, {0.8}, 21, 0, false, BpOsd::Osd::kExhaustive}); }, "at most 20");
}

// Tables of chains for a random graph. The threads must not change them, whoever gets their memory must draw the same chains, and
// every chain that is drawn must be found again among its own faults.
void exercise_walks() {
    const auto nodes = static_cast<uint32_t>(below(12) ? 1 + below(40) : 300 + below(200)), longest = static_cast<uint32_t>(1 + below(nodes < 100 ? 4 : 2));
    const auto node = [&] { return static_cast<uint32_t>(below(nodes)); };
    // In half of the graphs all closed odd walks visit one node, the hub: every way between two others has a parity that follows from their sides.
    const uint32_t hub = below(2) ? node() : nodes;
    std::vector<uint8_t> side(nodes);
    for (uint8_t& s : side) s = static_cast<uint8_t>(below(2));
    const auto apart = [&](uint32_t u, uint32_t v) { return hub < nodes && u != hub && v != hub; };
    std::vector<uint32_t> first, second, weight;
    std::vector<uint8_t> parity;
    for (uint64_t e = 0, size = nodes + below(3 * nodes); e < size; e++) {
        first.push_back(static_cast<uint32_t>(e % nodes));
        second.push_back(e % nodes ? static_cast<uint32_t>(below(e % nodes)) : node());  // so the graph is connected
        weight.push_back(static_cast<uint32_t>(below(20) ? 5'000'000 + below(10'000'000) : below(1 << 24)));
        parity.push_back(static_cast<uint8_t>(apart(first.back(), second.back()) ? side[first.back()] ^ side[second.back()] : below(2)));
    }
    const Graph graph(nodes, first, second, weight, parity);
    Faults faults;
    const size_t size = 1 + below(below(12) ? 80 : 1500);
    for (size_t i = 0; i < size; i++) {
        const size_t e = below(first.size());
        faults.column.push_back(static_cast<uint32_t>(below(size)));
        faults.tail.push_back(below(3) ? first[e] : node());
        faults.head.push_back(below(3) ? second[e] : node());
        faults.share.push_back(1.0 / static_cast<double>(size));
    }
    faults.gain.resize(size), faults.parity.resize(size);
    explain(graph, faults.tail, faults.head, faults.gain.data(), faults.parity.data());
    for (size_t i = 0; i < size; i++)
        if (apart(faults.tail[i], faults.head[i])) faults.parity[i] = side[faults.tail[i]] ^ side[faults.head[i]];

    const uint32_t start = hub < nodes ? hub : node(), fine = static_cast<uint32_t>(1 + below(60));
    std::vector<int64_t> slack(2 * size_t{nodes}, kNever);
    slack[2 * start] = 0;
    for (uint32_t k = 0; k < longest; k++) next_layer(graph, faults, slack);

    std::vector<std::vector<std::byte>> memory;
    const Allocate allocate = [&](size_t bytes) { return memory.emplace_back(bytes).data(); };
    const Ways ways(graph, faults, hub, side, longest, fine, allocate, 1), same(graph, faults, hub, side, longest, fine, allocate, 4), other(memory[0].data());
    require(memory[0] == memory[1], "walks: the distances depend on threads");
    Walks walks(ways, start, longest, 1), more(same, start, longest, 4);
    for (Walks* w : {&walks, &more}) {
        require(w->work().size() == longest + size_t{1}, "walks: one amount of work for every number of faults");
        w->allocate(allocate);
        while (w->ready() < longest) w->grow(w == &walks ? 1 : 4);
    }
    require(memory[2] == memory[3], "walks: the tables depend on threads");
    const Walks again(other, memory[2].data());

    std::vector<uint32_t> chains, tries, chains2, tries2, sets;
    std::vector<double> times, times2;
    const std::vector<uint32_t> starts{start, hub < nodes ? start : node(), hub < nodes ? start : 0};
    for (uint32_t k = 1; k <= longest; k++) {
        const uint64_t seed = rng(), shots = below(300), patience = below(2) ? 1 + below(300) : 1'000'000'000, judge = below(50);
        const double power = below(2) ? 0.0 : 0.4;
        const std::vector<double> branch(k - 1, 1.5);
        for (auto* x : {&chains, &tries, &chains2, &tries2, &sets}) x->clear();
        times.clear(), times2.clear();
        uint64_t arrived = 0, arrived2 = 0;
        const uint64_t work = walks.draw(seed, k, shots, power, branch, starts, 1'000'000, patience, judge, chains, tries, times, arrived);
        require(work == again.draw(seed, k, shots, power, branch, starts, 1'000'000, patience, judge, chains2, tries2, times2, arrived2), "walks: the same memory takes other work");
        require(chains == chains2 && tries == tries2 && times == times2 && arrived == arrived2 && chains.size() == k * tries.size() && times.size() == tries.size(),
                "walks: the same memory gives other chains");
        require(arrived <= shots && (tries.empty() || (arrived && tries.back() < shots)), "walks: tries that were not made");
        require(walks.survive(seed, k, 50, power) == again.survive(seed, k, 50, power), "walks: the same memory gives other factors");
        std::vector<uint32_t> length(tries.size(), k);
        std::vector<int64_t> number(tries.size());
        ways.shortest(starts, chains, tries.size(), 1'000'000, length.data(), number.data());
        for (size_t i = 0; i < tries.size(); i++) require(length[i] == k && number[i] > 0, "walks: a chain is not found again, or contains a shorter one");
        walks.sets(k, 2000, sets);
        require(sets.size() % k == 0, "walks: sets of k faults");
    }
    // Lists with many faults, some of which are on no chain, and several starts.
    const size_t lists = below(40), events = below(30);
    std::vector<uint32_t> list(lists * events), length(lists, longest), length2(length);
    std::vector<int64_t> number(lists, below(longest + 2)), number2(number);  // it need not count longer chains than this
    for (uint32_t& e : list) e = static_cast<uint32_t>(below(size + 3));
    const uint64_t most = below(2) ? 100'000 : below(200);
    const uint64_t steps = ways.shortest(starts, list, lists, most, length.data(), number.data());
    require(steps == other.shortest(starts, list, lists, most, length2.data(), number2.data()) && length == length2 && number == number2, "walks: the same memory finds other chains");
}

void refuse_walks() {
    const std::vector<uint32_t> zero{0}, one{1}, five{5};
    const std::vector<uint8_t> even{0};
    const Graph graph(2, zero, one, five, even);
    const Faults faults{zero, zero, one, five, even, {1.0}};
    std::vector<std::byte> memory;
    const Allocate allocate = [&](size_t bytes) { return memory = std::vector<std::byte>(bytes), memory.data(); };
    require_refusal([&] { Graph(1, zero, one, five, even); }, "leads out of the graph");
    require_refusal([&] { Graph(2, zero, one, five, {}); }, "a weight and a parity");
    require_refusal([&] { Graph(2, zero, one, std::vector<uint32_t>{1 << 24}, even); }, "below 2^24");
    require_refusal([&] { Ways(graph, faults, 2, {}, 0, 25, allocate, 1); }, "at least one fault");
    require_refusal([&] { Ways(graph, faults, 2, {}, 1000, 1000, allocate, 1); }, "too long for the tables");
    require_refusal([&] { Ways(graph, faults, 1, even, 1, 25, allocate, 1); }, "one side for every node");
    require_refusal([&] { Ways(Graph(1, {}, {}, {}, {}), faults, 1, {}, 1, 25, allocate, 1); }, "leads out of the graph");
    require_refusal([&] { Ways(Graph(32769, {}, {}, {}, {}), faults, 32769, {}, 1, 25, allocate, 1); }, "at most 32768 nodes");
    require_refusal([&] { Ways(graph, Faults{zero, zero, one, five, even, {}}, 2, {}, 1, 25, allocate, 1); }, "differ in length");
    const std::vector<uint8_t> sides{0, 0};
    std::vector<std::byte> room;
    const Ways ways(graph, faults, 2, {}, 2, 25, allocate, 1), hub(graph, faults, 1, sides, 2, 25, [&](size_t bytes) { return room = std::vector<std::byte>(bytes), room.data(); }, 1);
    require_refusal([&] { Walks(ways, 2, 1, 1); }, "not in the graph");
    require_refusal([&] { Walks(ways, 0, 3, 1); }, "not made for chains");
    require_refusal([&] { Walks(hub, 0, 1, 1); }, "must begin at the hub");
    std::vector<uint32_t> none;
    std::vector<double> times;
    uint64_t arrived = 0;
    const Walks walks(ways, 0, 1, 1);
    require_refusal([&] { walks.draw(1, 1, 1, 0.0, {}, zero, 100, 0, 1, none, none, times, arrived); }, "without any patience");
    require_refusal([&] { walks.draw(1, 2, 1, 0.0, {}, zero, 100, 100, 1, none, none, times, arrived); }, "one number for every fault but the last");
    uint32_t length[2] = {1, 1};
    int64_t number[2];
    require_refusal([&] { ways.shortest(five, zero, 1, 100, length, number); }, "not in the graph");
    require_refusal([&] { ways.shortest(zero, zero, 2, 100, length, number); }, "equal lengths");
}

// Patterns of bits that come and go, against a plain sum that keeps all bits for ever.
void exercise_mixer() {
    const unsigned most = static_cast<unsigned>(below(3) ? 1 + below(9) : 12 + below(5));
    std::vector<double> plain(size_t{1} << most, 0.0);
    plain[0] = 1;
    std::vector<unsigned> open;  // the plain place of every bit of the mixer
    uint64_t wanted = 0;
    unsigned used = 0;
    Mixer mixer(static_cast<unsigned>(below(most + 1))), again;
    const auto both = [&](const auto& call) { call(mixer); call(again); };
    while (used < most || below(4)) {
        const uint64_t what = below(10);
        if (what < 3 && used < most) {
            const unsigned count = static_cast<unsigned>(1 + below(most - used));
            both([&](Mixer& m) { m.grow(count); });
            for (unsigned i = 0; i < count; i++) open.push_back(used++);
        } else if (what == 3 && open.size() > 1) {
            const auto bit = static_cast<unsigned>(below(open.size()));
            const bool value = below(2);
            both([&](Mixer& m) { m.close(bit, value); });
            wanted |= uint64_t{value} << open[bit];
            for (size_t x = 0; x < plain.size(); x++)
                if ((x >> open[bit] & 1) != value) plain[x] = 0;
            open.erase(open.begin() + bit);
        } else {
            std::vector<uint64_t> masks(below(12)), places;
            std::vector<double> odds;
            for (uint64_t& mask : masks) {
                mask = below(uint64_t{1} << open.size());
                places.push_back(0);
                for (size_t i = 0; i < open.size(); i++) places.back() |= (mask >> i & 1) << open[i];
                odds.push_back(what < 9 ? static_cast<double>(below(101)) / 100 : 1.0 / static_cast<double>(1 + below(3) + masks.size()));
            }
            if (what < 9) {
                mixer.mix(masks, odds, 1);
                again.mix(masks, odds, static_cast<unsigned>(2 + below(3)));
                for (size_t i = 0; i < masks.size(); i++) {
                    const std::vector<double> old = plain;
                    for (size_t x = 0; x < plain.size(); x++) plain[x] = (1 - odds[i]) * old[x] + odds[i] * old[x ^ places[i]];
                }
            } else {
                both([&](Mixer& m) { m.choose(masks, odds); });
                const std::vector<double> old = plain;
                double rest = 1;
                for (double q : odds) rest -= q;
                for (size_t x = 0; x < plain.size(); x++) {
                    plain[x] = rest * old[x];
                    for (size_t i = 0; i < masks.size(); i++) plain[x] += odds[i] * old[x ^ places[i]];
                }
            }
        }
    }
    require(mixer.values() == again.values(), "mixer: the threads change the probabilities");
    require(mixer.bits() == open.size() && mixer.values().size() == size_t{1} << open.size(), "mixer: wrong number of bits");
    for (size_t x = 0; x < mixer.values().size(); x++) {
        uint64_t place = wanted;
        for (size_t i = 0; i < open.size(); i++) place |= (uint64_t{x} >> i & 1) << open[i];
        require(std::abs(mixer.values()[x] - plain[place]) <= 1e-13 * plain[place] + 1e-300, "mixer: wrong probability");
    }
}

void refuse_mixer() {
    Mixer mixer;
    mixer.grow(2);
    const std::vector<uint64_t> good{1, 3}, far{4};
    const std::vector<double> half{0.5, 0.5}, one{0.5}, many{0.7, 0.7};
    require_refusal([&] { Mixer(Mixer::MOST + 1); }, "too many bits");
    require_refusal([&] { mixer.grow(Mixer::MOST - 1); }, "too many bits");
    require_refusal([&] { mixer.grow(~0u); }, "too many bits");
    require_refusal([&] { mixer.close(2, false); }, "no such bit");
    require_refusal([&] { mixer.mix(good, one, 1); }, "one probability for every fault");
    require_refusal([&] { mixer.mix(far, one, 1); }, "does not exist");
    require_refusal([&] { mixer.choose(good, many); }, "more than 1");
    for (const double q : {-0.1, 1.1, std::nan("")}) require_refusal([&] { mixer.choose(std::vector<uint64_t>{1}, std::vector<double>{q}); }, "between 0 and 1");
    require(mixer.values() == std::vector<double>{1, 0, 0, 0}, "mixer: a refusal changes it");
}

// Two arrays that belong to the values of one more bit, against one array that has this bit.
void exercise_exchange() {
    const unsigned bits = static_cast<unsigned>(below(9));
    std::vector<double> whole(size_t{2} << bits);
    for (double& x : whole) x = static_cast<double>(below(1000)) / 1000;
    const auto half = static_cast<std::ptrdiff_t>(size_t{1} << bits);
    Mixer both, one, other;
    both.assign(whole);
    one.assign({whole.begin(), whole.begin() + half});
    other = one.empty_copy();
    require(other.bits() == bits && std::ranges::count(other.values(), 0.0) == half, "mixer: an empty copy has only zeros");
    other.assign({whole.begin() + half, whole.end()});
    for (int i = 0; i < 20; i++) {
        const uint64_t mask = below(uint64_t{1} << bits), with_bit = mask | uint64_t{1} << bits;
        const double odds = static_cast<double>(below(101)) / 100;
        both.mix({&with_bit, 1}, {&odds, 1}, 1);
        one.exchange(other, mask, odds);
    }
    for (size_t x = 0; x < whole.size(); x++) {
        const double found = x < size_t{1} << bits ? one.values()[x] : other.values()[x - (size_t{1} << bits)];
        require(std::abs(found - both.values()[x]) < 1e-13, "mixer: wrong exchange");
    }
    Mixer larger;
    larger.grow(bits + 1);
    require_refusal([&] { one.exchange(larger, 0, 0.5); }, "same size");
    require_refusal([&] { one.exchange(one, 0, 0.5); }, "same size");
    require_refusal([&] { one.exchange(other, uint64_t{1} << bits, 0.5); }, "does not exist");
    require_refusal([&] { one.assign({}); }, "every pattern");
    require_refusal([&] { one.assign({1, 2, 3}); }, "every pattern");
}

// A random sum over faults in which rows are opened and closed: the steps, the row of every place, and what every fault flips among all rows.
struct SmallSum {
    std::vector<uint32_t> grow, row;
    std::vector<int32_t> close;
    std::vector<std::vector<uint64_t>> masks, whole;
    std::vector<uint32_t> last;  // the rows that stay
    explicit SmallSum(uint32_t rows) {
        uint32_t used = 0;
        for (uint32_t k = 0; k < rows; k++) {
            grow.push_back(k + 1 == rows ? rows - used : static_cast<uint32_t>(below(std::min(rows - used, 2u) + 1)));
            for (uint32_t i = 0; i < grow.back(); i++) last.push_back(used++);
            masks.emplace_back(below(4)), whole.emplace_back();
            for (uint64_t& mask : masks.back()) {
                mask = below(uint64_t{1} << last.size());
                whole.back().push_back(0);
                for (size_t i = 0; i < last.size(); i++) whole.back().back() |= (mask >> i & 1) << last[i];
            }
            const bool closes = last.size() > 1 && below(4);
            close.push_back(closes ? static_cast<int32_t>(below(last.size())) : -1);
            row.push_back(closes ? last[static_cast<size_t>(close.back())] : 0);
            if (closes) last.erase(last.begin() + close.back());
        }
    }
    // The pattern of the rows that stay, or none if the others are not as they should be.
    std::optional<uint64_t> pattern(uint64_t flips, uint64_t wanted) const {
        uint64_t out = 0, staying = 0;
        for (size_t i = 0; i < last.size(); i++) out |= (flips >> last[i] & 1) << i, staying |= uint64_t{1} << last[i];
        return (flips ^ wanted) & ~staying ? std::nullopt : std::optional(out);
    }
};

void exercise_fired_sets() {
    const SmallSum sum(static_cast<uint32_t>(1 + below(5)));
    const uint32_t most = static_cast<uint32_t>(1 + below(4));
    std::vector<FiredSets::Step> steps(sum.grow.size());
    std::vector<std::pair<uint64_t, double>> classes;
    for (size_t k = 0; k < steps.size(); k++) {
        steps[k].grow = sum.grow[k], steps[k].close = sum.close[k];
        for (size_t i = 0; i < sum.masks[k].size(); i++) {
            const double odds = static_cast<double>(1 + below(60)) / 100;
            steps[k].classes.push_back({sum.masks[k][i], odds, static_cast<uint32_t>(classes.size())});
            classes.emplace_back(sum.whole[k][i], odds);
        }
    }
    const FiredSets sets(steps, most, uint64_t{1} << 30);
    require(sets.bits() == sum.last.size(), "fired sets: wrong number of bits");
    std::vector<double> expected(size_t{most + 1} << sets.bits(), 0.0);
    for (uint64_t which = 0; which < uint64_t{1} << classes.size(); which++) {
        uint64_t flips = 0;
        double p = 1;
        for (size_t i = 0; i < classes.size(); i++) {
            const bool on = which >> i & 1;
            flips ^= on ? classes[i].first : 0;
            p *= on ? classes[i].second : 1 - classes[i].second;
        }
        if (const auto end = sum.pattern(flips, 0)) expected[(std::min<size_t>(static_cast<size_t>(std::popcount(which)), most) << sets.bits()) + *end] += p;
    }
    for (size_t i = 0; i < expected.size(); i++) {
        const auto n = static_cast<uint32_t>(i >> sets.bits());
        const uint64_t end = i & ((uint64_t{1} << sets.bits()) - 1);
        require(std::abs(sets.probability()[i] - expected[i]) < 1e-14, "fired sets: wrong probability");
        if (expected[i] < 1e-300) {
            require_refusal([&] { sets.draw(n, end, 1, 0, 1); }, "no such sets");
            continue;
        }
        const auto drawn = sets.draw(n, end, 300, i, 1);
        require(drawn == sets.draw(n, end, 300, i, 3), "fired sets: the draws depend on the threads");
        for (const auto& set : drawn) {
            uint64_t flips = 0;
            for (uint32_t c : set) flips ^= classes[c].first;
            require((set.size() == n || (n == most && set.size() > most)) && sum.pattern(flips, 0) == end, "fired sets: a set that does not belong here");
        }
    }
    bool seen = false;
    try {
        FiredSets(steps, most, 0);
    } catch (const std::length_error&) {
        seen = true;
    }
    require(seen || classes.empty(), "fired sets: more memory than allowed");
}

void exercise_sector_sum() {
    const SmallSum sum(static_cast<uint32_t>(1 + below(5)));
    std::vector<SectorSum::Step> steps(sum.grow.size());
    struct One {
        uint64_t flips;
        double odds;
        int32_t owner;
    };
    std::vector<One> faults;
    constexpr int32_t kAlways = INT32_MAX;
    int32_t coins = 0;
    uint64_t closed = 0;
    for (size_t k = 0; k < steps.size(); k++) {
        steps[k].grow = sum.grow[k], steps[k].close = sum.close[k], steps[k].row = sum.row[k];
        if (sum.close[k] >= 0) closed |= uint64_t{1} << sum.row[k];
        for (size_t i = 0; i < sum.masks[k].size(); i++) {
            const uint64_t kind = below(4);
            const int32_t owner = kind == 0 ? static_cast<int32_t>(below(2)) : kind == 1 ? -1 - coins++ : kAlways;
            const SectorSum::Fault fault{sum.masks[k][i], owner < 0 ? 0.5 : static_cast<double>(1 + below(60)) / 100, owner};
            (owner == kAlways ? steps[k].always : steps[k].optional).push_back(fault);
            faults.push_back({sum.whole[k][i], fault.odds, owner});
        }
    }
    const std::vector<double> still{0.2, 0};
    const auto rows = static_cast<uint32_t>(sum.grow.size());
    const SectorSum total(steps, still, rows);
    for (int round = 0; round < 6; round++) {
        SectorSum::Query query;
        for (uint32_t c = 0; c < 2; c++)
            if (round && below(2)) query.classes.push_back(c);
        query.tag_count = static_cast<uint32_t>(below(3));
        std::vector<int32_t> tag_of(static_cast<size_t>(coins), -1);
        for (uint32_t t = 0; round && t < static_cast<uint32_t>(coins); t++)
            if (below(2)) query.coins.push_back(t), query.tags.push_back(static_cast<uint32_t>(below(uint64_t{1} << query.tag_count))), tag_of[t] = static_cast<int32_t>(query.tags.back());
        uint64_t wanted = 0;
        for (uint32_t r = 0; round && r < rows; r++)
            if (closed >> r & 1 && below(2)) query.rows.push_back(r), wanted |= uint64_t{1} << r;
        std::vector<double> expected(size_t{1} << (query.tag_count + total.bits()), 0.0);
        for (uint64_t which = 0; which < uint64_t{1} << faults.size(); which++) {
            uint64_t flips = 0, tags = 0;
            uint32_t odd = 0;
            double p = 1;
            for (size_t i = 0; i < faults.size() && p > 0; i++) {
                const One& f = faults[i];
                const bool on = which >> i & 1;
                const bool there = f.owner == kAlways || (f.owner >= 0 ? std::ranges::count(query.classes, static_cast<uint32_t>(f.owner)) > 0 : tag_of[static_cast<size_t>(-1 - f.owner)] >= 0);
                p *= there ? (on ? f.odds : 1 - f.odds) : (on ? 0 : 1);
                if (!on || !there) continue;
                flips ^= f.flips;
                if (f.owner < 0) tags ^= static_cast<uint64_t>(tag_of[static_cast<size_t>(-1 - f.owner)]);
                else if (f.owner != kAlways) odd ^= 1u << f.owner;
            }
            // The other faults of a class that fires, if it has any here, make up for an even number
            for (uint32_t c : query.classes)
                if (std::ranges::any_of(faults, [&](const One& f) { return f.owner == static_cast<int32_t>(c); })) p *= odd >> c & 1 ? 1 - still[c] : still[c];
            const auto end = p > 0 ? sum.pattern(flips, wanted) : std::nullopt;
            if (end) expected[(tags << total.bits()) + *end] += p;
        }
        const std::vector<double> found = total.run(query);
        require(found.size() == expected.size(), "sector sum: wrong size");
        const uint64_t most = total.most(query);
        require(most >= 1 && most <= uint64_t{1} << (query.tag_count + query.classes.size() + 20), "sector sum: wrong estimate of the memory");
        for (size_t i = 0; i < found.size(); i++) require(std::abs(found[i] - expected[i]) < 1e-14, "sector sum: wrong probability");
    }
    require_refusal([&] { total.run({{2}, {}, {}, {}, 0}); }, "no such class");
    require_refusal([&] { total.run({{}, {99}, {0}, {}, 0}); }, "no such coin");
    require_refusal([&] { total.run({{}, {0}, {}, {}, 0}); }, "tags of every coin");
    require_refusal([&] { total.run({{}, {}, {}, {99}, 0}); }, "never closed");
    require_refusal([&] { total.run({{}, {}, {}, {}, 99}); }, "too many tags");
    steps[0].always.push_back({uint64_t{1} << 40, 0.5, kAlways});
    require_refusal([&] { SectorSum(steps, still, rows); }, "does not exist");
}

// A small graph, for which all sets of edges can be tried.
struct SmallGraph {
    uint32_t detectors = static_cast<uint32_t>(1 + below(6));
    std::vector<uint32_t> from, to, weight, flips;

    SmallGraph() {
        for (size_t i = 0, n = 1 + below(10); i < n; i++) {
            from.push_back(static_cast<uint32_t>(below(detectors)));
            to.push_back(static_cast<uint32_t>(below(detectors + 1)));
            weight.push_back(static_cast<uint32_t>(1 + below(i % 3 ? 5 : 1000)));
            flips.push_back(static_cast<uint32_t>(below(4)));
            if (from.back() == to.back()) to.back() = detectors;
        }
    }
    // The detectors that a set of edges flips, and what it weighs.
    std::pair<uint32_t, uint64_t> flipped(uint64_t edges) const {
        uint32_t fired = 0;
        uint64_t sum = 0;
        for (size_t e = 0; e < from.size(); e++) {
            if (!(edges >> e & 1)) continue;
            fired ^= 1u << from[e] ^ (to[e] < detectors ? 1u << to[e] : 0);
            sum += weight[e];
        }
        return {fired, sum};
    }
    MatchingGraph graph() const { return {detectors, 2, from, to, weight, flips}; }
};

// The errors have minimum weight, and the hills prove it. The same working memory is used for all syndromes.
void exercise_matching() {
    const SmallGraph small;
    std::vector<int64_t> twice;
    for (uint32_t w : small.weight) twice.push_back(2 * int64_t{w});
    std::vector<uint64_t> least(size_t{1} << small.detectors, UINT64_MAX);
    for (uint64_t edges = 0; edges < uint64_t{1} << small.from.size(); edges++) {
        const auto [fired, sum] = small.flipped(edges);
        least[fired] = std::min(least[fired], sum);
    }
    const Matching matching(small.detectors, small.from, small.to, twice);
    Matching::Work work(matching);
    Matching::Answer answer;
    for (size_t k = 0; k < 2 * least.size(); k++) {
        const auto s = static_cast<uint32_t>(k < least.size() ? k : below(least.size()));
        std::vector<uint32_t> fired;
        for (uint32_t d = 0; d < small.detectors; d++) if (s >> d & 1) fired.push_back(d);
        matching.solve(fired, work, answer);
        require(answer.solved == (least[s] != UINT64_MAX), "matching: whether there is an explanation");
        if (!answer.solved) continue;
        uint64_t edges = 0;
        for (uint32_t e : answer.edges) edges ^= uint64_t{1} << e;
        const auto [explained, sum] = small.flipped(edges);
        int64_t tops = 0;
        for (int64_t top : answer.top) tops += top;
        require(explained == s && sum == least[s], "matching: not the lightest errors");
        require(tops == 2 * static_cast<int64_t>(sum), "matching: the hills prove another weight");
        require(answer.start.size() == answer.top.size() + 1 && answer.start.back() == answer.place.size() && answer.place.size() == answer.height.size(),
                "matching: hills without their detectors");
    }
}

// Whatever the code is, a program reaches nothing but its memory, and it ends at the limit.
void exercise_processor() {
    std::vector<uint32_t> code(1 + below(40)), memory(below(64));
    for (uint32_t& word : code) {
        const uint32_t opcodes[] = {0x33, 0x13, 0x37, 0x03, 0x23, 0x63, 0x6f, 0x73};
        word = (static_cast<uint32_t>(rng()) & ~0x7fu) | opcodes[below(8)];
        if (below(2)) word &= 0x01fff07f;  // with a small constant, or an instruction that exists
    }
    for (uint32_t& word : memory) word = static_cast<uint32_t>(below(300));
    require(Processor(code).run(memory, 5000).steps <= 5000, "processor: more instructions than the limit");
}

// The program accepts every proposal. The real one is tested in Python, where its text is.
void exercise_checked_matching() {
    const SmallGraph small;
    const std::vector<uint32_t> code{0x00100093, 0x00100073};  // addi x1, x0, 1; ebreak
    const CheckedMatching decoder(small.graph(), code);
    const uint64_t shots = 1 + below(300);
    const size_t bytes = (small.detectors + 7) / 8;
    std::vector<uint8_t> det(shots * bytes), obs[2], verdict[2];
    std::vector<uint64_t> steps[2];
    for (uint8_t& b : det) b = static_cast<uint8_t>(below(uint64_t{1} << small.detectors));
    for (unsigned k = 0; k < 2; k++) {
        obs[k].resize(shots), verdict[k].resize(shots), steps[k].resize(shots);
        decoder.decode(det.data(), obs[k].data(), verdict[k].data(), steps[k].data(), shots, k ? 4 : 1);
    }
    require(obs[0] == obs[1] && verdict[0] == verdict[1] && steps[0] == steps[1], "checked matching: the answers depend on the threads");
}

}  // namespace

int main(int argc, char** argv) try {
    exercise_parallel_for();
    for (int i = 0; i < 300; i++) exercise_matching();
    for (int i = 0; i < 2000; i++) exercise_processor();
    for (int i = 0; i < 100; i++) exercise_checked_matching();
    for (int i = 0; i < 30; i++) exercise_bposd();
    refuse_bposd();
    for (int i = 0; i < 200; i++) exercise_walks();
    refuse_walks();
    for (int i = 0; i < 400; i++) exercise_mixer();
    refuse_mixer();
    for (int i = 0; i < 300; i++) exercise_exchange();
    for (int i = 0; i < 300; i++) exercise_fired_sets();
    for (int i = 0; i < 300; i++) exercise_sector_sum();
    for (int i = 0; i < 60; i++) exercise(i % 3 ? random_table() : long_table());
    size_t refused = 0, circuits = 0;
    const auto run_all = [&](std::span<const char* const> texts, void (*run)(const std::string&), size_t rounds) {
        for (const char* text : texts) {
            try {
                for (int i = 0; i < 5; i++) run(text);
            } catch (const std::exception& e) {
                throw std::runtime_error(std::string(e.what()) + " in\n" + text);
            }
            refused += fuzz(text, rounds, run);
            circuits++;
        }
    };
    run_all(kCircuits, run_circuit, 200);
    run_all(kLeaky, run_leakage, 200);
    run_all(kLeaky, run_near_clifford, 100);
    run_all(kRotations, run_near_clifford, 100);
    for (int i = 1; i < argc; i++, circuits++) {
        std::ifstream file(argv[i]);
        require(static_cast<bool>(file), std::string("cannot open ") + argv[i]);
        std::stringstream text;
        text << file.rdbuf();
        run_circuit(text.str());
    }
    std::cout << "engine tests passed: " << circuits << " circuits, " << refused << " damaged circuits refused\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
