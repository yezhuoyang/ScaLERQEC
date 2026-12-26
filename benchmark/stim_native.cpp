// Stim's detector sampler as a shared library with a C interface, for `python benchmark/sampling_vs_stim.py --native`.
//
// The packages of Stim 1.15 on PyPI contain no AVX2 code: a portable build for Windows, SSE2 elsewhere. To compare with the
// fastest Stim, unpack its source (pip download --no-deps --no-binary :all: stim==1.15.0) and compile it for your
// processor together with this file. The command, one long line that runs for some minutes:
//
//   g++ -std=c++20 -O3 -march=native -fno-strict-aliasing -DNDEBUG -shared -fPIC -I stim-1.15.0/src -o stim_native.so
//       benchmark/stim_native.cpp $(find stim-1.15.0/src -name "*.cc" ! -name "*.test.cc" ! -name "*.perf.cc"
//       ! -name "*.pybind.cc" ! -name main.cc)
//
// With MinGW, add -static -Wa,-muse-unaligned-vector-move: Windows does not align the stack for AVX.
#include <algorithm>
#include <cstring>
#include <memory>

#include "stim.h"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {

constexpr size_t W = stim::MAX_BITWORD_WIDTH;

struct Sampler {
    stim::Circuit circuit;
    stim::CircuitStats stats = circuit.compute_stats();
    size_t det_bytes = (stats.num_detectors + 7) / 8, obs_bytes = (stats.num_observables + 7) / 8;
    uint64_t seed;
    size_t batch = 0;
    std::unique_ptr<stim::FrameSimulator<W>> simulator{};
    stim::simd_bit_table<W> det{0, 0}, obs{0, 0};  // one row per shot

    void run(size_t shots) {
        const bool first = shots != batch;
        if (first) {
            batch = shots;
            simulator = std::make_unique<stim::FrameSimulator<W>>(
                stats, stim::FrameSimulatorMode::STORE_DETECTIONS_TO_MEMORY, batch, std::mt19937_64(seed++));
        }
        simulator->reset_all();
        simulator->do_circuit(circuit);
        if (first) {  // the record of detectors can grow in the first run, so its size is only known now
            det = simulator->det_record.storage.transposed();
            obs = simulator->obs_record.transposed();
        } else {
            simulator->det_record.storage.transpose_into(det);
            simulator->obs_record.transpose_into(obs);
        }
    }
};

void copy_rows(const stim::simd_bit_table<W>& from, size_t shots, size_t bytes, uint8_t* to) {
    size_t s = 0;
    if (bytes < 8)  // copy 8 bytes, which takes one instruction; the next row overwrites the surplus
        for (; s * bytes + 8 <= shots * bytes; s++) memcpy(to + s * bytes, from[s].u8, 8);
    for (; s < shots; s++) memcpy(to + s * bytes, from[s].u8, bytes);
}

}  // namespace

API int word_bits() { return static_cast<int>(W); }

// Also writes the numbers of bytes for the detectors and for the observables of one shot.
API void* create(const char* text, uint64_t seed, uint64_t bytes[2]) {
    auto* s = new Sampler{.circuit = stim::Circuit(text), .seed = seed};
    bytes[0] = s->det_bytes;
    bytes[1] = s->obs_bytes;
    return s;
}

// Bit-packed rows, as from Stim's Python method sample(shots, bit_packed=True, separate_observables=True). The shots are
// simulated `batch` at a time.
API void sample(void* sampler, uint64_t shots, uint64_t batch, uint8_t* det, uint8_t* obs) {
    Sampler& s = *static_cast<Sampler*>(sampler);
    for (uint64_t i = 0; i < shots; i += batch) {
        s.run(batch);
        const size_t n = std::min(batch, shots - i);
        copy_rows(s.det, n, s.det_bytes, det + i * s.det_bytes);
        copy_rows(s.obs, n, s.obs_bytes, obs + i * s.obs_bytes);
    }
}

API void destroy(void* sampler) { delete static_cast<Sampler*>(sampler); }
