// Random streams: every chunk of shots has its own generator state, so results do not depend on threads.
#pragma once

#include <cstdint>

namespace scaler {

inline uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

// What a random stream is for. Samplers of different kinds stay independent under the same seed.
enum class Stream : uint64_t { kSampler = 1, kEvents, kRender, kCounts, kLeakage, kLeakageEvents, kNearClifford, kNearCliffordEvents, kPaths, kPathEvents };

// Generator state for one chunk: four consecutive outputs of one SplitMix64 sequence, whose start
// depends on the seed and the kind of stream.
inline void seed_state(uint64_t seed, Stream kind, uint64_t chunk, uint64_t st[4]) {
    constexpr uint64_t kGolden = 0x9e3779b97f4a7c15;
    const uint64_t start = mix(mix(seed + kGolden) + static_cast<uint64_t>(kind) * kGolden);
    for (uint64_t j = 0; j < 4; j++) st[j] = mix(start + (4 * chunk + j + 1) * kGolden);
}

}  // namespace scaler
