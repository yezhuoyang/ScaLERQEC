#include "sampler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace SAMPLE {

Stream::Stream(uint64_t seed, uint64_t shot) {
    const auto mix = [](uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
        return z ^ (z >> 31);
    };
    constexpr uint64_t kStep = 0x9e3779b97f4a7c15;
    uint64_t z = mix(seed + kStep) ^ mix(~shot);  // mixed before they meet, so that neighbours have nothing in common
    for (uint64_t& word : s_) word = mix(z += kStep);
}

uint64_t Stream::next() {
    const uint64_t result = std::rotl(s_[0] + s_[3], 23) + s_[0], t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = std::rotl(s_[3], 45);
    return result;
}

uint64_t Stream::below(uint64_t n) {
    const uint64_t rest = (0 - n) % n;  // 2^64 mod n; without the numbers below it, every remainder is equally frequent
    uint64_t r;
    do r = next(); while (r < rest);
    return r % n;
}

FixedWeight::FixedWeight(uint32_t sites, uint64_t weight) : order_(sites) {
    if (weight > sites) throw std::invalid_argument("weight " + std::to_string(weight) + " is larger than the number of fault sites, " + std::to_string(sites));
    swapped_.resize(weight);
    std::iota(order_.begin(), order_.end(), 0u);
}

void FixedWeight::draw(Stream& stream, Events& events) {
    events.clear();
    for (size_t i = 0; i < swapped_.size(); i++) {
        swapped_[i] = i + stream.below(order_.size() - i);
        std::swap(order_[i], order_[swapped_[i]]);
        events.push_back(4 * order_[i] + 1 + static_cast<uint32_t>(stream.below(3)));
    }
    for (size_t i = swapped_.size(); i-- > 0;) std::swap(order_[i], order_[swapped_[i]]);
}

Independent::Independent(clifford::Law law) : law_(std::move(law)) {
    for (size_t c = 0; c + 1 < law_.channels.size(); c++) {
        double sum = 0;
        for (uint32_t k = law_.channels[c]; k < law_.channels[c + 1]; k++) sum += law_.probability[k];
        total_.push_back(sum);
        largest_ = std::max(largest_, sum);
    }
}

// Jumps from candidate to candidate, where every channel is one with the largest probability of all channels, and keeps
// a candidate with the ratio of its own probability to that.
void Independent::draw(Stream& stream, Events& events) const {
    events.clear();
    if (largest_ == 0) return;
    const double log_miss = largest_ < 1 ? std::log1p(-largest_) : -INFINITY;
    double position = 0;
    for (;; position++) {
        position += std::floor(std::log(stream.uniform()) / log_miss);
        if (!(position < static_cast<double>(total_.size()))) return;
        const size_t c = static_cast<size_t>(position);
        double r = stream.uniform() * largest_;
        if (r > total_[c]) continue;
        uint32_t k = law_.channels[c];
        while (k + 1 < law_.channels[c + 1] && r > law_.probability[k]) r -= law_.probability[k++];
        events.insert(events.end(), law_.events.begin() + law_.outcomes[k], law_.events.begin() + law_.outcomes[k + 1]);
    }
}

}  // namespace SAMPLE
