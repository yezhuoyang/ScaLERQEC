#include "sectors.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

#include "parallel.hpp"
#include "streams.hpp"

namespace scaler {

namespace {
constexpr uint32_t kNever = UINT32_MAX;
constexpr uint32_t kMostTags = 16;

// All patterns with one bit more, which is 0 and gets this place.
uint64_t opened(uint64_t pattern, int32_t place) {
    const uint64_t low = (uint64_t{1} << place) - 1;
    return (pattern & ~low) << 1 | (pattern & low);
}
}  // namespace

FiredSets::FiredSets(std::vector<Step> steps, uint32_t most, uint64_t limit) : steps_(std::move(steps)), most_(most) {
    const size_t counts = size_t{most} + 1;
    uint64_t needed = 0;
    for (const Step& s : steps_) {  // before any memory is taken
        bits_ += s.grow;
        if (bits_ > 40 || (needed += s.classes.size() * counts << (bits_ + 3)) > limit) throw std::length_error("the sets of faults need more memory than " + std::to_string(limit) + " bytes");
        if (s.close >= static_cast<int32_t>(bits_)) throw std::invalid_argument("there is no such bit");
        for (const Class& c : s.classes)
            if (c.mask >> bits_ || !(c.odds >= 0 && c.odds <= 1)) throw std::invalid_argument("a class flips a bit that does not exist, or its odds are none");
        bits_ -= s.close >= 0;
    }
    std::vector<double> now(counts, 0.0);
    now[0] = 1;
    size_t size = 1;  // the number of patterns
    for (const Step& s : steps_) {
        if (s.grow) {
            std::vector<double> wide(counts * size << s.grow, 0.0);
            for (size_t n = 0; n < counts; n++) std::copy_n(now.begin() + static_cast<std::ptrdiff_t>(n * size), size, wide.begin() + static_cast<std::ptrdiff_t>((n * size) << s.grow));
            now = std::move(wide);
            size <<= s.grow;
        }
        for (const Class& c : s.classes) {
            before_.push_back(now);
            const std::vector<double>& old = before_.back();
            for (size_t n = 0; n < counts; n++)
                for (size_t i = 0; i < size; i++) {
                    const size_t j = i ^ c.mask;
                    now[n * size + i] = (1 - c.odds) * old[n * size + i] + c.odds * ((n ? old[(n - 1) * size + j] : 0) + (n == most_ ? old[n * size + j] : 0));
                }
        }
        if (s.close >= 0) {
            size /= 2;
            for (size_t n = 0; n < counts; n++)  // never writes what it has still to read
                for (size_t i = 0; i < size; i++) now[n * size + i] = now[2 * n * size + opened(i, s.close)];
            now.resize(counts * size);
        }
    }
    last_ = std::move(now);
}

std::vector<std::vector<uint32_t>> FiredSets::draw(uint32_t n, uint64_t pattern, uint64_t sets, uint64_t seed, unsigned threads) const {
    if (n > most_ || pattern >> bits_ || !(last_[(size_t{n} << bits_) + pattern] > 0)) throw std::invalid_argument("there are no such sets of faults");
    constexpr uint64_t kBlock = 256, kGolden = 0x9e3779b97f4a7c15;
    std::vector<std::vector<uint32_t>> out(sets);
    parallel_for((sets + kBlock - 1) / kBlock, threads, [] { return 0; }, [&](int, uint64_t block) {
        for (uint64_t i = block * kBlock; i < std::min(sets, (block + 1) * kBlock); i++) {
            const uint64_t key = mix(seed + (i + 1) * kGolden);
            size_t left = n, at = before_.size();
            uint64_t now = pattern;
            for (size_t k = steps_.size(); k-- > 0;) {
                const Step& s = steps_[k];
                if (s.close >= 0) now = opened(now, s.close);
                for (size_t c = s.classes.size(); c-- > 0;) {
                    const std::vector<double>& p = before_[--at];
                    const size_t size = p.size() / (size_t{most_} + 1);
                    const auto [mask, odds, number] = s.classes[c];
                    const double no = (1 - odds) * p[left * size + now], less = left ? odds * p[(left - 1) * size + (now ^ mask)] : 0,
                                 same = left == most_ ? odds * p[left * size + (now ^ mask)] : 0;
                    const double u = static_cast<double>(mix(key + (at + 1) * kGolden) >> 11) * 0x1p-53 * (no + less + same);
                    if (u < no) continue;
                    now ^= mask;
                    left -= u < no + less;
                    out[i].push_back(number);
                }
            }
        }
    });
    return out;
}

void SectorSum::apply(const Step& step, Mixer& p, bool value) const {
    std::vector<uint64_t> masks;
    std::vector<double> odds;
    for (const Fault& f : step.always) {
        masks.push_back(f.mask);
        odds.push_back(f.odds);
    }
    p.grow(step.grow);
    p.mix(masks, odds, 1);
    if (step.close >= 0) p.close(static_cast<unsigned>(step.close), value);
}

SectorSum::SectorSum(std::vector<Step> steps, std::vector<double> still, uint32_t rows)
    : steps_(std::move(steps)), still_(std::move(still)), closing_(rows, kNever), first_(still_.size(), kNever), last_(still_.size(), 0) {
    Mixer p;
    for (uint32_t k = 0; k < steps_.size(); k++) {
        const Step& s = steps_[k];
        before_.push_back(p);
        const unsigned bits = p.bits() + s.grow;
        for (const Fault& f : s.optional) {
            if (f.mask >> bits) throw std::invalid_argument("a fault flips a bit that does not exist");
            if (f.owner >= 0) {
                const uint32_t c = static_cast<uint32_t>(f.owner);
                if (c >= still_.size()) throw std::invalid_argument("there is no such class");
                first_[c] = std::min(first_[c], k);
                last_[c] = k;
            } else {
                const uint32_t t = static_cast<uint32_t>(-1 - f.owner);
                if (t >= coin_.size()) coin_.resize(t + 1, kNever);
                coin_[t] = k;
            }
        }
        if (s.close >= 0) {
            if (s.row >= rows || closing_[s.row] != kNever) throw std::invalid_argument("every row is closed once");
            closing_[s.row] = k;
        }
        apply(s, p, false);
    }
    before_.push_back(p);
    bits_ = p.bits();
    // Backwards: mixing is symmetric, the counterpart of closing puts zeros where the bit is 1, and that of new bits forgets all patterns in which they are 1.
    after_.resize((steps_.size() + 1) << bits_);
    for (uint64_t z = 0; z < uint64_t{1} << bits_; z++) {
        std::vector<double> q(size_t{1} << bits_, 0.0);
        q[z] = 1;
        after_[(steps_.size() << bits_) + z] = q;
        for (size_t k = steps_.size(); k-- > 0;) {
            const Step& s = steps_[k];
            const unsigned bits = before_[k].bits() + s.grow;
            Mixer m;
            m.grow(bits);
            std::vector<double> wide(size_t{1} << bits, 0.0);
            if (s.close >= 0) {
                const uint64_t low = (uint64_t{1} << s.close) - 1;
                for (uint64_t i = 0; i < q.size(); i++) wide[(i & ~low) << 1 | (i & low)] = q[i];
            } else {
                wide = q;
            }
            m.assign(std::move(wide));
            std::vector<uint64_t> masks;
            std::vector<double> odds;
            for (const Fault& f : s.always) {
                masks.push_back(f.mask);
                odds.push_back(f.odds);
            }
            m.mix(masks, odds, 1);
            q.assign(m.values().begin(), m.values().begin() + (size_t{1} << before_[k].bits()));
            after_[(k << bits_) + z] = q;
        }
    }
}

SectorSum::Plan SectorSum::plan(const Query& query) const {
    if (query.tag_count > kMostTags) throw std::invalid_argument("too many tags");
    if (query.coins.size() != query.tags.size()) throw std::invalid_argument("expected the tags of every coin");
    Plan plan{kNever, 0, std::vector<uint8_t>(closing_.size(), 0), std::vector<uint8_t>(still_.size(), 0), std::vector<int32_t>(coin_.size(), -1)};
    const auto touch = [&](uint32_t first, uint32_t last) {
        if (first == kNever) return;
        plan.from = std::min(plan.from, first);
        plan.to = std::max(plan.to, last);
    };
    for (uint32_t r : query.rows) {
        if (r >= closing_.size() || closing_[r] == kNever) throw std::invalid_argument("this row is never closed");
        plan.value[r] ^= 1;
        touch(closing_[r], closing_[r]);
    }
    for (size_t i = 0; i < query.coins.size(); i++) {
        if (query.coins[i] >= coin_.size() || query.tags[i] >> query.tag_count) throw std::invalid_argument("there is no such coin or tag");
        plan.tag_of[query.coins[i]] = static_cast<int32_t>(query.tags[i]);
        touch(coin_[query.coins[i]], coin_[query.coins[i]]);
    }
    for (uint32_t c : query.classes) {
        if (c >= still_.size()) throw std::invalid_argument("there is no such class");
        plan.fired[c] = 1;
        touch(first_[c], last_[c]);
    }
    return plan;
}

uint64_t SectorSum::most(const Query& query) const {
    const Plan plan = this->plan(query);
    uint64_t most = 1;
    if (plan.from == kNever) return most;
    // The parities that can occur are the sums of these vectors, of which each has a highest bit of its own. The first bits are the tags.
    std::vector<uint64_t> basis;
    const auto add = [&](uint64_t v) {
        for (const uint64_t b : basis) v = std::min(v, v ^ b);
        if (v) basis.push_back(v), std::ranges::sort(basis, std::greater{});
    };
    std::vector<uint32_t> place(still_.size(), kNever);
    uint64_t used = 0;  // the bits of open classes
    for (uint32_t k = plan.from; k <= plan.to; k++) {
        const Step& s = steps_[k];
        for (const Fault& f : s.optional) {
            if (f.owner < 0) {
                if (const int32_t tags = plan.tag_of[static_cast<uint32_t>(-1 - f.owner)]; tags > 0) add(static_cast<uint64_t>(tags));
                continue;
            }
            const uint32_t c = static_cast<uint32_t>(f.owner);
            if (!plan.fired[c]) continue;
            if (place[c] == kNever) {
                place[c] = query.tag_count + static_cast<uint32_t>(std::countr_one(used));
                if (place[c] > 62) return UINT64_MAX;
                used |= uint64_t{1} << (place[c] - query.tag_count);
            }
            add(uint64_t{1} << place[c]);
        }
        const size_t parts = basis.size(), bits = before_[k].bits() + s.grow;
        if (parts + bits > 60) return UINT64_MAX;
        most = std::max(most, uint64_t{1} << (parts + bits));
        for (const Fault& f : s.optional) {  // classes that are complete
            const uint32_t c = f.owner < 0 ? kNever : static_cast<uint32_t>(f.owner);
            if (c == kNever || !plan.fired[c] || last_[c] != k || !(used >> (place[c] - query.tag_count) & 1)) continue;
            used ^= uint64_t{1} << (place[c] - query.tag_count);
            std::erase(basis, uint64_t{1} << place[c]);
        }
    }
    return most;
}

std::vector<double> SectorSum::run(const Query& query) const {
    const auto [from, to, value, fired, tag_of] = plan(query);
    std::vector<double> out(size_t{1} << (query.tag_count + bits_), 0.0);
    if (from == kNever) {  // nothing is different, so all tags are 0
        std::ranges::copy(before_.back().values(), out.begin());
        return out;
    }
    // One mixer for every pattern of the tags and of the parities of the classes that are open now (these are the higher bits), if it is not all zero.
    std::vector<std::optional<Mixer>> part(size_t{1} << query.tag_count);
    part[0] = before_[from];
    std::vector<uint32_t> open;
    const auto flip = [&](const Fault& f, uint32_t by) {
        if (by == 0) {
            for (auto& p : part)
                if (p) p->mix({&f.mask, 1}, {&f.odds, 1}, 1);
            return;
        }
        for (uint32_t e = 0; e < part.size(); e++)
            if (const uint32_t other = e ^ by; e < other && (part[e] || part[other])) {
                if (!part[e]) part[e].emplace(part[other]->empty_copy());
                if (!part[other]) part[other].emplace(part[e]->empty_copy());
                part[e]->exchange(*part[other], f.mask, f.odds);
            }
    };
    for (uint32_t k = from; k <= to; k++) {
        const Step& s = steps_[k];
        std::vector<uint64_t> masks;
        std::vector<double> odds;
        for (const Fault& f : s.always) {
            masks.push_back(f.mask);
            odds.push_back(f.odds);
        }
        for (auto& p : part)
            if (p) {
                p->grow(s.grow);
                p->mix(masks, odds, 1);
            }
        for (const Fault& f : s.optional) {
            if (f.owner < 0) {
                if (const int32_t tags = tag_of[static_cast<uint32_t>(-1 - f.owner)]; tags >= 0) flip(f, static_cast<uint32_t>(tags));
                continue;
            }
            const uint32_t c = static_cast<uint32_t>(f.owner);
            if (!fired[c]) continue;
            size_t at = static_cast<size_t>(std::ranges::find(open, c) - open.begin());
            if (at == open.size()) {
                open.push_back(c);
                part.resize(2 * part.size());
                if (still_[c] > 0) flip({0, still_[c], 0}, uint32_t{1} << (query.tag_count + at));
            }
            flip(f, uint32_t{1} << (query.tag_count + at));
        }
        for (size_t at = open.size(); at-- > 0;) {  // classes that are complete: an odd number of faults
            if (last_[open[at]] != k) continue;
            const uint32_t bit = uint32_t{1} << (query.tag_count + at), low = bit - 1;
            for (uint32_t e = 0; e < part.size() / 2; e++) part[e] = std::move(part[(e & ~low) << 1 | bit | (e & low)]);
            part.resize(part.size() / 2);
            open.erase(open.begin() + static_cast<std::ptrdiff_t>(at));
        }
        if (s.close >= 0)
            for (auto& p : part)
                if (p) p->close(static_cast<unsigned>(s.close), value[s.row]);
    }
    for (uint32_t e = 0; e < part.size(); e++) {
        if (!part[e]) continue;
        const std::vector<double>& p = part[e]->values();
        for (uint64_t z = 0; z < uint64_t{1} << bits_; z++) {
            const std::vector<double>& q = after_[((size_t{to} + 1) << bits_) + z];
            double sum = 0;
            for (size_t i = 0; i < p.size(); i++) sum += p[i] * q[i];
            out[(size_t{e} << bits_) + z] = sum;
        }
    }
    return out;
}

}  // namespace scaler
