#include "paths.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <mutex>
#include <stdexcept>

#include "parallel.hpp"
#include "streams.hpp"

namespace scaler {
namespace {

constexpr uint64_t kChunk = 1024;  // shots that a thread takes at once

size_t words_for(size_t bits) { return (bits + 63) / 64; }

uint64_t next_word(std::array<uint64_t, 4>& s) {  // xoshiro256++
    const uint64_t result = std::rotl(s[0] + s[3], 23) + s[0], t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = std::rotl(s[3], 45);
    return result;
}

// The distance to the next event of a Poisson process with rate 1.
double distance(std::array<uint64_t, 4>& random) {
    return -std::log(static_cast<double>((next_word(random) >> 11) + 1) * 0x1p-53);
}

// Cuts the row after `at` bits, and puts the first `count` bits of `from` behind them.
void append(std::vector<uint64_t>& row, size_t at, const uint64_t* from, size_t count) {
    const size_t first = at / 64, shift = at % 64;
    row.resize(words_for(at));
    if (shift) row.back() &= (uint64_t{1} << shift) - 1;
    row.resize(words_for(at + count));
    for (size_t i = 0; i < words_for(count); i++) {
        row[first + i] |= from[i] << shift;
        if (shift && first + i + 1 < row.size()) row[first + i + 1] |= from[i] >> (64 - shift);
    }
}

// The bits from `at` on, `count` of them.
std::vector<uint64_t> part_of(const std::vector<uint64_t>& row, size_t at, size_t count) {
    std::vector<uint64_t> out(words_for(count));
    const size_t first = at / 64, shift = at % 64;
    for (size_t i = 0; i < out.size(); i++) {
        out[i] = row[first + i] >> shift;
        if (shift && first + i + 1 < row.size()) out[i] |= row[first + i + 1] << (64 - shift);
    }
    if (count % 64) out.back() &= (uint64_t{1} << count % 64) - 1;
    return out;
}

void flip(std::vector<uint64_t>& row, const BitSets& columns, size_t column) {
    for (uint64_t i = columns.start[column]; i < columns.start[column + 1]; i++)
        row[columns.bits[i] / 64] ^= uint64_t{1} << columns.bits[i] % 64;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------

BitMap::BitMap(const BitSets& columns, size_t words)
    : words_(words), digits_((columns.size() + 3) / 4), table_(16 * digits_ * words) {
    for (size_t i = 0; i < columns.size(); i++) {
        uint64_t* const digit = table_.data() + 16 * (i / 4) * words;
        for (size_t value = 0; value < 16; value++)
            if (value >> i % 4 & 1)
                for (uint64_t b = columns.start[i]; b < columns.start[i + 1]; b++)
                    digit[value * words + columns.bits[b] / 64] ^= uint64_t{1} << columns.bits[b] % 64;
    }
}

template <size_t Words>
void BitMap::add_fixed(const uint64_t* in, uint64_t* out) const {
    const size_t words = Words ? Words : words_;
    const uint64_t* digit = table_.data();
    for (size_t i = 0; i < digits_; i += 16) {
        uint64_t bits = in[i / 16];
        for (size_t k = i; k < std::min(i + 16, digits_); k++, bits >>= 4, digit += 16 * words)
            for (size_t w = 0; w < words; w++) out[w] ^= digit[(bits & 15) * words + w];
    }
}

void BitMap::add(const uint64_t* in, uint64_t* out) const {
    switch (words_) {
        case 1: return add_fixed<1>(in, out);
        case 2: return add_fixed<2>(in, out);
        case 3: return add_fixed<3>(in, out);
        case 4: return add_fixed<4>(in, out);
        default: return add_fixed<0>(in, out);
    }
}

// ---------------------------------------------------------------------------------------------------

size_t PathSampler::Hash::operator()(const Row& row) const {
    uint64_t h = row.size();
    for (uint64_t w : row) h = mix(h + w + 0x9e3779b97f4a7c15);
    return static_cast<size_t>(h);
}

PathSampler::Definition& PathSampler::at(uint32_t number) {
    if (number >= pieces_.size()) throw std::invalid_argument("there is no piece with this number");
    return pieces_[number];
}

uint32_t PathSampler::add() {
    pieces_.emplace_back();
    return static_cast<uint32_t>(pieces_.size() - 1);
}

uint32_t PathSampler::kind(double rate, bool grouped) {
    const int64_t about = rate > 0 ? std::llround(1e11 * std::log(rate)) : INT64_MIN;
    const auto [found, is_new] = known_kinds_.try_emplace({about, grouped}, static_cast<uint32_t>(kinds_.size()));
    if (is_new) kinds_.push_back({rate, grouped});
    return found->second;
}

void PathSampler::define(uint32_t number, const Piece& piece, std::shared_ptr<const Map> map) {
    Definition& p = at(number);
    if (p.map) throw std::invalid_argument("this piece is defined already");
    if (map->constant.size() != std::max<size_t>(1, piece.words())) throw std::invalid_argument("this piece has other rows");
    if (piece.signs > piece.carried || (piece.end == Piece::kAsk && piece.key != 1)) throw std::invalid_argument("impossible piece");
    for (uint32_t next : piece.next)
        if (next >= pieces_.size()) throw std::invalid_argument("the next piece does not exist");
    static_cast<Piece&>(p) = piece;
    p.map = std::move(map);
}

void PathSampler::define(uint32_t number, const Piece& piece, uint32_t like) {
    if (!at(like).map) throw std::invalid_argument("the other piece is not defined yet");
    define(number, piece, at(like).map);
}

void PathSampler::define(uint32_t number, const Piece& piece, const FaultTable& table, std::span<const uint32_t> inputs,
                         std::span<const uint32_t> constant) {
    auto map = std::make_shared<Map>();
    Map& p = *map;
    const size_t words = std::max<size_t>(1, piece.words()), columns = table.columns.size();
    const auto check = [&](std::span<const uint32_t> bits) {
        for (uint32_t b : bits)
            if (b >= 64 * words) throw std::invalid_argument("a bit is not in the row");
    };
    check(table.columns.bits), check(table.coins.bits), check(table.constant), check(constant);
    p.constant.assign(words, 0);
    for (std::span<const uint32_t> bits : {std::span<const uint32_t>(table.constant), constant})
        for (uint32_t b : bits) p.constant[b / 64] ^= uint64_t{1} << b % 64;
    const auto copy = [&](BitSets& to, size_t c) {
        to.bits.insert(to.bits.end(), table.columns.bits.begin() + table.columns.start[c], table.columns.bits.begin() + table.columns.start[c + 1]);
        to.start.push_back(to.bits.size());
    };
    BitSets given;
    std::vector<bool> fault(columns, true);
    for (uint32_t c : inputs) {
        if (c == kNone) {
            given.start.push_back(given.bits.size());
            continue;
        }
        if (c >= columns) throw std::invalid_argument("there is no such column");
        copy(given, c);
        fault[c] = false;
    }
    std::vector<std::pair<uint32_t, uint32_t>> order;  // of the faults: kind and column
    for (uint32_t c = 0; c < columns; c++)
        if (fault[c]) order.push_back({kind(table.rate[c], table.group[c] != 0), c});
    std::sort(order.begin(), order.end());
    double rate = 0;
    for (const auto& [kind, c] : order) {
        if (p.same.empty() || p.same.back().kind != kind) p.same.push_back({kind, static_cast<uint32_t>(p.group.size()), 0});
        p.same.back().count++;
        copy(p.columns, c);
        p.numbers.push_back(c);
        p.until.push_back(rate += table.rate[c]);
        p.group.push_back(table.group[c]);
    }
    p.bits = BitMap(given, words);
    p.coins = BitMap(table.coins, words);
    p.coin_count = static_cast<uint32_t>(table.coins.size());
    define(number, piece, std::move(map));
}

void PathSampler::learn(uint32_t number, std::span<const uint64_t> key, std::span<const uint64_t> outputs) {
    Definition& p = at(number);
    if (!p.map || p.end != Piece::kCompute || key.size() != words_for(p.key) || outputs.size() != words_for(p.outputs))
        throw std::invalid_argument("this is no entry for the table of the piece");
    p.table.insert_or_assign(Row(key.begin(), key.end()), Row(outputs.begin(), outputs.end()));
}

void PathSampler::link(uint32_t call, uint32_t value, uint32_t next) {
    Definition& p = at(call);
    if (!p.map || p.end != Piece::kCall || next >= pieces_.size()) throw std::invalid_argument("this is no way back to a caller");
    p.links.insert_or_assign(value, next);
}

// ---------------------------------------------------------------------------------------------------

// What one thread knows about its shots.
struct PathSampler::Run::Part {
    Run* run;
    struct Hit {  // the event that counts in a group of faults of which at most one happens
        uint32_t group, column, events;
    };
    std::vector<Shot> waiting;
    std::map<Outcome, uint64_t> outcomes;
    std::vector<uint64_t> visits;
    Row row, coins, key;
    std::vector<Hit> hits;
    std::map<std::pair<size_t, Row>, Path> paths;
};

// Makes the row at the end of a piece out of the bits at its start.
void PathSampler::play(const Definition& piece, Run::Shot& shot, Run::Part& part) const {
    const Map& p = *piece.map;
    Row& row = part.row;
    Run& run = *part.run;
    row.assign(p.constant.begin(), p.constant.end());
    p.bits.add(shot.bits.data(), row.data());
    if (p.coin_count) {
        part.coins.resize(words_for(p.coin_count));
        for (uint64_t& w : part.coins) w = next_word(shot.random);
        if (run.given_) {
            for (uint32_t i = shot.coins; i < std::min(uint32_t{64}, shot.coins + p.coin_count); i++) {
                const uint64_t bit = uint64_t{1} << (i - shot.coins);
                part.coins[0] = run.seeds_[shot.number] >> i & 1 ? part.coins[0] | bit : part.coins[0] & ~bit;
            }
            shot.coins += p.coin_count;
        }
        p.coins.add(part.coins.data(), row.data());
    }
    part.hits.clear();
    const bool route = run.trace_ == Run::kRoute;
    const size_t happened = shot.route.size() + 1;  // where the number of faults is
    if (route) shot.route.insert(shot.route.end(), {shot.piece, 0});
    // `event` is the place in the list if the fault is given, or kNone
    const auto happens = [&](uint32_t column, uint32_t event) {
        const uint32_t group = p.group[column];
        shot.clean = false;
        if (route) shot.route[happened]++, shot.route.insert(shot.route.end(), {p.numbers[column], event});
        if (group) {
            // Only the first event of a group counts. By chance they come in the order of their columns, and any of them can have
            // been the first one.
            const auto hit = std::find_if(part.hits.begin(), part.hits.end(), [&](const auto& h) { return h.group == group; });
            if (hit != part.hits.end()) {
                hit->events++;
                if (event != kNone || static_cast<double>(next_word(shot.random) >> 11) * 0x1p-53 * hit->events >= 1) return;
                flip(row, p.columns, std::exchange(hit->column, column));
            } else {
                part.hits.push_back({group, column, 1});
            }
        }
        flip(row, p.columns, column);
    };
    double at = shot.quiet;
    if (run.given_) {
        shot.passed.resize(std::max(shot.passed.size(), kinds_.size()));
        for (uint64_t e = shot.event; e < shot.last; e++) {
            const Run::Fault fault = run.faults_[e];
            for (const auto& s : p.same) {
                // a smaller number has been passed already, and gives a large difference here
                const uint32_t place = fault.number - shot.passed[s.kind];
                if (fault.kind != s.kind || fault.number < shot.passed[s.kind] || place >= s.count) continue;
                happens(s.first + place, static_cast<uint32_t>(e));
            }
        }
        for (const auto& s : p.same) {
            const uint64_t end = uint64_t{shot.passed[s.kind]} + s.count, limit = s.kind < run.limits_.size() ? run.limits_[s.kind] : 0;
            const uint64_t beyond = end - std::clamp<uint64_t>(limit, shot.passed[s.kind], end);
            const double one = kinds_[s.kind].rate, rate = one * static_cast<double>(beyond);
            for (; at < rate; at += run.mean_ * distance(shot.random))
                happens(s.first + s.count - static_cast<uint32_t>(beyond - std::min<uint64_t>(beyond - 1, static_cast<uint64_t>(at / one))), kNone);
            at -= rate;
            shot.late |= beyond > 0;
            shot.passed[s.kind] = static_cast<uint32_t>(end);
        }
        shot.quiet = at;
    } else {
        const double rate = p.until.empty() ? 0 : p.until.back();
        for (; at < rate; at += run.mean_ * distance(shot.random))
            happens(static_cast<uint32_t>(std::upper_bound(p.until.begin(), p.until.end(), at) - p.until.begin()), kNone);
        shot.quiet = at - rate;
    }
    shot.clean &= !piece.loud;
    if (piece.observables) {
        shot.observables |= piece.observables;
        shot.values ^= row[piece.observables_at()];
    }
    if (piece.recorded) {
        append(shot.record, shot.recorded, row.data() + piece.record_at(), piece.recorded);
        shot.recorded += piece.recorded;
    }
    shot.bits.swap(row);
}

// From the end of a piece to the next one. Returns false if the way is not known yet.
bool PathSampler::leave(const Definition& p, Run::Shot& shot, Run::Part& part) const {
    const auto key = shot.bits.begin() + p.key_at();
    switch (p.end) {
        case Piece::kAsk:
            shot.piece = p.next[*key & 1];
            if (keep_) append(shot.answers, shot.answered++, &*key, 1);
            break;
        case Piece::kCompute: {
            part.key.assign(key, key + words_for(p.key));
            const auto found = p.table.find(part.key);
            if (found == p.table.end()) return false;
            append(shot.bits, p.carried, found->second.data(), p.outputs);
            if (keep_) append(shot.record, shot.recorded, found->second.data(), p.outputs), shot.recorded += p.outputs;
            shot.piece = p.next[0];
            return true;
        }
        case Piece::kCall:
            shot.stack.insert(shot.stack.end(), key, key + words_for(p.key));
            shot.stack.push_back(shot.piece);
            shot.piece = p.next[0];
            break;
        case Piece::kReturn: {
            const Definition& caller = pieces_[shot.stack.back()];
            const auto found = caller.links.find(p.value);
            if (found == caller.links.end()) return false;
            const Row value = part_of(shot.bits, p.signs, p.carried - p.signs);
            const size_t rest = shot.stack.size() - 1 - words_for(caller.key);
            append(shot.bits, p.signs, shot.stack.data() + rest, caller.key);
            append(shot.bits, size_t{p.signs} + caller.key, value.data(), p.carried - p.signs);
            shot.stack.resize(rest);
            shot.piece = found->second;
            return true;
        }
        default: shot.piece = p.next[0];
    }
    shot.bits.resize(words_for(p.carried));
    return true;
}

void PathSampler::follow(Run::Shot& shot, Run::Part& part) const {
    for (;; shot.played = false) {
        const Definition& p = pieces_[shot.piece];
        if (!shot.played) {
            if (!p.map) break;
            part.visits[shot.piece]++;
            play(p, shot, part);
            shot.played = true;
        }
        if (p.end > Piece::kReturn || (p.end == Piece::kReturn && shot.stack.empty())) {
            part.outcomes[{p.end, shot.clean, shot.observables, shot.values}]++;
            if (part.run->given_) {  // no two threads have the same shot
                Run::Each& each = part.run->each_;
                each.ends[shot.number] = p.end, each.clean[shot.number] = shot.clean;
                each.observables[shot.number] = shot.observables, each.values[shot.number] = shot.values;
                each.coins[shot.number] = shot.coins, each.late[shot.number] = shot.late;
                if (part.run->trace_) each.passed[shot.number] = std::move(shot.passed);
                if (part.run->trace_ == Run::kRoute) each.route[shot.number] = std::move(shot.route);
            }
            if (!keep_ || p.end != Piece::kReturn) return;
            Path& path = part.paths[{shot.answered, shot.answers}];
            path.observables = shot.observables;
            path.numbers.push_back(shot.number);
            path.values.push_back(shot.values);
            path.clean.push_back(shot.clean);
            path.records.insert(path.records.end(), shot.record.begin(), shot.record.end());
            return;
        }
        if (!leave(p, shot, part)) break;
    }
    part.waiting.push_back(std::move(shot));
}

PathSampler::Run::Run(uint64_t seed, uint64_t first, uint64_t shots, double scale)
    : seed_(seed), next_(first), last_(first + shots), mean_(1 / scale) {
    if (!(scale > 0)) throw std::invalid_argument("the scale of the noise must be positive");
}

PathSampler::Run::Run(std::span<const uint64_t> seeds, std::span<const uint32_t> counts, std::span<const uint32_t> events,
                      std::span<const uint64_t> starts, double scale, Trace trace)
    : Run(0, 0, seeds.size(), scale) {
    given_ = true, trace_ = trace;
    seeds_.assign(seeds.begin(), seeds.end());
    if (counts.size() != seeds.size()) throw std::invalid_argument("every shot needs a seed and a number of events");
    if (starts.empty() || starts[0] != 0 || !std::is_sorted(starts.begin(), starts.end())) throw std::invalid_argument("starts must begin with 0 and grow");
    for (size_t k = 0; k + 1 < starts.size(); k++) limits_.push_back(starts[k + 1] - starts[k]);
    begins_.assign(1, 0);
    for (uint32_t n : counts) begins_.push_back(begins_.back() + n);
    if (begins_.back() != events.size()) throw std::invalid_argument("the counts do not add up to the number of events");
    for (uint32_t e : events) {
        if (e >= starts.back()) throw std::invalid_argument("there is no such fault");
        const auto kind = static_cast<uint32_t>(std::upper_bound(starts.begin(), starts.end(), e) - starts.begin() - 1);
        faults_.push_back({kind, static_cast<uint32_t>(e - starts[kind])});
    }
    each_.ends.resize(last_), each_.clean.resize(last_), each_.observables.resize(last_), each_.values.resize(last_);
    each_.coins.resize(last_), each_.late.resize(last_);
    if (trace) each_.passed.resize(last_);
    if (trace == kRoute) each_.route.resize(last_);
}

void PathSampler::Run::go_on(const PathSampler& sampler, unsigned threads) {
    if (sampler.pieces_.empty()) throw std::invalid_argument("the first piece is missing");
    std::vector<Shot> old = std::exchange(waiting_, {});
    const uint64_t first = std::exchange(next_, last_), fresh = last_ - first, olds = (old.size() + kChunk - 1) / kChunk;
    std::deque<Part> parts;
    std::mutex mutex;
    const auto part = [&] {
        const std::lock_guard lock(mutex);
        parts.emplace_back().visits.resize(sampler.size());
        parts.back().run = this;
        return &parts.back();
    };
    parallel_for(olds + (fresh + kChunk - 1) / kChunk, threads, part, [&](Part* mine, uint64_t item) {
        if (item < olds) {
            for (size_t i = item * kChunk; i < std::min<size_t>(old.size(), (item + 1) * kChunk); i++) sampler.follow(old[i], *mine);
            return;
        }
        const uint64_t from = (item - olds) * kChunk;
        for (uint64_t i = from; i < std::min(fresh, from + kChunk); i++) {
            Shot shot;
            shot.number = first + i;
            if (given_) {
                seed_state(seeds_[shot.number], Stream::kPathEvents, 0, shot.random.data());
                shot.event = begins_[shot.number], shot.last = begins_[shot.number + 1];
            } else {
                seed_state(seed_, Stream::kPaths, shot.number, shot.random.data());
            }
            shot.quiet = mean_ * distance(shot.random);
            sampler.follow(shot, *mine);
        }
    });
    visits_.resize(sampler.size());
    for (Part& p : parts) {
        std::move(p.waiting.begin(), p.waiting.end(), std::back_inserter(waiting_));
        for (const auto& [outcome, shots] : p.outcomes) outcomes_[outcome] += shots;
        for (size_t i = 0; i < visits_.size(); i++) visits_[i] += p.visits[i];
        for (auto& [answers, path] : p.paths) {
            Path& all = paths_[answers];
            all.observables = path.observables;
            const auto add = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
            add(all.numbers, path.numbers), add(all.values, path.values), add(all.clean, path.clean), add(all.records, path.records);
        }
    }
}

std::vector<PathSampler::Question> PathSampler::Run::questions(const PathSampler& sampler) const {
    std::vector<Question> all;
    for (const Shot& shot : waiting_) {
        const Definition& p = sampler.pieces_[shot.piece];
        if (!shot.played) all.push_back({shot.piece, {}});
        else if (p.end == Piece::kReturn) all.push_back({static_cast<uint32_t>(shot.stack.back()), {p.value}});
        else all.push_back({shot.piece, Row(shot.bits.begin() + p.key_at(), shot.bits.begin() + p.key_at() + words_for(p.key))});
    }
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    return all;
}

}  // namespace scaler
