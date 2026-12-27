#include "checked.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <stdexcept>
#include <utility>

#include "parallel.hpp"

namespace scaler {

static std::vector<int64_t> doubled(std::span<const uint32_t> weight) {
    std::vector<int64_t> out;
    out.reserve(weight.size());
    for (const uint32_t w : weight) {
        if (w == 0 || w >> 31) throw std::invalid_argument("the weight of an edge must be positive and below 2^31");
        out.push_back(2 * static_cast<int64_t>(w));
    }
    return out;
}

static Matching matching_on(const MatchingGraph& g) {
    if (g.flips.size() != g.from.size()) throw std::invalid_argument("every edge needs its observables");
    if (g.observables > 32) throw std::invalid_argument("at most 32 observables are possible");
    return Matching(g.detectors, g.from, g.to, doubled(g.weight));
}

// Whether there is room for the tables: `ready` in Certified.lean.
static void check_size(size_t start, const MatchingGraph& g, size_t longest) {
    if (start + 11 + 13 * g.from.size() + 5 * size_t{g.detectors} + longest >= size_t{1} << 30)
        throw std::invalid_argument("the graph is too large");
}

MatchingTables::MatchingTables(const MatchingGraph& g, size_t start) : start_(start), detectors_(g.detectors), edges_(g.from.size()) {
    const size_t n = detectors_, m = edges_;
    std::vector<std::vector<uint32_t>> near(n);  // of each detector: the edges
    for (uint32_t e = 0; e < m; e++) {
        near[g.from[e]].push_back(e);
        if (g.to[e] < n && g.to[e] != g.from[e]) near[g.to[e]].push_back(e);
    }
    size_t entries = 0;
    for (const auto& l : near) entries += l.size();
    const size_t table = start + 8, lists = table + 4 * m, height = lists + 2 * n + 2 * entries + n + 1, rooms = height + n + 1;
    fired_ = height - n - 1;
    tables_.reserve(rooms + m - start);
    for (const size_t x : {n, fired_, height, rooms + m, size_t{0}, table, lists, m}) tables_.push_back(static_cast<uint32_t>(x));
    for (size_t e = 0; e < m; e++) tables_.insert(tables_.end(), {g.from[e], g.to[e], 2 * g.weight[e], g.flips[e]});
    size_t first = lists + 2 * n;
    for (const auto& l : near) {
        tables_.push_back(static_cast<uint32_t>(first));
        tables_.push_back(static_cast<uint32_t>(l.size()));
        first += 2 * l.size();
    }
    for (uint32_t a = 0; a < n; a++)
        for (const uint32_t e : near[a]) {
            tables_.push_back(g.from[e] == a ? g.to[e] : g.from[e]);
            tables_.push_back(static_cast<uint32_t>(rooms + e));
        }
    tables_.resize(rooms - start, 0);
    for (const uint32_t w : g.weight) tables_.push_back(2 * w);
}

void MatchingTables::write(std::vector<uint32_t>& memory) const {
    if (memory.size() < words()) memory.resize(words());
    std::copy(tables_.begin(), tables_.end(), memory.begin() + static_cast<std::ptrdiff_t>(start_));
}

void MatchingTables::fill(std::vector<uint32_t>& memory, std::span<const uint32_t> fired, std::span<const uint32_t> proposal) const {
    memory[start_ + 4] = static_cast<uint32_t>(proposal.size());
    auto to = memory.begin() + static_cast<std::ptrdiff_t>(words());
    *to++ = static_cast<uint32_t>(fired.size());
    to = std::copy(fired.begin(), fired.end(), to);
    std::copy(proposal.begin(), proposal.end(), to);
}

// The program changes the tables of the detectors and of the weights. If it accepts, those of the detectors are zero again, but for the
// place of the boundary.
void MatchingTables::restore(std::vector<uint32_t>& memory, bool accepted) const {
    const size_t from = accepted ? words() - edges_ : fired_;
    std::copy(tables_.begin() + static_cast<std::ptrdiff_t>(from - start_), tables_.end(), memory.begin() + static_cast<std::ptrdiff_t>(from));
    memory[fired_ + detectors_] = 0;
}

static void find_fired(const uint8_t* det, uint32_t detectors, std::vector<uint32_t>& fired) {
    fired.clear();
    for (uint32_t i = 0; i < detectors; i += 8)
        for (unsigned bits = det[i / 8]; bits; bits &= bits - 1)
            if (const uint32_t d = i + static_cast<uint32_t>(std::countr_zero(bits)); d < detectors) fired.push_back(d);
}

// The program refuses a proposal that is empty or cut off.
static void write_proposal(const Matching::Answer& answer, size_t longest, std::vector<uint32_t>& words) {
    words.clear();
    if (!answer.solved) return;
    words.push_back(static_cast<uint32_t>(answer.top.size()));
    for (size_t h = 0; h < answer.top.size(); h++) {
        words.push_back(answer.start[h + 1] - answer.start[h]);
        words.push_back(static_cast<uint32_t>(answer.top[h]));
        for (uint32_t k = answer.start[h]; k < answer.start[h + 1]; k++) {
            words.push_back(answer.place[k]);
            words.push_back(static_cast<uint32_t>(answer.height[k]));
        }
    }
    words.push_back(static_cast<uint32_t>(answer.edges.size()));
    words.insert(words.end(), answer.edges.begin(), answer.edges.end());
    if (words.size() > longest) words.resize(longest);
}

// Every thread has a worker with a `memory`: `load(det)` prepares it for a shot, and `restore(accepted)` cleans it.
template <class Worker, class Decoder>
static void decode_with(const Decoder& self, const Processor& processor, const uint8_t* det, uint8_t* obs, uint8_t* verdict, uint64_t* steps,
                        uint64_t shots, unsigned threads) {
    const size_t in = (self.detectors() + 7) / 8, out = (self.observables() + 7) / 8;
    constexpr uint64_t together = 64;
    parallel_for((shots + together - 1) / together, threads, [&] { return Worker(self); }, [&](Worker& w, uint64_t block) {
        for (uint64_t shot = block * together; shot < std::min(shots, (block + 1) * together); shot++) {
            w.load(det + shot * in);
            const Processor::Result r = processor.run(w.memory);
            const bool good = Processor::judge(r) == Processor::accepted;
            w.restore(good);
            verdict[shot] = Processor::judge(r);
            steps[shot] = r.steps;
            for (size_t i = 0; i < out; i++) obs[shot * out + i] = static_cast<uint8_t>(good ? r.reg[24] >> 8 * i : 0);
        }
    });
}

// ---- one pass

CheckedMatching::CheckedMatching(const MatchingGraph& graph, std::span<const uint32_t> code)
    : detectors_(graph.detectors), observables_(graph.observables), matching_(matching_on(graph)), tables_(graph, 0), processor_(code) {
    check_size(0, graph, longest);
}

struct CheckedMatching::Worker {
    explicit Worker(const CheckedMatching& m) : self(m), work(m.matching_) { m.tables_.write(memory); }

    void load(const uint8_t* det) {
        find_fired(det, self.detectors_, fired);
        self.matching_.solve(fired, work, answer);
        write_proposal(answer, longest, words);
        memory.resize(self.tables_.end(fired, words));
        self.tables_.fill(memory, fired, words);
    }

    void restore(bool accepted) { self.tables_.restore(memory, accepted); }

    const CheckedMatching& self;
    Matching::Work work;
    Matching::Answer answer;
    std::vector<uint32_t> fired, words, memory;
};

std::vector<uint32_t> CheckedMatching::propose(const uint8_t* det) const {
    Worker w(*this);
    w.load(det);
    return w.words;
}

std::vector<uint32_t> CheckedMatching::image(const uint8_t* det, std::span<const uint32_t> proposal) const {
    std::vector<uint32_t> fired, memory;
    find_fired(det, detectors_, fired);
    proposal = proposal.first(std::min<size_t>(proposal.size(), longest));
    tables_.write(memory);
    memory.resize(tables_.end(fired, proposal));
    tables_.fill(memory, fired, proposal);
    return memory;
}

void CheckedMatching::decode(const uint8_t* det, uint8_t* obs, uint8_t* verdict, uint64_t* steps, uint64_t shots, unsigned threads) const {
    decode_with<Worker>(*this, processor_, det, obs, verdict, steps, shots, threads);
}

// ---- two passes

MatchingRules::MatchingRules(std::vector<MatchingRule> rules, size_t edges) : list(std::move(rules)), first(edges + 1) {
    if (!std::is_sorted(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.cause < b.cause; }))
        throw std::invalid_argument("the rules must be sorted by their causes");
    for (const MatchingRule& r : list) {
        if (r.cause >= edges || r.edge >= edges || r.weight >> 31) throw std::invalid_argument("a rule names two edges and a weight below 2^31");
        first[r.cause + 1]++;
    }
    for (size_t e = 0; e < edges; e++) first[e + 1] += first[e];
}

// Matching with the weights that the rules make of the errors of the first pass. `weight` has twice the weight of each edge.
struct SecondPass {
    SecondPass(const MatchingRules& r, const std::vector<int64_t>& w, const Matching& m) : rules(r), weight(w), matching(m), work(matching) {}

    void solve(const std::vector<uint32_t>& fired, const std::vector<uint32_t>& found, Matching::Answer& answer) {
        lowered.clear();
        for (const uint32_t e : found)
            for (uint32_t k = rules.first[e]; k < rules.first[e + 1]; k++) lowered.push_back(k);
        // the least of several weights for an edge comes last
        std::ranges::sort(lowered, std::greater{}, [&](uint32_t k) { return rules.list[k].weight; });
        for (const uint32_t k : lowered) {
            const MatchingRule& r = rules.list[k];
            matching.set_weight(r.edge, std::min(weight[r.edge], 2 * static_cast<int64_t>(r.weight)));
        }
        matching.solve(fired, work, answer);
        for (const uint32_t k : lowered) matching.set_weight(rules.list[k].edge, weight[rules.list[k].edge]);
    }

    const MatchingRules& rules;
    const std::vector<int64_t>& weight;
    Matching matching;
    Matching::Work work;
    std::vector<uint32_t> lowered;  // the rules that apply
};

// Where the tables of the first pass start: after the sizes, two words for each edge, and three for each rule.
static size_t after_rules(size_t edges, size_t rules) { return 8 + 2 * edges + 3 * rules; }

CheckedCorrelated::CheckedCorrelated(const MatchingGraph& graph, std::vector<MatchingRule> rules, std::span<const uint32_t> code)
    : detectors_(graph.detectors), observables_(graph.observables), longest_(65536 + 64 * graph.detectors), weight_(doubled(graph.weight)),
      rules_(std::move(rules), graph.from.size()), matching_(matching_on(graph)),
      one_(graph, after_rules(graph.from.size(), rules_.list.size())), two_(graph, one_.words() + 1 + graph.detectors + longest_),
      processor_(code) {
    const size_t m = graph.from.size(), count = rules_.list.size();
    check_size(19 + 15 * m + 3 * count + 5 * size_t{detectors_} + longest_, graph, longest_);
    memory_ = {static_cast<uint32_t>(after_rules(m, count)), static_cast<uint32_t>(one_.words() + 1 + detectors_ + longest_), 0, 0, 0,
               0, 0, static_cast<uint32_t>(m)};
    for (size_t e = 0; e < m; e++) {
        memory_.push_back(static_cast<uint32_t>(after_rules(m, rules_.first[e])));
        memory_.push_back(rules_.first[e + 1] - rules_.first[e]);
    }
    for (const MatchingRule& r : rules_.list) {
        for (const size_t place : two_.places(r.edge)) memory_.push_back(static_cast<uint32_t>(place));
        memory_.push_back(2 * r.weight);
    }
    one_.write(memory_);
    two_.write(memory_);
}

struct CheckedCorrelated::Worker {
    explicit Worker(const CheckedCorrelated& m) : self(m), work(m.matching_), second(m.rules_, m.weight_, m.matching_), memory(m.memory_) {}

    void load(const uint8_t* det) {
        find_fired(det, self.detectors_, fired);
        self.matching_.solve(fired, work, answer);
        std::ranges::sort(answer.edges);  // the program reads them in this order, so that no edge counts twice
        write_proposal(answer, self.longest_, words[0]);
        second.solve(fired, answer.edges, other);
        write_proposal(other, self.longest_, words[1]);
        fill();
    }

    void fill() {
        memory.resize(self.two_.end(fired, words[1]));
        self.one_.fill(memory, fired, words[0]);
        self.two_.fill(memory, fired, words[1]);
    }

    void restore(bool accepted) {
        self.one_.restore(memory, accepted);
        self.two_.restore(memory, accepted);
        const auto used = memory.begin() + static_cast<std::ptrdiff_t>(self.one_.words());
        std::fill(used, memory.begin() + static_cast<std::ptrdiff_t>(self.one_.end(fired, words[0])), 0);
        for (const uint32_t k : second.lowered) {
            const uint32_t e = self.rules_.list[k].edge;
            memory[self.two_.places(e)[0]] = static_cast<uint32_t>(self.weight_[e]);
        }
    }

    const CheckedCorrelated& self;
    Matching::Work work;
    SecondPass second;
    Matching::Answer answer, other;
    std::array<std::vector<uint32_t>, 2> words;
    std::vector<uint32_t> fired, memory;
};

std::array<std::vector<uint32_t>, 2> CheckedCorrelated::propose(const uint8_t* det) const {
    Worker w(*this);
    w.load(det);
    return w.words;
}

std::vector<uint32_t> CheckedCorrelated::image(const uint8_t* det, const std::array<std::vector<uint32_t>, 2>& proposals) const {
    Worker w(*this);
    find_fired(det, detectors_, w.fired);
    w.words = proposals;
    for (auto& words : w.words)
        if (words.size() > longest_) words.resize(longest_);
    w.fill();
    return w.memory;
}

void CheckedCorrelated::decode(const uint8_t* det, uint8_t* obs, uint8_t* verdict, uint64_t* steps, uint64_t shots, unsigned threads) const {
    decode_with<Worker>(*this, processor_, det, obs, verdict, steps, shots, threads);
}

}  // namespace scaler
