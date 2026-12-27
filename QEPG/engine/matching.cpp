#include "matching.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace scaler {

namespace {

constexpr uint32_t nowhere = std::numeric_limits<uint32_t>::max();
constexpr int64_t never = std::numeric_limits<int64_t>::max();

MatchingLink reversed(const MatchingLink& link) { return {link.b, link.a, {link.edges.rbegin(), link.edges.rend()}}; }

}  // namespace

Matching::Matching(uint32_t detectors, std::span<const uint32_t> from, std::span<const uint32_t> to, std::span<const int64_t> weight)
    : detectors_(detectors), first_(detectors + 2) {
    if (from.size() != to.size() || from.size() != weight.size()) throw std::invalid_argument("each edge needs two ends and a weight");
    for (size_t i = 0; i < from.size(); i++) {
        if (from[i] >= detectors || to[i] > detectors || from[i] == to[i])
            throw std::invalid_argument("an edge joins two different detectors, or one and the boundary");
        first_[from[i] + 1]++;
        first_[to[i] + 1]++;
    }
    for (uint32_t a = 0; a <= detectors; a++) first_[a + 1] += first_[a];
    halves_.resize(first_.back());
    std::vector<uint32_t> next(first_.begin(), first_.end() - 1);
    both_.resize(from.size());
    for (uint32_t i = 0; i < from.size(); i++) {
        both_[i] = {next[from[i]]++, next[to[i]]++};
        halves_[both_[i][0]] = {to[i], i, 0};
        halves_[both_[i][1]] = {from[i], i, 0};
        set_weight(i, weight[i]);
    }
}

void Matching::set_weight(uint32_t edge, int64_t weight) {
    if (weight < 0 || weight % 2 || weight >= int64_t{1} << 40) throw std::invalid_argument("weights must be even and not negative");
    for (const uint32_t k : both_[edge]) halves_[k].weight = weight;
}

Matching::Work::Work(const Matching& matching)
    : graph(matching), region(matching.detectors_, none), arrival(matching.detectors_), before(matching.detectors_),
      over(matching.detectors_), chosen(matching.halves_.size() / 2) {}

// A new region without neighbours in the tree.
int Matching::Work::add() {
    if (used == regions.size()) regions.emplace_back();
    Region& r = regions[used];
    r.radius = 0;
    r.blossom = r.mate = r.up = none;
    r.label = frozen;
    r.shell.clear();
    r.parts.clear();
    r.around.clear();
    return static_cast<int>(used++);
}

int Matching::Work::top_of(uint32_t detector) const {
    int r = region[detector];
    while (r >= 0 && regions[r].blossom != none) r = regions[r].blossom;
    return r;
}

// How far the regions around a detector have grown past it.
int64_t Matching::Work::cover(uint32_t detector) const {
    int64_t sum = -arrival[detector];
    for (int r = region[detector]; r != none; r = regions[r].blossom) sum += regions[r].radius;
    return sum;
}

// Match `from`, an outer region, with `to`, and all regions between `from` and the root with one another. This ends the tree.
void Matching::Work::augment(int from, int to, MatchingLink link) {
    if (to != boundary) {
        regions[to].mate = from;
        regions[to].by = reversed(link);
    }
    for (int x = from;;) {
        const int below = regions[x].up;
        regions[x].mate = to;
        regions[x].by = std::move(link);
        if (below == none) break;
        const int next = regions[below].up;
        link = reversed(regions[below].rise);
        regions[below].mate = next;
        regions[below].by = std::move(regions[below].rise);
        to = below;
        x = next;
    }
    for (int r : tree) {
        regions[r].label = frozen;
        regions[r].up = none;
    }
    tree.clear();
}

// Two outer regions meet: they and the regions between them and their common ancestor become one region, a blossom.
void Matching::Work::join(int from, int to, MatchingLink link) {
    std::vector<int> left, right;
    for (int x = from; x != none; x = regions[x].up) left.push_back(x);
    for (int x = to; x != none; x = regions[x].up) right.push_back(x);
    int root = none;
    while (!left.empty() && !right.empty() && left.back() == right.back()) {
        root = left.back();
        left.pop_back();
        right.pop_back();
    }
    const int b = add();
    std::vector<int> parts{root};
    std::vector<MatchingLink> around;
    for (size_t i = left.size(); i-- > 0;) {
        around.push_back(reversed(regions[left[i]].rise));
        parts.push_back(left[i]);
    }
    around.push_back(std::move(link));
    for (int x : right) {
        parts.push_back(x);
        around.push_back(regions[x].rise);
    }
    // if `to` is the ancestor itself, the cycle is closed by the link
    Region& r = regions[b];
    r.label = outer;
    r.up = regions[root].up;
    r.rise = regions[root].rise;
    r.mate = regions[root].mate;
    r.by = regions[root].by;
    r.parts = std::move(parts);
    r.around = std::move(around);
    for (int x : r.parts) {
        regions[x].blossom = b;
        regions[x].label = frozen;
    }
    if (r.mate >= 0) regions[r.mate].mate = b;
    std::erase_if(tree, [&](int x) { return regions[x].blossom != none; });
    for (int x : tree)
        if (regions[x].up != none && regions[regions[x].up].blossom == b) regions[x].up = b;
    tree.push_back(b);
}

int Matching::Work::part_with(int blossom, uint32_t detector) const {
    int r = region[detector];
    while (regions[r].blossom != blossom) r = regions[r].blossom;
    const std::vector<int>& parts = regions[blossom].parts;
    return static_cast<int>(std::find(parts.begin(), parts.end(), r) - parts.begin());
}

// An inner blossom of radius zero falls apart. The parts on the even way between its two neighbours stay in the tree.
void Matching::Work::shatter(int blossom) {
    const int from = part_with(blossom, regions[blossom].rise.a), to = part_with(blossom, regions[blossom].by.a);
    Region r = std::move(regions[blossom]);
    const int size = static_cast<int>(r.parts.size()), up = r.up, mate = r.mate;
    regions[blossom] = {};  // it stays in the list, empty
    regions[blossom].blossom = regions[blossom].mate = none;
    const bool forward = (to - from + size) % size % 2 == 0;
    const auto next = [&](int i) { return forward ? (i + 1) % size : (i + size - 1) % size; };
    const auto link = [&](int i) { return forward ? r.around[i] : reversed(r.around[next(i)]); };  // from part i to the next one
    for (int x : r.parts) regions[x].blossom = regions[x].up = none;
    std::erase(tree, blossom);
    int above = up;
    MatchingLink rise = std::move(r.rise);
    for (int i = from;; i = next(i)) {
        const bool is_inner = regions[above].label == outer;
        Region& x = regions[r.parts[i]];
        x.label = is_inner ? inner : outer;
        x.up = above;
        x.rise = rise;
        if (!is_inner) {
            x.mate = above;
            x.by = rise;
        }
        tree.push_back(r.parts[i]);
        if (i == to) {
            x.mate = mate;
            x.by = r.by;
            regions[mate].mate = regions[mate].up = r.parts[i];
            break;
        }
        const MatchingLink on = link(i);
        if (is_inner) {
            x.mate = r.parts[next(i)];
            x.by = on;
        }
        above = r.parts[i];
        rise = reversed(on);
    }
    for (int i = next(to); i != from; i = next(next(i))) {
        const int j = next(i);
        const MatchingLink on = link(i);
        regions[r.parts[i]].mate = r.parts[j];
        regions[r.parts[i]].by = on;
        regions[r.parts[j]].mate = r.parts[i];
        regions[r.parts[j]].by = reversed(on);
        regions[r.parts[i]].label = regions[r.parts[j]].label = frozen;
    }
}

// Grow the tree of an unmatched region until it is matched. Returns false if this cannot happen.
bool Matching::Work::grow(int root) {
    enum Event { nothing, meets_boundary, meets, arrives, leaves, falls_apart, vanishes };
    regions[root].label = outer;
    tree.assign(1, root);
    for (;;) {
        int64_t best = never;
        Event event = nothing;
        int who = none, whom = none;
        uint32_t at = 0, there = 0, edge = 0;
        const auto look = [&](auto&& self, int part, int top, int64_t base) -> void {
            base += regions[part].radius;
            for (uint32_t a : regions[part].shell) {
                const int64_t covered = base - arrival[a];
                for (uint32_t k = graph.first_[a]; k < graph.first_[a + 1]; k++) {
                    const Half& h = graph.halves_[k];
                    int64_t slack = h.weight - covered;
                    Event kind = meets_boundary;
                    int other = boundary;
                    if (h.other != graph.detectors_) {
                        other = top_of(h.other);
                        if (other == top) continue;
                        if (other == none) kind = arrives;
                        else {
                            if (regions[other].label == inner) continue;
                            slack -= cover(h.other);
                            if (regions[other].label == outer) slack /= 2;
                            kind = meets;
                        }
                    }
                    if (slack < best) best = slack, event = kind, who = top, whom = other, at = a, there = h.other, edge = h.edge;
                }
            }
            for (int x : regions[part].parts) self(self, x, top, base);
        };
        for (int r : tree) {
            if (regions[r].label == outer) look(look, r, r, 0);
            else {
                const Region& x = regions[r];
                const bool leaf = x.parts.empty();
                const bool alone = x.shell.size() == (leaf ? 1u : 0u);
                const int64_t left = alone ? x.radius : x.radius - arrival[x.shell.back()];
                if (left < best) best = left, event = alone ? (leaf ? vanishes : falls_apart) : leaves, who = r;
            }
        }
        if (event == nothing) return false;
        for (int r : tree) regions[r].radius += regions[r].label == outer ? best : -best;
        switch (event) {
            case arrives:
                region[there] = who;
                arrival[there] = regions[who].radius;
                before[there] = at;
                over[there] = edge;
                regions[who].shell.push_back(there);
                touched.push_back(there);
                break;
            case leaves:
                region[regions[who].shell.back()] = none;
                regions[who].shell.pop_back();
                break;
            case falls_apart: shatter(who); break;
            case vanishes: {  // the regions on both sides meet at its detector
                const Region& x = regions[who];
                MatchingLink on = reversed(x.by);
                on.b = x.rise.b;
                on.edges.insert(on.edges.end(), x.rise.edges.begin(), x.rise.edges.end());
                join(x.mate, x.up, std::move(on));
                break;
            }
            case meets_boundary: augment(who, boundary, link(at, there, edge)); return true;
            default: {
                MatchingLink on = link(at, there, edge);
                if (regions[whom].label == outer) join(who, whom, std::move(on));
                else if (regions[whom].mate < 0) {
                    augment(who, whom, std::move(on));
                    return true;
                } else {
                    Region& x = regions[whom];
                    Region& y = regions[x.mate];
                    x.label = inner;
                    x.up = who;
                    x.rise = reversed(on);
                    y.label = outer;
                    y.up = whom;
                    y.rise = y.by;
                    tree.push_back(whom);
                    tree.push_back(x.mate);
                }
            }
        }
    }
}

void Matching::Work::toggle(const std::vector<uint32_t>& edges) {
    for (uint32_t e : edges) chosen[e] ^= 1;
}

// The errors from the detector that fired in the region of `a`, along the way of this region and over `edge`, to the one in the region
// of `b`, or to the boundary.
MatchingLink Matching::Work::link(uint32_t a, uint32_t b, uint32_t edge) const {
    MatchingLink out;
    for (; before[a] != nowhere; a = before[a]) out.edges.push_back(over[a]);
    std::reverse(out.edges.begin(), out.edges.end());
    out.edges.push_back(edge);
    if (b != graph.detectors_)
        for (; before[b] != nowhere; b = before[b]) out.edges.push_back(over[b]);
    out.a = a;
    out.b = b;
    return out;
}

// Match all detectors that fired in a region with one another, except for `source`.
void Matching::Work::settle(int blossom, uint32_t source) {
    const size_t size = regions[blossom].parts.size();
    if (size == 0) return;
    const size_t first = static_cast<size_t>(part_with(blossom, source));
    settle(regions[blossom].parts[first], source);
    for (size_t k = 1; k < size; k += 2) {
        const size_t i = (first + k) % size, j = (i + 1) % size;
        const MatchingLink& link = regions[blossom].around[i];
        toggle(link.edges);
        settle(regions[blossom].parts[i], link.a);
        settle(regions[blossom].parts[j], link.b);
    }
}

// Write the heights of a hill: the detectors that the region reached itself are lower than its top, those of its parts are at the top.
void Matching::Work::pour(int part, uint32_t whole, int64_t top, Answer& answer) const {
    for (uint32_t a : regions[part].shell) {
        const int64_t height = static_cast<uint32_t>(part) == whole ? top - arrival[a] : top;
        if (height <= 0) continue;
        answer.place.push_back(a);
        answer.height.push_back(height);
    }
    for (int x : regions[part].parts) pour(x, whole, top, answer);
}

void Matching::solve(std::span<const uint32_t> fired, Work& work, Answer& answer) const {
    Work& w = work;
    answer.edges.clear();
    answer.start.assign(1, 0);
    answer.top.clear();
    answer.place.clear();
    answer.height.clear();
    for (uint32_t a : fired) {
        const int r = w.add();
        w.regions[r].shell.push_back(a);
        w.region[a] = r;
        w.arrival[a] = 0;
        w.before[a] = nowhere;
        w.touched.push_back(a);
    }
    answer.solved = true;
    for (size_t r = 0; r < fired.size() && answer.solved; r++)
        if (w.top_of(fired[r]) == static_cast<int>(r) && w.regions[r].mate == Work::none) answer.solved = w.grow(static_cast<int>(r));
    if (answer.solved) {
        for (size_t r = 0; r < w.used; r++) {
            const Work::Region& x = w.regions[r];
            if (x.radius > 0) {
                w.pour(static_cast<int>(r), static_cast<uint32_t>(r), x.radius, answer);
                answer.top.push_back(x.radius);
                answer.start.push_back(static_cast<uint32_t>(answer.place.size()));
            }
            if (x.blossom != Work::none || x.mate == Work::none) continue;
            w.settle(static_cast<int>(r), x.by.a);
            if (x.mate == Work::boundary || static_cast<int>(r) < x.mate) w.toggle(x.by.edges);
        }
        for (uint32_t a : w.touched)  // each error that was taken lies at a detector that some region reached
            for (uint32_t k = first_[a]; k < first_[a + 1]; k++)
                if (uint8_t& taken = w.chosen[halves_[k].edge]) {
                    taken = 0;
                    answer.edges.push_back(halves_[k].edge);
                }
    }
    for (uint32_t a : w.touched) w.region[a] = Work::none;
    w.touched.clear();
    w.tree.clear();
    w.used = 0;
}

}  // namespace scaler
