// Python bindings of the exact sum over the second sector of the faults.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

#include "parallel.hpp"
#include "py_util.hpp"
#include "sectors.hpp"

namespace scaler {

namespace {

template <class T>
std::vector<std::vector<T>> split(const Array<uint32_t>& counts, const Array<T>& all, const char* what) {
    const auto n = to_span(counts);
    const auto values = to_span(all);
    std::vector<std::vector<T>> out;
    size_t at = 0;
    for (uint32_t c : n) {
        if (values.size() - at < c) throw std::invalid_argument(std::string("too few ") + what);
        out.emplace_back(values.begin() + at, values.begin() + at + c);
        at += c;
    }
    if (at != values.size()) throw std::invalid_argument(std::string("too many ") + what);
    return out;
}

}  // namespace

void bind_sectors(py::module_& m) {
    py::class_<FiredSets>(m, "FiredSets", "Which classes of faults of the first sector fire, if no detector of this sector does. See sectors.hpp.")
        .def(py::init([](const std::vector<uint32_t>& grow, const std::vector<int32_t>& close, const Array<uint32_t>& counts, const Array<uint64_t>& masks, const Array<double>& odds,
                         const Array<uint32_t>& numbers, uint32_t most, uint64_t limit) {
                 const auto mask = split(counts, masks, "masks");
                 const auto odd = split(counts, odds, "odds");
                 const auto number = split(counts, numbers, "numbers");
                 if (close.size() != grow.size() || mask.size() != grow.size()) throw std::invalid_argument("expected the same number of steps everywhere");
                 std::vector<FiredSets::Step> steps(grow.size());
                 for (size_t k = 0; k < steps.size(); k++) {
                     steps[k].grow = grow[k];
                     steps[k].close = close[k];
                     for (size_t i = 0; i < mask[k].size(); i++) steps[k].classes.push_back({mask[k][i], odd[k][i], number[k][i]});
                 }
                 py::gil_scoped_release release;
                 return new FiredSets(std::move(steps), most, limit);
             }),
             py::arg("grow"), py::arg("close"), py::arg("counts"), py::arg("masks"), py::arg("odds"), py::arg("numbers"), py::arg("most"), py::arg("limit"),
             "Step k brings grow[k] new bits, has counts[k] of the classes (masks, odds, numbers), and closes the bit at place close[k] (none if this is -1). "
             "Sets with `most` classes or more count together. More than `limit` bytes are refused.")
        .def_property_readonly("bits", &FiredSets::bits)
        .def_property_readonly("probability", [](const FiredSets& s) { return to_numpy(std::vector<double>(s.probability())); },
                               "That n classes fire and leave this pattern of the bits that stay: number (n << bits) + pattern.")
        .def(
            "draw",
            [](const FiredSets& s, uint32_t n, uint64_t pattern, uint64_t sets, uint64_t seed, unsigned threads) {
                std::vector<uint32_t> counts, all;
                {
                    py::gil_scoped_release release;
                    for (const auto& set : s.draw(n, pattern, sets, seed, threads)) {
                        counts.push_back(static_cast<uint32_t>(set.size()));
                        all.insert(all.end(), set.begin(), set.end());
                    }
                }
                return py::make_tuple(to_numpy(std::move(counts)), to_numpy(std::move(all)));
            },
            py::arg("n"), py::arg("pattern"), py::arg("sets"), py::arg("seed"), py::arg("threads") = 0,
            "Independent sets with their true probabilities, given n and the pattern: how many classes each has, and all these classes, one set after the other.");
    py::class_<SectorSum>(m, "SectorSum", "The probabilities of all faults of the second sector, added up for given faults of the first one. See sectors.hpp.")
        .def(py::init([](const std::vector<uint32_t>& grow, const std::vector<int32_t>& close, const std::vector<uint32_t>& row, const Array<uint32_t>& counts,
                         const Array<uint64_t>& masks, const Array<double>& odds, const Array<int32_t>& owners, std::vector<double> still, uint32_t rows) {
                 constexpr int32_t kAlways = INT32_MAX;
                 const auto mask = split(counts, masks, "masks");
                 const auto odd = split(counts, odds, "odds");
                 const auto owner = split(counts, owners, "owners");
                 if (close.size() != grow.size() || row.size() != grow.size() || mask.size() != grow.size()) throw std::invalid_argument("expected the same number of steps everywhere");
                 std::vector<SectorSum::Step> steps(grow.size());
                 for (size_t k = 0; k < steps.size(); k++) {
                     steps[k].grow = grow[k];
                     steps[k].close = close[k];
                     steps[k].row = row[k];
                     for (size_t i = 0; i < mask[k].size(); i++)
                         (owner[k][i] == kAlways ? steps[k].always : steps[k].optional).push_back({mask[k][i], odd[k][i], owner[k][i]});
                 }
                 py::gil_scoped_release release;
                 return new SectorSum(std::move(steps), std::move(still), rows);
             }),
             py::arg("grow"), py::arg("close"), py::arg("row"), py::arg("counts"), py::arg("masks"), py::arg("odds"), py::arg("owners"), py::arg("still"), py::arg("rows"),
             "Step k brings grow[k] new bits, has counts[k] of the faults (masks, odds, owners), and closes the bit at place close[k], which is called "
             "row[k] (none if this is -1). owners: 2^31 - 1 if the fault is always there, the class, or -1 - the coin.")
        .def_property_readonly("bits", &SectorSum::bits)
        .def(
            "run",
            [](const SectorSum& s, const Array<uint32_t>& class_counts, const Array<uint32_t>& classes, const Array<uint32_t>& coin_counts, const Array<uint32_t>& coins,
               const Array<uint32_t>& tags, const Array<uint32_t>& tag_counts, const Array<uint32_t>& row_counts, const Array<uint32_t>& rows, unsigned threads, uint64_t limit) {
                const auto a = split(class_counts, classes, "classes");
                const auto b = split(coin_counts, coins, "coins");
                const auto c = split(coin_counts, tags, "tags");
                const auto d = split(row_counts, rows, "rows");
                const auto t = to_vector(tag_counts);
                if (b.size() != a.size() || d.size() != a.size() || t.size() != a.size()) throw std::invalid_argument("expected the same number of queries everywhere");
                std::vector<std::vector<double>> parts(a.size());
                {
                    py::gil_scoped_release release;
                    std::vector<uint64_t> most(a.size());
                    parallel_for(a.size(), threads, [] { return 0; }, [&](int, uint64_t i) { most[i] = s.most({a[i], b[i], c[i], d[i], t[i]}); });
                    if (const uint64_t largest = most.empty() ? 0 : std::ranges::max(most)) {
                        const uint64_t together = limit / 8 / largest;  // so many threads fit into the memory
                        if (!together) throw std::length_error("a set of faults needs more than " + std::to_string(limit) + " bytes for the second sector");
                        const uint64_t wanted = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
                        threads = static_cast<unsigned>(std::min(wanted, together));
                    }
                    parallel_for(a.size(), threads, [] { return 0; }, [&](int, uint64_t i) { parts[i] = s.run({a[i], b[i], c[i], d[i], t[i]}); });
                }
                std::vector<double> out;
                for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
                return to_numpy(std::move(out));
            },
            py::arg("class_counts"), py::arg("classes"), py::arg("coin_counts"), py::arg("coins"), py::arg("tags"), py::arg("tag_counts"), py::arg("row_counts"), py::arg("rows"),
            py::arg("threads") = 0, py::arg("limit") = UINT64_MAX,
            "The results of many queries, one after the other: 2^(tags of the query + bits) numbers each. More memory than `limit` bytes is refused, and fewer threads work if all of them "
            "together would need more.");
}

}  // namespace scaler
