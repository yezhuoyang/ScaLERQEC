#include <algorithm>
#include <utility>

#include "py_util.hpp"
#include "walks.hpp"

namespace scaler {
namespace {

// The memory of a table belongs to Python: an array, or a block of shared memory, which has it in its attribute `buf`.
std::byte* address(const py::object& owner, size_t bytes) {
    const py::buffer_info info = py::reinterpret_borrow<py::buffer>(py::hasattr(owner, "buf") ? owner.attr("buf") : owner).request(true);
    if (static_cast<size_t>(info.size * info.itemsize) < bytes) throw std::invalid_argument("the memory is too small for the table");
    return static_cast<std::byte*>(info.ptr);
}

Allocate allocate_by(const py::function& function, py::object& owner) {
    return [&](size_t bytes) {
        const py::gil_scoped_acquire acquire;
        owner = function(bytes);
        return address(owner, bytes);
    };
}

struct PyWays {
    py::object memory;
    std::unique_ptr<Ways> ways;
};

struct PyWalks {
    py::object memory;
    std::unique_ptr<Walks> walks;
};

template <class T>
py::array_t<T> table(const std::vector<T>& values, size_t rows, size_t columns) {
    return to_numpy(values, {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(columns)});
}

}  // namespace

void bind_walks(py::module_& m) {
    using namespace py::literals;
    py::class_<Graph>(m, "DecodingGraph", "An undirected graph whose edges have a weight (an integer below 2**24) and a parity. See walks.hpp.")
        .def(py::init([](uint32_t nodes, const Array<uint32_t>& first, const Array<uint32_t>& second, const Array<uint32_t>& weight, const Array<uint8_t>& parity) {
                 return Graph(nodes, to_span(first), to_span(second), to_span(weight), to_span(parity));
             }),
             "nodes"_a, "first"_a, "second"_a, "weight"_a, "parity"_a)
        .def("distances",
             [](const Graph& graph, uint32_t node) {
                 if (node >= graph.nodes) throw std::invalid_argument("the node is not in the graph");
                 return to_numpy(Search(graph).from(node));
             },
             "node"_a, "Lengths of the shortest ways from (node, parity 0) to all states 2 * node + parity (2**32 - 1: there is no way).")
        .def("explain",
             [](const Graph& graph, const Array<uint32_t>& tail, const Array<uint32_t>& head) {
                 std::vector<uint32_t> weight(static_cast<size_t>(tail.size()));
                 std::vector<uint8_t> parity(weight.size());
                 const auto from = to_span(tail), to = to_span(head);
                 for (const uint32_t v : from) if (v >= graph.nodes) throw std::invalid_argument("a fault leads out of the graph");
                 for (const uint32_t v : to) if (v >= graph.nodes) throw std::invalid_argument("a fault leads out of the graph");
                 {
                     const py::gil_scoped_release release;
                     explain(graph, from, to, weight.data(), parity.data());
                 }
                 return std::pair(to_numpy(std::move(weight)), to_numpy(std::move(parity)));
             },
             "tail"_a, "head"_a, "Weight (2**32 - 1: there is no way) and parity of the lightest way from every tail to its head.");

    py::class_<Faults>(m, "Passages", "Faults as further edges of a DecodingGraph.")
        .def(py::init([](const Array<uint32_t>& column, const Array<uint32_t>& tail, const Array<uint32_t>& head, const Array<uint32_t>& gain,
                         const Array<uint8_t>& parity, const Array<double>& share) {
                 return Faults{to_vector(column), to_vector(tail), to_vector(head), to_vector(gain), to_vector(parity), to_vector(share)};
             }),
             "column"_a, "tail"_a, "head"_a, "gain"_a, "parity"_a, "share"_a)
        .def("next_layer",
             [](const Faults& faults, const Graph& graph, const Array<int64_t>& value) {
                 std::vector<int64_t> v = to_vector(value);
                 if (v.size() != 2 * size_t{graph.nodes}) throw std::invalid_argument("one value for every state is needed");
                 {
                     const py::gil_scoped_release release;
                     next_layer(graph, faults, v);
                 }
                 return to_numpy(std::move(v));
             },
             "graph"_a, "value"_a, "From the largest slack in every state after at most k faults to the same after at most k + 1.");

    py::class_<PyWays>(m, "Ways", "The distances between all states of a DecodingGraph. See walks.hpp.")
        .def(py::init([](const Graph& graph, const Faults& faults, uint32_t hub, const Array<uint8_t>& side, uint32_t longest, uint32_t fine, const py::function& allocate, unsigned threads) {
                 PyWays w;
                 const Allocate memory = allocate_by(allocate, w.memory);
                 const auto sides = to_span(side);
                 const py::gil_scoped_release release;
                 w.ways = std::make_unique<Ways>(graph, faults, hub, sides, longest, fine, memory, threads);
                 return w;
             }),
             "graph"_a, "faults"_a, "hub"_a, "side"_a, "longest"_a, "fine"_a, "allocate"_a, "threads"_a = 1)
        .def(py::init([](const py::object& memory) { return PyWays{memory, std::make_unique<Ways>(address(memory, sizeof(Ways::Header)))}; }), "memory"_a)
        .def_readonly("memory", &PyWays::memory)
        .def_property_readonly("longest", [](const PyWays& w) { return w.ways->header().longest; })
        .def_property_readonly("tolerance", [](const PyWays& w) { return w.ways->header().tolerance; })
        .def_property_readonly("shift", [](const PyWays& w) { return w.ways->header().shift; })
        .def_property_readonly("bytes", [](const PyWays& w) { return w.ways->header().bytes; })
        .def("shortest",
             [](const PyWays& w, const Array<uint32_t>& starts, const Array<uint32_t>& events, const Array<uint32_t>& longest, uint64_t most, const Array<int64_t>& counted) {
                 if (events.ndim() != 2 || longest.ndim() != 1 || longest.shape(0) != events.shape(0) || counted.ndim() != 1 || counted.shape(0) != events.shape(0))
                     throw std::invalid_argument("expected one row of events and two lengths for each list");
                 std::vector<uint32_t> length = to_vector(longest);
                 std::vector<int64_t> number = to_vector(counted);
                 uint64_t work;
                 {
                     const auto from = to_span(starts);
                     const std::span<const uint32_t> all(events.data(), static_cast<size_t>(events.size()));
                     const py::gil_scoped_release release;
                     work = w.ways->shortest(from, all, length.size(), most, length.data(), number.data());
                 }
                 return py::make_tuple(to_numpy(std::move(length)), to_numpy(std::move(number)), work);
             },
             "starts"_a, "events"_a, "longest"_a, "most"_a, "counted"_a,
             "For each list, the number of faults in the shortest chains, if it is at most `longest`, and how many of them there are. If they have fewer than `counted` faults, only one is found.")
        .def("between",
             [](const PyWays& w) {
                 const uint16_t* row = w.ways->row(0);
                 const size_t states = w.ways->states();
                 return table(std::vector<uint16_t>(row, row + states / 2 * states), states / 2, states);
             },
             "For tests: the distances in quanta, from every node at parity 0 to every state.");

    py::class_<PyWalks>(m, "Walks", "Tables that draw and count chains of faults. See walks.hpp.")
        .def(py::init([](const PyWays& ways, uint32_t start, uint32_t longest, unsigned threads) {
                 const py::gil_scoped_release release;
                 return PyWalks{{}, std::make_unique<Walks>(*ways.ways, start, longest, threads)};
             }),
             "ways"_a, "start"_a, "longest"_a, "threads"_a = 1, py::keep_alive<1, 2>())
        .def(py::init([](const PyWays& ways, const py::object& memory) {
                 return PyWalks{memory, std::make_unique<Walks>(*ways.ways, address(memory, 64))};
             }),
             "ways"_a, "memory"_a, py::keep_alive<1, 2>())
        .def("allocate",
             [](PyWalks& w, const py::function& allocate) {
                 const Allocate memory = allocate_by(allocate, w.memory);
                 const py::gil_scoped_release release;
                 w.walks->allocate(memory);
             },
             "allocate"_a)
        .def("grow", [](PyWalks& w, unsigned threads) { w.walks->grow(threads); }, "threads"_a = 1, py::call_guard<py::gil_scoped_release>())
        .def("work", [](const PyWalks& w) { return to_numpy(w.walks->work()); })
        .def_readonly("memory", &PyWalks::memory)
        .def_property_readonly("longest", [](const PyWalks& w) { return w.walks->longest(); })
        .def_property_readonly("bytes", [](const PyWalks& w) { return w.walks->bytes(); })
        .def_property_readonly("ready", [](const PyWalks& w) { return w.walks->ready(); })
        .def_property_readonly("total", [](const PyWalks& w) { return to_numpy(std::vector<double>(w.walks->total().begin(), w.walks->total().end())); })
        .def("slack", [](const PyWalks& w, uint32_t faults) { return w.walks->slack(faults); }, "faults"_a)
        .def("draw",
             [](const PyWalks& w, uint64_t seed, uint32_t faults, uint64_t size, double power, const Array<double>& branch, const Array<uint32_t>& starts, uint64_t most, uint64_t patience, uint64_t judge) {
                 std::vector<uint32_t> chains, tries;
                 std::vector<double> times;
                 uint64_t work, arrived = 0;
                 {
                     const auto more = to_span(branch);
                     const auto from = to_span(starts);
                     const py::gil_scoped_release release;
                     work = w.walks->draw(seed, faults, size, power, more, from, most, patience, judge, chains, tries, times, arrived);
                 }
                 const auto drawn = table(chains, tries.size(), faults);
                 return py::make_tuple(drawn, to_numpy(std::move(tries)), to_numpy(std::move(times)), arrived, work);
             },
             "seed"_a, "faults"_a, "size"_a, "power"_a, "branch"_a, "starts"_a, "most"_a, "patience"_a, "judge"_a)
        .def("mass", [](const PyWalks& w, uint32_t faults, double power) { return w.walks->mass(faults, power); }, "faults"_a, "power"_a)
        .def("survive",
             [](const PyWalks& w, uint64_t seed, uint32_t faults, uint32_t size, double power) {
                 std::vector<double> factor;
                 {
                     const py::gil_scoped_release release;
                     factor = w.walks->survive(seed, faults, size, power);
                 }
                 return table(factor, 2, faults);
             },
             "seed"_a, "faults"_a, "size"_a, "power"_a)
        .def("sets",
             [](const PyWalks& w, uint32_t n, uint64_t limit) -> py::object {
                 std::vector<uint32_t> found;
                 bool all;
                 {
                     const py::gil_scoped_release release;
                     all = w.walks->sets(n, limit, found);
                 }
                 return all ? table(found, found.size() / n, n) : py::object(py::none());
             },
             "faults"_a, "limit"_a);
}

}  // namespace scaler
