// Helpers shared by the binding files. Each file defines one bind_... function; module.cpp calls them.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace scaler {

namespace py = pybind11;

void bind_compile(py::module_& m);
void bind_leakage(py::module_& m);
void bind_nearclifford(py::module_& m);
void bind_bposd(py::module_& m);
void bind_checked(py::module_& m);
void bind_walks(py::module_& m);
void bind_mixer(py::module_& m);
void bind_sectors(py::module_& m);
void bind_paths(py::module_& m);

template <class T>
using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
std::vector<T> to_vector(const Array<T>& a) {
    if (a.ndim() != 1) throw std::invalid_argument("expected a one-dimensional array");
    return {a.data(), a.data() + a.size()};
}

// Hand a vector's memory to numpy without copying it.
template <class T>
py::array_t<T> to_numpy(std::vector<T> v, std::vector<py::ssize_t> shape = {}) {
    auto* owner = new std::vector<T>(std::move(v));
    py::capsule free(owner, [](void* p) { delete static_cast<std::vector<T>*>(p); });
    if (shape.empty()) shape = {static_cast<py::ssize_t>(owner->size())};
    return py::array_t<T>(shape, owner->data(), free);
}

template <class T>
std::span<const T> to_span(const Array<T>& a) {
    if (a.ndim() != 1) throw std::invalid_argument("expected a one-dimensional array");
    return {a.data(), static_cast<size_t>(a.size())};
}

}  // namespace scaler

// Conversion of arguments to Array. Where pybind11 lets numpy wrap or cut a number that does not fit, this one refuses it.
template <class T>
struct pybind11::detail::pyobject_caster<scaler::Array<T>> {
    PYBIND11_TYPE_CASTER(scaler::Array<T>, handle_type_name<scaler::Array<T>>::name);
    bool load(handle src, bool) {
        const array given = array::ensure(src);
        if (!given || !(value = scaler::Array<T>::ensure(given))) return false;
        if (std::is_integral_v<T> && !value.dtype().equal(given.dtype()) &&
            !module_::import("numpy").attr("array_equal")(value, given).template cast<bool>())
            throw std::invalid_argument("an array holds numbers that " + std::string(str(value.dtype())) + " cannot represent");
        return true;
    }
    static handle cast(const handle& src, return_value_policy, handle) { return src.inc_ref(); }
};
