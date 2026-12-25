import glob
import os
import sys
import platform
import setuptools
from pybind11.setup_helpers import Pybind11Extension, build_ext

if sys.platform == "win32":
    extra_compile_args = ["/std:c++20", "/EHsc", "/O2"]
    extra_link_args = []
else:
    extra_compile_args = ["-std=c++20", "-O3"]
    extra_link_args = []
    if sys.platform != "darwin":
        extra_compile_args += ["-pthread"]
        extra_link_args += ["-pthread"]

# Wheels run on every processor. SCALERQEC_NATIVE=1 compiles for AVX2 instead, for use on this machine.
if os.environ.get("SCALERQEC_NATIVE") == "1" and platform.machine().lower() in {"amd64", "x86_64"}:
    extra_compile_args += ["/arch:AVX2"] if sys.platform == "win32" else ["-mavx2", "-mbmi2"]


def extension(name, sources, folder):
    return Pybind11Extension(
        name,
        sorted(sources),
        include_dirs=[folder],
        depends=sorted(glob.glob(f"{folder}/*.h*")),
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        language="c++",
    )


setuptools.setup(
    name="scalerqec",
    description="Scalable Quantum Error Correction testing Tools for logical error rate and software correctness",
    author="John Ye",
    packages=setuptools.find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=[
        # The sampler, see QEPG/engine/README.md.
        extension("scalerqec._engine", glob.glob("QEPG/engine/*.cpp"), "QEPG/engine"),
        # The first C++ core: a second, independent implementation of fault propagation.
        extension("scalerqec.qepg", ["QEPG/bindings.cpp", *glob.glob("QEPG/src/*.cpp")], "QEPG/src"),
    ],
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
