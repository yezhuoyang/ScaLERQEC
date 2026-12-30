import glob
import os
import platform
import re
import runpy
import sys
from pathlib import Path

import setuptools
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools.command.build_py import build_py

if sys.platform == "win32":
    extra_compile_args = ["/std:c++20", "/EHsc", "/O2"]
    extra_link_args = []
else:
    extra_compile_args = ["-std=c++20", "-O3"]
    extra_link_args = []
    if sys.platform != "darwin":
        extra_compile_args += ["-pthread"]
        extra_link_args += ["-pthread"]

# Wheels run on every processor. SCALERQEC_NATIVE=1 compiles for AVX2 instead, for use on this
# machine.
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


def readme():
    """README.md with full addresses for its links and images, because PyPI shows it elsewhere."""
    text = Path("README.md").read_text(encoding="utf-8")
    settings = Path("pyproject.toml").read_text(encoding="utf-8")
    tag = "v" + re.search(r'^version = "(.*)"', settings, re.MULTILINE)[1]
    page = f"https://github.com/yezhuoyang/ScaLERQEC/blob/{tag}/"
    # the site has the images too, see docs/conf.py; GitHub does not always give out raw files
    site = "https://yezhuoyang.github.io/ScaLERQEC/"

    def full(part):
        part = re.sub(r"\]\((?!https?:|#)", f"]({page}", part)
        part = re.sub(r'href="(?!https?:|#)', f'href="{page}', part)
        return re.sub(r'(src|srcset)="(?!https?:)(?:docs/(?=images/))?', rf'\1="{site}', part)

    # code stays as it is: S[i](q) in an example is not a link
    parts = re.split(r"(^```.*?^```|`[^`\n]+`)", text, flags=re.MULTILINE | re.DOTALL)
    return "".join(part if k % 2 else full(part) for k, part in enumerate(parts))


class BuildPython(build_py):
    """Puts the rules of LogicalQ in Lean beside the Python files. In the repository they are in ``verified``."""

    def run(self):
        super().run()
        if not self.editable_mode:
            rules = runpy.run_path("src/scalerqec/logicalq/_files.py")["gather"](Path("verified"))
            for name, text in rules.items():
                to = Path(self.build_lib, "scalerqec/logicalq/lean", name)
                to.parent.mkdir(parents=True, exist_ok=True)
                to.write_bytes(text)


# The bar in JupyterLab and Notebook 7. They look for extensions in this folder of the environment.
LAB = "src/scalerqec/notebook/lab"
JUPYTER = "share/jupyter/labextensions/@scalerqec/notebook"

setuptools.setup(
    long_description=readme(),
    long_description_content_type="text/markdown",
    ext_modules=[
        # The sampler, see QEPG/engine/README.md.
        extension("scalerqec._engine", glob.glob("QEPG/engine/*.cpp"), "QEPG/engine"),
        # The first C++ core: a second, independent implementation of fault propagation.
        extension(
            "scalerqec.qepg", ["QEPG/bindings.cpp", *glob.glob("QEPG/src/*.cpp")], "QEPG/src"
        ),
    ],
    cmdclass={"build_ext": build_ext, "build_py": BuildPython},
    data_files=[
        (JUPYTER, [f"{LAB}/package.json", f"{LAB}/install.json"]),
        (f"{JUPYTER}/static", [f"{LAB}/static/remoteEntry.js"]),
    ],
)
