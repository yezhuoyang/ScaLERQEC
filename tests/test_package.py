"""The package as its users meet it: public names, and the Python examples in the documentation.

An example marked ```python in Markdown, or .. code-block:: python in reStructuredText, must run
after the ones above it in the same file. Mark a fragment that cannot run on its own with ```py or
::, which look the same to the reader.
"""

import re
import shutil
import subprocess
import sys
import textwrap
import warnings
from fnmatch import fnmatch
from importlib.util import find_spec
from pathlib import Path

import pytest

import scalerqec
from scalerqec.certify import LeanError
from scalerqec.rare.strata import TooLittleTime

ROOT = Path(__file__).parent.parent
DOCUMENTS = [
    "README.md",
    "docs/automatic.md",
    "docs/one_example.md",
    "docs/claims.md",
    "docs/claims_reference.md",
    "docs/rare_events.md",
    "docs/scurve.md",
    "docs/noise_models.md",
    "docs/qstabir_noise_and_schemes.md",
    "src/README.md",
    "src/scalerqec/QEC/README.md",
    "docs/leakage.md",
    "docs/general_noise_usage.md",
    "docs/gate_scaled_noise_example.md",
    "docs/general_noise_math.md",
    "docs/accuracy_control.md",
    "docs/scale.md",
    "docs/codes.md",
    "docs/schemes.md",
    "docs/cultivation.md",
    "docs/logical.md",
    "docs/diagnosis.md",
    "docs/agents.md",
    "docs/diagrams.md",
    "docs/index.md",
    "docs/profiles.rst",
    "docs/scaler.md",
    "docs/toolbox.md",
    "docs/decoders.md",
    "docs/decoders_reference.md",
    "docs/certify.md",
    "docs/certify_reference.md",
]
BUDGET = re.compile(r"\b(time_budget|max_seconds|seconds)=\d+")


def test_every_public_name_exists():
    assert set(scalerqec.__all__) == {*scalerqec._HOME, *scalerqec._MODULES}
    assert not [name for name in scalerqec.__all__ if getattr(scalerqec, name, None) is None]
    with pytest.raises(AttributeError, match="no attribute 'nonsense'"):
        scalerqec.nonsense


def test_the_version():
    """That of the source tree, also if the installation has an older one, or else the installed."""
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'\nversion = "{scalerqec.__version__}"\n' in project
    assert "__version__" in dir(scalerqec)


def test_the_version_of_an_installed_package(monkeypatch, tmp_path):
    import importlib.metadata

    monkeypatch.setattr(scalerqec, "__file__", str(tmp_path / "lib/scalerqec/__init__.py"))
    monkeypatch.setattr(importlib.metadata, "version", lambda name: f"{name} 9.9")
    assert scalerqec._version() == "scalerqec 9.9"

    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert scalerqec._version() == "unknown"
    # the project of somebody else around it
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "other"\nversion = "3"\n')
    assert scalerqec._version() == "unknown"


def test_import_is_light_and_silent():
    code = (
        "import sys, scalerqec; print([m for m in ('matplotlib', 'numpy', 'sympy', 'stim') if m in "
        "sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert (result.returncode, result.stdout.strip(), result.stderr) == (0, "[]", "")


def test_every_module_is_in_the_reference():
    if not (ROOT / "docs/api").exists():
        pytest.skip("the documentation is not part of this copy")
    found = [
        name
        for page in (ROOT / "docs/api").glob("*.rst")
        for name in re.findall(r"automodule:: (\S+)", page.read_text(encoding="utf-8"))
    ]
    there = set(found)
    assert len(found) == len(there), sorted({n for n in there if found.count(n) > 1})
    folder = ROOT / "src/scalerqec"
    modules = {
        ".".join(["scalerqec", *path.relative_to(folder).with_suffix("").parts])
        for path in folder.rglob("*.py")
        if "skills" not in path.parts
    }
    private = {name for name in modules if "._" in name}  # a file or its folder
    assert not modules - private - there and not {
        name for name in there - modules if not (ROOT / "src" / name.replace(".", "/")).is_dir()
    } - {"scalerqec.qepg"}


def examples(text: str, kind: str) -> list[str]:
    if kind == ".md":
        return re.findall(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    return [
        textwrap.dedent(block)
        for block in re.findall(r"^\.\. code-block:: python\n\n((?: .*\n|\n)+)", text, re.MULTILINE)
    ]


def run(blocks: list[str], folder: Path) -> None:
    """Run the blocks one after the other, as a reader would, with small time budgets and the files
    they name.
    """
    for name in set(re.findall(r"stimprograms/[\w/.-]+", "\n".join(blocks))):
        if (ROOT / name).is_file():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, folder / name)
    (folder / "Figures").mkdir(exist_ok=True)
    names: dict = {"__name__": "example"}
    with warnings.catch_warnings():
        # the budgets are too small for good answers, and some methods say so
        warnings.simplefilter("ignore")
        for n, block in enumerate(blocks):
            for seconds in (2, 20):  # 20 on a slow machine
                source = BUDGET.sub(rf"\1={seconds}", block)
                file = (
                    folder / f"example_{n}_{seconds}.py"
                )  # some functions read their own source again
                file.write_text(source, encoding="utf-8")
                try:
                    exec(compile(source, file, "exec"), names)
                    break
                except TooLittleTime:
                    if seconds == 20:
                        raise
                except ValueError as error:
                    if "needs the package numba" in str(error) and find_spec("numba") is None:
                        pytest.skip(str(error))
                    # a profile says in one sentence that each of its methods had too little time
                    slow = "no profile was measured" in str(error) and "more time" in str(error)
                    if not slow or seconds == 20:
                        raise
                except LeanError as error:
                    if "scalerqec lean --build" not in str(error):
                        raise
                    break  # this block needs compiled rules, and they are not here


def test_the_example_of_the_package_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blocks = examples(scalerqec.__doc__ + "\n", ".rst")
    assert len(blocks) == 1
    run(blocks, tmp_path)


@pytest.mark.parametrize("document", DOCUMENTS)
def test_the_examples_of_the_documentation_run(document, tmp_path, monkeypatch):
    path = ROOT / document
    if not path.exists():
        pytest.skip(f"{document} is not part of this copy")
    monkeypatch.chdir(tmp_path)
    run(examples(path.read_text(encoding="utf-8"), path.suffix), tmp_path)


def test_an_installation_has_every_record():
    """A record that is not in the list of the package files is only missing after `pip install`."""
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    listed = data["tool"]["setuptools"]["package-data"]["scalerqec"]
    folder = ROOT / "src" / "scalerqec"
    found = [p for p in folder.rglob("*.json") if not {".lake", "node_modules"} & {*p.parts}]
    names = {p.relative_to(folder).as_posix() for p in found} - {"notebook/lab/package.json"}
    missing = [name for name in names if not any(fnmatch(name, one) for one in listed)]
    assert "certify/every.json" in names and not missing
