"""Run the notebooks of this folder and store them with their outputs.

    python tutorials/store.py                   all notebooks, two at a time
    python tutorials/store.py -j 4 07 basics    only paths that contain one of the words, four at a time

The notebooks use the package that Python finds. Set PYTHONPATH=src for the one of this repository.
Every notebook starts in an empty folder and in a new kernel. If a cell fails, the old file stays.
"""

import argparse
import hashlib
import os
import re
import sys
import tempfile
import time
import warnings
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fingerprint(code: Iterable[str]) -> str:
    """A number for the sources of all code cells. It is stored with the outputs that they gave."""
    return hashlib.sha256("\0".join(code).encode()).hexdigest()


def store(path: Path) -> float:
    """Run a notebook and write it. The result is the time that this took in seconds."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    warnings.filterwarnings("ignore", "Proactor event loop")  # zmq on Windows, no effect here
    start = time.perf_counter()
    book = nbformat.read(path, as_version=4)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        try:
            NotebookClient(
                book,
                timeout=1800,
                kernel_name="python3",
                resources={"metadata": {"path": folder}},
                extra_arguments=["--log-level=ERROR"],
            ).execute()
        except CellExecutionError as error:  # it cannot be sent to another process
            raise RuntimeError(re.sub(r"\x1b\[[0-9;]*m", "", str(error))) from None
    for i, cell in enumerate(book.cells):
        cell.id = f"cell-{i}"
        cell.metadata.pop("execution", None)  # the times would change the file in every run
        if cell.cell_type == "code":
            cell.outputs = joined(cell.outputs)
    book.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "scalerqec": {"code": fingerprint(c.source for c in book.cells if c.cell_type == "code")},
    }
    nbformat.validate(book)
    path.write_text(nbformat.writes(book) + "\n", encoding="utf-8", newline="\n")
    return time.perf_counter() - start


def joined(outputs: list) -> list:
    """The outputs, with one piece of text where the kernel sent several, and without the pages of
    ScaLERQEC. They are large, and GitHub does not show them: their text stays.
    """
    found: list = []
    for out in outputs:
        last = found[-1] if found else None
        if "text/plain" in out.get("data", {}) and "<iframe" in out.data.get("text/html", ""):
            del out.data["text/html"]
        if out.output_type == "stream" and last and last.get("name") == out.name:
            last.text += out.text
        else:
            found.append(out)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("words", nargs="*", help="parts of the paths of the notebooks")
    parser.add_argument("-j", "--jobs", type=int, default=2, help="notebooks at the same time")
    options = parser.parse_args()
    paths = [
        path
        for path in sorted(HERE.glob("*/*.ipynb"))
        if not options.words
        or any(word in path.relative_to(HERE).as_posix() for word in options.words)
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(  # the kernels start in another folder
        str(Path(part).resolve())
        for part in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if part
    )
    os.environ["PYTHONUTF8"] = "1"
    os.environ["SCALERQEC_LEAN"] = "off"  # proofs as people see them who have installed the package
    os.environ["SCALERQEC_PROOFS"] = str(HERE / "no such folder")
    failed = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        jobs = {pool.submit(store, path): path.relative_to(HERE).as_posix() for path in paths}
        for job in as_completed(jobs):
            try:
                print(f"{job.result():5.0f} s  {jobs[job]}", flush=True)
            except Exception as error:
                failed[jobs[job]] = error
                print(f"FAILED   {jobs[job]}", flush=True)
    for name, error in failed.items():
        print(f"\n{name}\n{error}", file=sys.stderr)
    print(f"{len(paths) - len(failed)} of {len(paths)} notebooks are stored")
    return bool(failed) or not paths


if __name__ == "__main__":
    sys.exit(main())
