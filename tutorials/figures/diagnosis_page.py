"""Makes the pictures of the reports in chapters 13 and 16: photographs of the pages, taken by Edge,
Chrome or Chromium.

The pages are those that `report.save("report.html")` writes, for the circuits of the chapters.
"""

import json
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from scalerqec import SD6NoiseModel, codes, diagnose

BROWSERS = (
    "msedge",
    "chrome",
    "google-chrome",
    "chromium",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)


def photograph(report, target, width=1280, height=1520):
    browser = next(filter(None, map(shutil.which, BROWSERS)))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = report.save(Path(folder) / "report.html")
        options = [
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--hide-scrollbars",
            f"--user-data-dir={folder}/profile",
            f"--window-size={width},{height}",
            "--virtual-time-budget=8000",
        ]
        subprocess.run(
            [browser, *options, f"--screenshot={target}", page.as_uri()],
            capture_output=True,
            timeout=90,
            stdin=subprocess.DEVNULL,
            check=True,
        )


def five():
    """The program of chapter 15, with everything that it needs."""
    book = Path(__file__).parents[1] / "basics" / "15_dynamic_circuits.ipynb"
    cells = [
        c for c in json.loads(book.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"
    ]
    sources = ["".join(cell["source"]) for cell in cells]
    last = next(i for i, source in enumerate(sources) if "def five" in source)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "chapter.py"
        file.write_text("\n\n".join(sources[1 : last + 1]), encoding="utf-8")
        return diagnose(runpy.run_path(str(file))["five"](), noise=SD6NoiseModel(0.001), seconds=10)


if __name__ == "__main__":
    photograph(five(), Path(__file__).with_name("dynamic_page.png"))
    code, swap = codes.surface_code(5), np.array([0, 1, 3, 2, 4])
    suspect = code.memory(rounds=5, schedule=tuple(swap[steps] for steps in code.schedule))
    photograph(
        diagnose(suspect, noise=SD6NoiseModel(0.002), seconds=10),
        Path(__file__).with_suffix(".png"),
    )
