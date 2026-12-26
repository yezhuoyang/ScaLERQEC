"""Makes the picture of a report in chapter 13: a photograph of the page, taken by Edge, Chrome or
Chromium.

The page is the one that `report.save("report.html")` writes, for the circuit of the chapter.
"""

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


def photograph(report, target, width=1280, height=1710):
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


if __name__ == "__main__":
    code, swap = codes.surface_code(5), np.array([0, 1, 3, 2, 4])
    suspect = code.memory(rounds=5, schedule=tuple(swap[steps] for steps in code.schedule))
    photograph(
        diagnose(suspect, noise=SD6NoiseModel(0.002), seconds=10),
        Path(__file__).with_suffix(".png"),
    )
