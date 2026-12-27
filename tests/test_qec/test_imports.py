"""Every module can be imported with the declared dependencies, and prints nothing."""

import json
import subprocess
import sys

SCRIPT = """
import contextlib, importlib, io, json, pkgutil, sys, traceback

# The optional extras of pyproject.toml: a module may need them when it is used, not when it is imported.
for name in ("qiskit", "qiskit_aer", "stimbposd", "ldpc"):
    sys.modules[name] = None

import scalerqec

def walk(package):
    for info in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                module = importlib.import_module(info.name)
        except Exception:
            report[info.name] = traceback.format_exc(limit=-2)
            continue
        report[info.name] = printed.getvalue()
        if info.ispkg:
            walk(module)

report = {}
walk(scalerqec)
print("REPORT" + json.dumps(report))
"""


def test_every_module_can_be_imported_and_prints_nothing():
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert run.returncode == 0, run.stderr
    printed, _, report = run.stdout.partition("REPORT")
    report = json.loads(report)
    # the servers for AI agents: `scalerqec serve` and %ask look for the extra before they import them
    for name in ("scalerqec.mcp", "scalerqec.notebook.bridge"):
        if any(f"No module named '{extra}" in report[name] for extra in ("mcp", "anyio'")):
            del report[name]
    assert {name: text for name, text in report.items() if text} == {}
    # Native code writes past sys.stdout.
    assert printed == ""
    assert {"scalerqec.QEC.magic", "scalerqec.QEC.qiskitIRcompiler"} <= set(report)
    assert len(report) > 30
