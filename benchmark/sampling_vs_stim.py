"""How fast are detectors and observables sampled, compared with Stim?

    python benchmark/sampling_vs_stim.py                             one core against one core, about 10 minutes
    python benchmark/sampling_vs_stim.py --cpus 0,2,4,6              also four threads against four processes of Stim
    python benchmark/sampling_vs_stim.py --native ./stim_native.so   also against Stim compiled for AVX2
    python benchmark/sampling_vs_stim.py --quick                     a few seconds, just to see that it works

Run it on an otherwise idle machine. With hyper-threading, give --cpus one number per core.

What is compared. All programs get the same circuit with the same noise and do the same thing: they
fill numpy arrays with bit-packed detectors and observables, one row per shot. The arrays exist
before the clock starts: to get new memory from the operating system would take longer than our
sampling, and is the same for all. Before anything is timed, the average number of flips per shot
must agree. Decoding is not included.

    set-up         from the text of the circuit to the first shot
    small batches  The same small arrays are filled again and again, with at most 4096 shots or 1 MB, whichever is
                   more. For each program the best of several batch sizes counts.
    large array    An array of --megabytes. Stim fills it in its best small batches: one call for all shots took
                   13 to 50 % longer in our tests.
    N processes    One process per core fills its own small arrays, for every program.
    N threads      Our threads fill an array of N times --megabytes. Stim has no threads, so the ratio in this
                   column compares them with N processes of Stim, which need not collect their
                   results.

Times on one core are the shortest of at least five runs, after one that does not count. Every
process is bound to its processors (not possible on macOS). If other programs used the core as well,
this is reported: it makes the long runs look slower than they are, and these are mostly those of
Stim.

Which Stim. The packages of Stim 1.15 on PyPI contain no AVX2 code: a portable build for Windows,
SSE2 elsewhere. The output names the build. stim_native.cpp in this directory explains how to
compile Stim for AVX2.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing
import os
import platform
import re
import sys
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import stim

from scalerqec.QEC import SI1000NoiseModel, SIDNoiseModel
from scalerqec.sampling import FaultModel

PROGRAMS = Path(__file__).parents[1] / "stimprograms"
BATCHES = 256, 512, 1024, 2048, 4096, 16384, 65536, 262144
# ScaLERQEC draws 1024 or, if a shot is very long, 4096 shots together, also if fewer are wanted
CHUNK = 4096


def row_bytes(circuit):
    """Bytes for the detectors and for the observables of one shot."""
    return (circuit.num_detectors + 7) // 8, (circuit.num_observables + 7) // 8


def arrays(row, shots):
    """Memory for the detectors and observables of some shots."""
    return tuple(np.zeros((shots, size), np.uint8) for size in row)


# Each program has a method fill(det, obs, batch) that fills the arrays, in calls for `batch` shots
# if that helps.


class Ours:
    def __init__(self, text: str, threads: int = 1):
        self.model, self.threads, self.calls = FaultModel(text), threads, 0

    def fill(self, det, obs, batch):
        self.calls += 1
        self.model.sample(len(det), seed=self.calls, threads=self.threads, out=(det, obs))


class PipStim:
    def __init__(self, text: str):
        self.sampler = stim.Circuit(text).compile_detector_sampler(seed=1)

    def fill(self, det, obs, batch):
        for i in range(0, len(det), batch):
            d, o = det[i : i + batch], obs[i : i + batch]
            self.sampler.sample(
                len(d), bit_packed=True, separate_observables=True, dets_out=d, obs_out=o
            )


class NativeStim:
    library = None  # its path

    def __init__(self, text: str):
        self.lib = ctypes.CDLL(NativeStim.library)
        self.lib.create.restype = ctypes.c_void_p
        self.lib.create.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_void_p]
        self.lib.sample.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.destroy.argtypes = [ctypes.c_void_p]
        self.sampler = self.lib.create(text.encode(), 1, (ctypes.c_uint64 * 2)())

    def __del__(self):
        self.lib.destroy(self.sampler)

    def fill(self, det, obs, batch):
        self.lib.sample(self.sampler, len(det), batch, det.ctypes.data, obs.ctypes.data)


def generated(task, d, p):
    """One of Stim's circuits with all four kinds of noise, d rounds."""
    return stim.Circuit.generated(
        task,
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def superconducting(d, p):
    return SI1000NoiseModel(p).apply(
        generated("surface_code:rotated_memory_z", d, p).without_noise()
    )


def bivariate_bicycle(p):
    return SIDNoiseModel(p).apply(
        stim.Circuit.from_file(PROGRAMS / "ldpc" / "bbcode_72_12_6_rounds18")
    )


def circuits():
    """Everything that is measured: names and functions that make the circuits."""
    for d in (3, 5, 7, 9, 11, 13, 17, 21, 25):
        for p in (1e-2, 1e-3, 1e-4):
            yield (
                f"surface d={d} p={p:g}",
                partial(generated, "surface_code:rotated_memory_z", d, p),
            )
    for d in (3, 7, 13):
        yield f"color d={d} p=0.001", partial(generated, "color_code:memory_xyz", d, 1e-3)
    for d in (9, 25):
        yield f"repetition d={d} p=0.001", partial(generated, "repetition_code:memory", d, 1e-3)
    for d in (5, 11):
        yield f"surface d={d} SI1000 p=0.001", partial(superconducting, d, 1e-3)
    yield "[[72,12,6]] r=18 p=0.001", partial(bivariate_bicycle, 1e-3)


def bind(cpus):
    """Let this process run on these processors only."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel.SetProcessAffinityMask(
            kernel.GetCurrentProcess(), sum(1 << cpu for cpu in cpus)
        ):
            sys.exit(f"there are no processors {cpus}")
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)


def shortest(run, seconds):
    """The time of the fastest of many runs, after one that does not count."""
    run()
    times, start = [], time.perf_counter()
    while len(times) < 5 or time.perf_counter() - start < seconds:
        before = time.perf_counter()
        run()
        times.append(time.perf_counter() - before)
    return min(times)


def small_batches(program, row, seconds):
    """(seconds per shot, batch size) for the best batch size."""
    sizes = [n for n in BATCHES if n <= CHUNK or n * sum(row) <= 1 << 20]
    return min(
        (shortest(partial(program.fill, *arrays(row, n), n), seconds / len(sizes)) / n, n)
        for n in sizes
    )


def flips(program, row, shots):
    """Mean number of flipped detectors and observables per shot, and its variance."""
    det, obs = arrays(row, shots)
    program.fill(det, obs, shots)
    counts = sum(np.unpackbits(part, axis=1).sum(axis=1, dtype=float) for part in (det, obs))
    return counts.mean(), counts.var() / shots


def serve(pipe, barrier, cpu, library):
    """One of several processes that sample at the same time."""
    bind([cpu])
    NativeStim.library = library
    while (job := pipe.recv()) is not None:
        kind, text, row, batch, seconds = job
        program, (det, obs) = kind(text), arrays(row, batch)
        program.fill(det, obs, batch)
        barrier.wait(60)
        shots, start = 0, time.perf_counter()
        while (elapsed := time.perf_counter() - start) < seconds:
            program.fill(det, obs, batch)
            shots += batch
        pipe.send(shots / elapsed)


def processor():
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if os.path.exists("/proc/cpuinfo"):
        return re.search(
            r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text() + "\nmodel name: unknown"
        ).group(1)
    return platform.processor()


def table_row(cells):
    """One line of a Markdown table."""
    print(
        "|"
        + "|".join(f" {cell:{width}} " for cell, width in zip(cells, (28, 13, 10, 21, 19, 15, 13)))
        + "|",
        flush=True,
    )


def main():
    usable = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else range(os.cpu_count() or 1)
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--circuits",
        default="",
        metavar="REGEX",
        help="measure only the circuits whose names match",
    )
    parser.add_argument("--cpus", help=f"processors, such as 0,2,4,6 (default: {usable[:3][-1]})")
    parser.add_argument(
        "--native", metavar="LIBRARY", help="Stim compiled for this processor, see stim_native.cpp"
    )
    parser.add_argument(
        "--seconds", type=float, default=0.3, help="time for one number (default: %(default)s)"
    )
    parser.add_argument(
        "--megabytes", type=float, default=40, help="size of the large array (default: %(default)s)"
    )
    parser.add_argument("--json", metavar="FILE", help="write all numbers to this file")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="two circuits, two processors, very short: only a test of this script",
    )
    options = parser.parse_args()
    if options.quick:
        options.circuits, options.seconds, options.megabytes = (
            options.circuits or r"d=3 p=0\.001",
            0.01,
            1,
        )
    chosen = [(name, make) for name, make in circuits() if re.search(options.circuits, name)]
    if not chosen:
        parser.error("no circuit has such a name")

    cpus = (
        [int(cpu) for cpu in options.cpus.split(",")]
        if options.cpus
        else list(usable[:2] if options.quick else usable[:3][-1:])
    )
    bind(cpus)
    kinds = {"ScaLERQEC": Ours, "Stim (PyPI)": PipStim}
    if options.native:
        NativeStim.library = os.path.abspath(options.native)
        kinds["Stim (native)"] = NativeStim
    build = next(
        name.removeprefix("stim._stim_") for name in sys.modules if name.startswith("stim._stim_")
    )
    about = [
        f"{processor()}, {platform.system()}, Python {platform.python_version()}, processor(s) "
        f"{', '.join(map(str, cpus))}",
        f"ScaLERQEC {version('scalerqec')}; Stim {stim.__version__} from PyPI, build: {build}",
    ]
    if options.native:
        about.append(
            f"native Stim: {options.native}, words of "
            f"{ctypes.CDLL(NativeStim.library).word_bits()} bits"
        )
    print("\n".join(about), flush=True)

    pipes = []
    if len(cpus) > 1:
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(len(cpus))
        for cpu in cpus:
            here, there = context.Pipe()
            context.Process(
                target=serve, args=(there, barrier, cpu, NativeStim.library), daemon=True
            ).start()
            there.close()  # so that recv() fails if the process dies
            pipes.append(here)

    columns = {"small": "1 core, small batches", "large": "1 core, large array"}
    if pipes:
        columns |= {"processes": f"{len(cpus)} processes", "threads": f"{len(cpus)} threads"}
    print("\nMillion shots per second, and how many times faster ScaLERQEC is\n")
    table_row(["circuit", "program", "set-up, ms", *columns.values()])
    table_row(["---"] * (3 + len(columns)))

    results = []
    for name, make in chosen:
        circuit = make()
        text, detectors = str(circuit), circuit.num_detectors
        row = row_bytes(circuit)
        result = {
            "circuit": name,
            "detectors": detectors,
            "set-up": {},
            "small": {},
            "batch": {},
            "large": {},
            "threads": {},
            "processes": {},
        }
        bind(cpus[:1])
        start, used = time.perf_counter(), time.process_time()
        programs = {}
        for label, kind in kinds.items():
            one = arrays(row, 1)
            result["set-up"][label] = shortest(lambda: kind(text).fill(*one, 1), options.seconds)
            programs[label] = kind(text)
        means = [
            flips(program, row, 20_000 if detectors < 500 else 2000)
            for program in programs.values()
        ]
        if any(
            abs(mean - means[0][0]) > 6 * (variance + means[0][1]) ** 0.5
            for mean, variance in means
        ):
            sys.exit(f"{name}: the programs do not sample the same noise: {means}")
        for label, program in programs.items():
            each, result["batch"][label] = small_batches(program, row, options.seconds)
            result["small"][label] = 1 / each
        # The same array for all programs; the slowest one needs at most about a second.
        shots = int(
            max(
                min(options.megabytes * 1e6 / sum(row), *result["small"].values()),
                *result["batch"].values(),
            )
        )
        shots = -(-shots // CHUNK) * CHUNK
        large = arrays(row, shots)
        for label, program in programs.items():
            result["large"][label] = shots / shortest(
                partial(program.fill, *large, result["batch"][label]), options.seconds
            )
        result["share of the core"] = (time.process_time() - used) / (time.perf_counter() - start)
        if pipes:
            bind(cpus)
            large = arrays(row, shots * len(cpus))
            fill = partial(Ours(text, len(cpus)).fill, *large, None)
            result["threads"]["ScaLERQEC"] = len(large[0]) / shortest(fill, options.seconds)
            for label, kind in kinds.items():
                for pipe in pipes:
                    pipe.send((kind, text, row, result["batch"][label], max(0.05, options.seconds)))
                result["processes"][label] = sum(pipe.recv() for pipe in pipes)
        results.append(result)
        for label in programs:
            cells = [
                name if label == "ScaLERQEC" else "",
                label,
                f"{1e3 * result['set-up'][label]:.2f}",
            ]
            for column in columns:
                ours, rate = result[column]["ScaLERQEC"], result[column].get(label)
                ratio = (
                    ""
                    if label == "ScaLERQEC"
                    else f"x{ours / (rate or result['processes'][label]):.3g}"
                )
                cells.append(f"{rate / 1e6:.4g} {ratio}" if rate else ratio)
            table_row(cells)

    for pipe in pipes:
        pipe.send(None)
    busy = [
        f"{r['circuit']} ({1 - r['share of the core']:.0%})"
        for r in results
        if r["share of the core"] < 0.95
    ]
    if busy:
        print(
            "\nNot reliable, because other programs used the core for part of the time:",
            ", ".join(busy),
        )
    if options.json:
        Path(options.json).write_text(
            json.dumps(
                {"about": about, "options": vars(options), "shots per second": results}, indent=1
            )
        )


if __name__ == "__main__":
    main()
