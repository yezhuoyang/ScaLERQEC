"""The MCP server: the functions of `scalerqec.tasks` as tools for AI agents, over the standard
input and output.

It is started by ``scalerqec serve``, usually by the program in which the agent lives. For Claude
Code::

    claude mcp add scalerqec -- scalerqec serve

Every run is a process of its own. A tool waits for it for a while, and then returns the number of
the run, which goes on: `wait_for` asks for the result later, or stops it. So no client gives up on
a long run, and nothing that goes wrong in a run can end the server.
"""

from __future__ import annotations

import atexit
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from threading import Thread
from typing import IO, Annotated, Any, Literal, cast

import anyio
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools import Tool
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from .cli import guide as _guide
from .cli import topics, version

MOST = 4  # runs at the same time
# so many seconds more than twice its time limit, and a run is stopped: compiling a large circuit is
# not part of the limit
PATIENCE = 300.0
INSTRUCTIONS = """ScaLERQEC finds the logical error rate (LER) of quantum error-correcting circuits, also below 1e-12, and explains why they fail.

The loop: check_circuit (is it the right experiment?) -> diagnose (what causes the failures?) -> change ONE thing: the order of the gates, the code, the decoder, the noise budget, \
the post-selection -> compare old and new -> repeat. Use logical_error_rate if only the number matters.

- A source is the path of a .stim or .dem file, the text of a circuit, or an expression such as surface_code(5) with rounds=5. list_codes shows what there is.
- A circuit can use its measurement results, with IF and WHILE: guide(topic="dynamic").
- Name the noise: noise="SD6", p=0.001 is the usual circuit-level noise. Without it, the noise in the circuit counts. With SI1000 set common_readout=true for a code.
- sweep says how large a code must be for a target, threshold below which noise larger codes help.
- Two numbers whose intervals overlap are not a ranking. compare does the test and says whether the difference is more than chance.
- A rate from these tools is measured, with a 95 % interval. It is never a proof or a bound. find_proved shows what is proved, to use it again; guide(topic="proofs") says how to prove more.
- Read warnings, notes and trust in every answer.
- An answer with "status": "running" is not an error: call wait_for with its number.
- guide(topic="start") is the manual; read it before the first design task."""


class _Job:
    """One run in a process of its own."""

    def __init__(self, number: int, task: str, arguments: dict[str, Any]) -> None:
        self.name, self.task, self.start = str(number), task, time.monotonic()
        self.result: dict[str, Any] = {}
        self.seconds = float(arguments.get("seconds") or 60.0)
        self.long = "seconds" in arguments  # else it is something small, such as a list of codes
        self.process = subprocess.Popen(
            [sys.executable, "-P", "-m", "scalerqec.tasks"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        # The pipe stays open as long as the server lives, and the run ends when it is closed. So
        # `communicate` must not know it, which would close it at once.
        self.pipe, self.process.stdin = cast(IO[str], self.process.stdin), None
        self.thread = Thread(
            target=self._talk,
            args=(json.dumps({"task": task, "arguments": arguments, "watch": True}) + "\n",),
            daemon=True,
        )
        self.thread.start()

    def _talk(self, question: str) -> None:
        out, said = "", ""
        try:
            with suppress(OSError):  # it has ended already, and `said` tells why
                self.pipe.write(question)
                self.pipe.flush()
            out, said = self.process.communicate(timeout=2 * self.seconds + PATIENCE)
            self.result = json.loads(out)
        except subprocess.TimeoutExpired:
            self.stop()
            self.result = {
                "error": f"the run was stopped after {self.elapsed:.0f} s, far beyond its time "
                "limit: the circuit may be too large"
            }
        except ValueError:
            last = (said.strip().splitlines() or ["it was stopped, or the memory was full"])[-1]
            self.result = {"error": f"the run ended without a result: {last}"}
        finally:
            with suppress(OSError):
                self.pipe.close()

    @property
    def done(self) -> bool:
        return not self.thread.is_alive()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.kill()


class _Runs:
    """All runs of this server, and where they write."""

    def __init__(self, folder: Path | None = None, wait: float = 45.0) -> None:
        self.folder, self.wait = (
            (folder or Path(tempfile.gettempdir()) / "scalerqec").absolute(),
            wait,
        )
        self.jobs: dict[str, _Job] = {}
        self.numbers, self.files = itertools.count(1), itertools.count(1)
        atexit.register(self.stop)

    def stop(self) -> None:
        for job in self.jobs.values():
            job.stop()

    def file(self, kind: str, ending: str) -> str:
        """A new name for a file.

        No other call gets it, at the same time or later, and no other server that writes into the
        same folder.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        now = time.strftime("%Y%m%d-%H%M%S")
        return str(self.folder / f"{kind}-{now}-{os.getpid()}-{next(self.files)}{ending}")

    async def run(self, context: Context, task: str, **arguments: Any) -> dict[str, Any]:
        going = [job.name for job in self.jobs.values() if job.long and not job.done]
        if len(going) >= MOST and "seconds" in arguments:
            raise ToolError(
                f"{MOST} runs are going on already ({', '.join(going)}): get the result of one "
                "with wait_for, or stop it"
            )
        job = _Job(
            next(self.numbers), task, {key: x for key, x in arguments.items() if x is not None}
        )
        self.jobs[job.name] = job
        return await self.watch(context, job)

    async def watch(self, context: Context, job: _Job) -> dict[str, Any]:
        """The result of a run, or after a while the news that it goes on."""
        start, told = time.monotonic(), 0.0
        try:
            while not job.done and time.monotonic() - start < self.wait:
                await anyio.sleep(0.1)
                if job.elapsed - told > 5:
                    told = job.elapsed
                    await context.report_progress(
                        told, max(job.seconds, told), f"{job.task}: {told:.0f} s"
                    )
        except anyio.get_cancelled_exc_class():
            job.stop()  # nobody waits for it any more
            raise
        if not job.done:
            return {
                "status": "running",
                "run": job.name,
                "elapsed": round(job.elapsed),
                "next": f'The run goes on. Call wait_for(run="{job.name}") for its result. Its time limit is {job.seconds:.0f} s.',
            }
        self.jobs.pop(job.name, None)
        if "error" in job.result:
            raise ToolError(job.result["error"])
        job.result.pop("text", None)
        return job.result


RUNS = _Runs()

# The arguments that say what an experiment is

Source = Annotated[
    str,
    Field(
        min_length=1,
        description="What to simulate: the absolute path of a .stim or .dem file, the text of a Stim circuit or detector error model, or an expression such as "
        '"surface_code(5)", "surface_code(5).memory(5, basis=\'X\', common_readout=True)" or a '
        'logical program that begins with "p = Program()". list_codes shows the functions. '
        "For logical_error_rate, diagnose and compare, a circuit can also decide with IF and WHILE.",
    ),
]
Rounds = Annotated[
    int | None,
    Field(
        ge=1,
        description="Only for a source that is a code: how often its checks are measured. Use the distance of the code, or more.",
    ),
]
Basis = Annotated[
    Literal["X", "Z", "XZ"] | None,
    Field(
        description="Only for a source that is a code: which logical operators are tested. Default Z."
    ),
]
CommonReadout = Annotated[
    bool,
    Field(
        description="Only for a source that is a code: all ancillas are measured together, while no other qubit has a gate. Use it with SI1000 and other noise in which waiting for a readout costs much."
    ),
]
Noise = Annotated[
    str | None,
    Field(
        description="A noise model that replaces the noise in the circuit: SD6 (the usual circuit-level noise), SI1000 (superconducting qubits), EM3 (parity measurements), "
        'SID (less than SD6), or a model of your own in which p is the strength: "NoiseModel(p, '
        'p_idle=p/10)". Leave it out if the circuit has its noise.'
    ),
]
Strength = Annotated[
    float | None, Field(gt=0, lt=1, description="The strength p of the noise model, such as 0.001.")
]
DecoderName = Annotated[
    Literal[
        "pymatching",
        "correlated",
        "correlated_by_basis",
        "bposd",
        "separate_xz",
        "certified",
        "matching",
        "matching on one basis",
        "blossom",
        "blossom on one basis",
    ]
    | None,
    Field(description="Default: matching if it suits the circuit, else BP+OSD."),
]
Selection = Annotated[
    list[int | str] | None,
    Field(
        description='Post-selection: numbers or tags of detectors that discard a shot when they fire ("detectors" means all), and names of observables, such as "L2", that discard it when they are wrong.'
    ),
]
Seconds = Annotated[
    float,
    Field(
        gt=0,
        le=36_000,
        description="Time limit. Start with the default; a surface code up to d = 11 needs no more, qLDPC codes may need 300.",
    ),
]
Page = Annotated[
    bool,
    Field(description="Also write an interactive HTML page for people; its path is in the answer."),
]
Workers = Annotated[int, Field(ge=1, le=64, description="Number of processes.")]
Seed = Annotated[int, Field(ge=0, description="Starts the random numbers.")]


class Variant(BaseModel):
    """What one variant has of its own."""

    model_config = ConfigDict(extra="forbid")
    name: Annotated[str | None, Field(description="A short name for the answer.")] = None
    source: Annotated[
        str | None, Field(description="As in the other tools. Default: that of the first variant.")
    ] = None
    rounds: Rounds = None
    basis: Basis = None
    common_readout: Annotated[bool | None, Field(description="As in the other tools.")] = None
    noise: Noise = None
    p: Strength = None
    decoder: DecoderName = None
    postselect: Selection = None


async def logical_error_rate(
    context: Context,
    source: Source,
    rounds: Rounds = None,
    basis: Basis = None,
    common_readout: CommonReadout = False,
    noise: Noise = None,
    p: Strength = None,
    decoder: DecoderName = None,
    postselect: Selection = None,
    seconds: Seconds = 60,
    rel_err: Annotated[
        float, Field(gt=0, lt=1, description="Stop at this relative standard error.")
    ] = 0.05,
    scales: Annotated[
        list[float],
        Field(
            min_length=1,
            max_length=20,
            description="Factors for all noise, such as [1, 0.5, 0.1]: the same run gives the rate at each of them.",
        ),
    ] = [1.0],  # noqa: B006 (only read)
    below: Annotated[
        float | None,
        Field(
            gt=0,
            lt=1,
            description="A number to test: the answer says whether the whole measured 95 % interval is below it.",
        ),
    ] = None,
    workers: Workers = 1,
    seed: Seed = 0,
) -> dict[str, Any]:
    """How often does this circuit fail?

    Use it when you need the number, also for very small ones such as 1e-15. To learn why it fails
    use diagnose, to rank designs use compare.

    It chooses the method and checks the result with a second one. The number is measured, not
    proved. Fields: ler with the 95 % interval low, high; trust ("good", "rough", "upper limit only"
    if no failure was seen, so that the rate is probably below high, or "check failed"); per_round
    for codes; warnings, which say what to do.
    """
    return await RUNS.run(
        context,
        "ler",
        source=source,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        noise=noise,
        p=p,
        decoder=decoder,
        postselect=postselect,
        seconds=seconds,
        rel_err=rel_err,
        scales=scales,
        below=below,
        workers=workers,
        seed=seed,
    )


async def diagnose(
    context: Context,
    source: Source,
    rounds: Rounds = None,
    basis: Basis = None,
    common_readout: CommonReadout = False,
    noise: Noise = None,
    p: Strength = None,
    decoder: DecoderName = None,
    postselect: Selection = None,
    seconds: Seconds = 60,
    page: Page = False,
    workers: Workers = 1,
    seed: Seed = 0,
) -> dict[str, Any]:
    """Why does this circuit fail, and what should be improved first?

    Use it before you change a design.

    The answer is a summary: findings in sentences; the budget of the noise (share, and the factor
    on the logical error rate if this noise is halved); the smallest sets of faults that fail
    (sizes, patterns) with an example; the time steps and qubits that matter most. "report" is the
    path of a file with all details, for the tool report.
    """
    return await RUNS.run(
        context,
        "diagnose",
        source=source,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        noise=noise,
        p=p,
        decoder=decoder,
        postselect=postselect,
        seconds=seconds,
        workers=workers,
        seed=seed,
        save=RUNS.file("diagnosis", ".json"),
        page=RUNS.file("diagnosis", ".html") if page else None,
    )


def report(
    report: Annotated[
        str, Field(description='The path in the field "report" of a diagnosis or a comparison.')
    ],
    section: Annotated[
        Literal[
            "budget",
            "steps",
            "rounds",
            "qubits",
            "couplers",
            "blocks",
            "checks",
            "patterns",
            "cells",
            "detectors",
            "observables",
            "sizes",
            "smallest",
            "selection",
            "lines",
            "decisions",
            "ways",
            "ends",
            "mistakes",
        ]
        | None,
        Field(description="Which table. Without it: the summary again."),
    ] = None,
    design: Annotated[
        str | None,
        Field(
            description="For a comparison: the name of one variant. Without it, what_if is about all of them."
        ),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=100, description="So many rows.")] = 10,
    first: Annotated[int, Field(ge=0, description="Begin with this row.")] = 0,
    what_if: Annotated[
        dict[str, float] | None,
        Field(
            description='Factors for kinds of noise in the budget, such as {"CX": 0.5, "idle": 0}, or {"noise": 0.5} for all: the logical error rate if they had other strengths.'
        ),
    ] = None,
) -> dict[str, Any]:
    """Details of a diagnosis or a comparison that is finished, at once and without new sampling:
    one of its tables, or what_if for other strengths of the noise.

    For a circuit with IF and WHILE there are also: lines, the error budget by lines; decisions, how
    often each question gets a yes in all and in failing shots; ways, the answers on the paths of
    failing shots; ends, how these shots end; mistakes, where a decoder in the circuit was wrong.

    Use what_if to plan a noise budget. If its answer has "reliable": false, the change is too large
    for the sample: run the changed noise itself.
    """
    from . import tasks

    found = tasks.attempt(
        "report",
        {
            "file": report,
            "section": section,
            "design": design,
            "limit": limit,
            "first": first,
            "what_if": what_if,
        },
    )
    if "error" in found:
        raise ToolError(found["error"])
    found.pop("text")
    return found


async def compare(
    context: Context,
    variants: Annotated[
        list[Variant],
        Field(
            min_length=2,
            max_length=20,
            description="What each variant has of its own. Everything else is taken from the arguments below.",
        ),
    ],
    source: Annotated[
        str | None, Field(description="The source for variants that name none.")
    ] = None,
    rounds: Rounds = None,
    basis: Basis = None,
    common_readout: CommonReadout = False,
    noise: Noise = None,
    p: Strength = None,
    decoder: DecoderName = None,
    postselect: Selection = None,
    seconds: Annotated[
        float, Field(gt=0, le=36_000, description="Time limit for all variants together.")
    ] = 60,
    rel_err: Annotated[
        float,
        Field(
            gt=0,
            lt=1,
            description="Stop a variant at this relative standard error. Differences below about four times this value cannot be seen.",
        ),
    ] = 0.03,
    per: Annotated[
        Literal["auto", "shot", "round", "observable"],
        Field(
            description="Which rates are compared. auto: per shot, or per round and observable if these numbers differ."
        ),
    ] = "auto",
    why: Annotated[
        bool,
        Field(
            description="Also diagnose every variant: reasons for the difference, and the noise at which the order changes. Takes several times as long."
        ),
    ] = False,
    page: Page = False,
    workers: Workers = 1,
    seed: Seed = 0,
) -> dict[str, Any]:
    """Which design is better, and is the difference more than chance?

    Use it after every change instead of comparing two separate numbers yourself.

    Variants can differ in anything: circuit, code, decoder, noise. "verdict" is the answer in a
    sentence. "best" is null if the measurements do not tell which variant is the best; "candidates"
    are those that can still be it. "notes" say what makes a comparison unfair. With why: "reasons",
    "changes", and the path "report" for the tool report.
    """
    chosen, why = [v.model_dump(exclude_none=True) for v in variants], why or page
    return await RUNS.run(
        context,
        "compare",
        variants=chosen,
        source=source,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        noise=noise,
        p=p,
        decoder=decoder,
        postselect=postselect,
        seconds=seconds,
        rel_err=rel_err,
        per=per,
        save=RUNS.file("comparison", ".json") if why else None,
        page=RUNS.file("comparison", ".html") if page else None,
        workers=workers,
        seed=seed,
    )


Family = Annotated[
    str,
    Field(
        description="An expression with the size d, such as \"surface_code(d)\", or with noise of its own: \"toric_code(d).code_capacity(f'X_ERROR({p})', basis='Z')\"."
    ),
]
Sizes = Annotated[list[int], Field(min_length=2, max_length=10, description="Such as [3, 5, 7].")]
RoundsOfD = Annotated[str, Field(description="An expression with d.")]
Kept = Annotated[
    str | None,
    Field(
        description='The path in the field "file" of an earlier answer for the same family, noise and decoder, to go on with its points.'
    ),
]


async def sweep(
    context: Context,
    family: Family,
    sizes: Sizes,
    ps: Annotated[
        list[float],
        Field(
            min_length=1,
            max_length=20,
            description="Strengths of the noise, such as [0.0005, 0.001].",
        ),
    ],
    noise: Noise = None,
    rounds: RoundsOfD = "d",
    basis: Basis = None,
    common_readout: CommonReadout = False,
    decoder: DecoderName = None,
    target: Annotated[
        float | None,
        Field(
            gt=0,
            lt=1,
            description='A logical error rate, such as 1e-12: "needed" says which size reaches it.',
        ),
    ] = None,
    per: Annotated[
        Literal["auto", "round", "shot"],
        Field(description="Which rates. auto: per round if the rounds are known."),
    ] = "auto",
    seconds: Annotated[
        float, Field(gt=0, le=36_000, description="Time limit for all points together.")
    ] = 120,
    save: Kept = None,
    page: Page = False,
    workers: Workers = 1,
    seed: Seed = 0,
) -> dict[str, Any]:
    """How does a family of codes scale, and how large must the code be for a target?

    Use it below the threshold: it also measures very small rates.

    "findings" is the summary. "trends" has the factor by which the logical error rate falls if the
    size grows by 2, for every strength of the noise.
    """
    return await RUNS.run(
        context,
        "sweep",
        family=family,
        sizes=sizes,
        ps=ps,
        noise=noise,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        decoder=decoder,
        target=target,
        per=per,
        seconds=seconds,
        save=save or RUNS.file("sweep", ".json"),
        page=RUNS.file("sweep", ".html") if page else None,
        workers=workers,
        seed=seed,
    )


async def threshold(
    context: Context,
    family: Family,
    sizes: Sizes,
    ps: Annotated[
        list[float],
        Field(
            min_length=2,
            max_length=30,
            description="Two limits for a search, such as [0.001, 0.02], or all values to measure.",
        ),
    ],
    noise: Noise = None,
    rounds: RoundsOfD = "d",
    basis: Basis = None,
    common_readout: CommonReadout = False,
    decoder: DecoderName = None,
    per: Annotated[
        Literal["shot", "round"], Field(description="Which rates are compared.")
    ] = "shot",
    shots: Annotated[int, Field(ge=1000, le=100_000_000, description="For every point.")] = 20_000,
    seconds: Annotated[
        float,
        Field(
            gt=0,
            le=36_000,
            description="Time limit. If it is reached, the points so far are the answer, and the same call with save goes on.",
        ),
    ] = 300,
    save: Kept = None,
    page: Page = False,
    workers: Workers = 1,
    seed: Seed = 0,
) -> dict[str, Any]:
    """Below which noise do larger codes help?

    Use it to judge a family of codes, a decoder or a kind of noise. For one circuit use
    logical_error_rate, below the threshold use sweep.
    """
    return await RUNS.run(
        context,
        "threshold",
        family=family,
        sizes=sizes,
        ps=ps,
        noise=noise,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        decoder=decoder,
        per=per,
        shots=shots,
        seconds=seconds,
        save=save or RUNS.file("threshold", ".json"),
        page=RUNS.file("threshold", ".html") if page else None,
        workers=workers,
        seed=seed,
    )


async def check_circuit(
    context: Context,
    source: Source,
    rounds: Rounds = None,
    basis: Basis = None,
    common_readout: CommonReadout = False,
    noise: Noise = None,
    p: Strength = None,
    decoder: DecoderName = None,
    postselect: Selection = None,
    code: Annotated[
        str | None,
        Field(
            description='A code such as "surface_code(3)": does the circuit measure its checks? The data qubits must be 0, 1, ... in its order.'
        ),
    ] = None,
    same_as: Annotated[
        str | None,
        Field(
            description="Another noisy circuit, as a source: have both the same faults with the same effects?"
        ),
    ] = None,
    distance: Annotated[
        bool,
        Field(
            description="Whether to look for the smallest number of faults that make a logical error."
        ),
    ] = True,
) -> dict[str, Any]:
    """Is this circuit the experiment that is meant?

    Use it first for every circuit that you wrote or changed: it takes seconds.

    It looks for random and missing detectors, missing noise and an unsuitable decoder. With code, it
    compares the distance of the circuit with that of the code, and names the ancillas whose gates
    have a bad order. "ok" is false if there are "problems".
    """
    return await RUNS.run(
        context,
        "check",
        source=source,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        noise=noise,
        p=p,
        decoder=decoder,
        postselect=postselect,
        code=code,
        same_as=same_as,
        distance=distance,
    )


async def make_circuit(
    context: Context,
    source: Source,
    rounds: Rounds = None,
    basis: Basis = None,
    common_readout: CommonReadout = False,
    noise: Noise = None,
    p: Strength = None,
) -> dict[str, Any]:
    """Writes the Stim circuit of a code or a program into a file, with noise if a model is given.

    Use it to look at a circuit or to change it by hand; the path is a source for all tools.
    """
    return await RUNS.run(
        context,
        "circuit",
        source=source,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        noise=noise,
        p=p,
        save=RUNS.file("circuit", ".stim"),
    )


async def draw_diagram(
    context: Context,
    source: Annotated[
        str,
        Field(
            description="A source as for the other tools, or the name of something that is proved, such as Blossom, SI1000, Surface(5) or SurfaceRound(3). A code without rounds and noise is drawn itself."
        ),
    ],
    rounds: Rounds = None,
    basis: Basis = None,
    common_readout: CommonReadout = False,
    noise: Noise = None,
    p: Strength = None,
    decoder: DecoderName = None,
) -> dict[str, Any]:
    """Draws a code with its logical operators, a circuit with its noise and its detectors, a decoder or a noise model for the user.

    "page" is an HTML file: give the user its path. There a click makes an error, and the page shows what it flips and what the decoder says.
    In a notebook, write diagram(x) from scalerqec instead.
    """
    return await RUNS.run(
        context,
        "diagram",
        source=source,
        rounds=rounds,
        basis=basis,
        common_readout=common_readout,
        noise=noise,
        p=p,
        decoder=decoder,
        page=RUNS.file("diagram", ".html"),
    )


async def list_codes(
    context: Context,
    code: Annotated[
        str | None,
        Field(
            description="An expression such as \"bicycle_code('[[72,12,6]]')\": n, k and distance of this code."
        ),
    ] = None,
    matrices: Annotated[
        bool,
        Field(
            description="With code: also hx, hz and the schedule as lists, to write a changed code as CheckMatrices(hx, hz, schedule)."
        ),
    ] = False,
) -> dict[str, Any]:
    """What a source can be: the functions for codes, the steps of logical programs, the noise
    models and the decoders. With code: the numbers of one code.
    """
    return await RUNS.run(context, "codes", code=code, matrices=matrices)


async def find_proved(
    context: Context,
    what: Annotated[
        str,
        Field(
            description='Words such as "union find", "[[72,12,6]]", "toric code error rate". Empty: all entries of a kind.'
        ),
    ] = "",
    kind: Annotated[
        Literal["decoder", "code", "program", "noise", "rate", "curve", "paper", "form", "rule"]
        | None,
        Field(
            description="Only these. rate: of one circuit, curve: for every p, paper: a theorem about published numbers, form: a general form of theorem for a case of your own."
        ),
    ] = None,
    name: Annotated[
        str | None,
        Field(description='The name of one entry, such as "Blossom": its whole statement.'),
    ] = None,
) -> dict[str, Any]:
    """What Lean has already checked: decoders, codes, syndrome extraction, error rates, theorems about papers, and rules.

    Use it before you write a decoder, a program or a proof: each entry has the Python that gives it, and for which sizes it holds.
    "unknown" has the words that no entry has: nothing is proved about them yet.
    """
    return await RUNS.run(context, "proved", what=what, kind=kind, name=name)


async def wait_for(
    context: Context,
    run: Annotated[
        str, Field(description='The field "run" of an answer with the status "running".')
    ],
    stop: Annotated[bool, Field(description="Stop it instead.")] = False,
) -> dict[str, Any]:
    """The result of a run that took longer than a tool call may take.

    If it is still not finished, call this again.
    """
    if run not in RUNS.jobs:
        raise ToolError(f"there is no run {run!r}: its result was given already, or it was stopped")
    if stop:
        RUNS.jobs.pop(run).stop()
        return {"status": "stopped", "run": run}
    return await RUNS.watch(context, RUNS.jobs[run])


def guide(
    topic: Annotated[
        str,
        Field(
            json_schema_extra={"enum": [*topics()]},
            description="start is the overview, which says what is in the others.",
        ),
    ] = "start",
) -> str:
    """The manual for design work with these tools.

    Read "start" before the first task: the workflow, how to read a diagnosis, mistakes to avoid.
    """
    try:
        return _guide(topic)
    except ValueError as error:
        raise ToolError(str(error)) from None


def _tool(
    what: Callable[..., Any], title: str, writes: bool = False, structured: bool | None = None
) -> Tool:
    """A tool that refuses arguments with unknown names.

    Otherwise a misspelt one would be ignored without a word.
    """
    tool = Tool.from_function(
        what,
        title=title,
        structured_output=structured,
        annotations=ToolAnnotations(
            read_only_hint=not writes, destructive_hint=False, open_world_hint=False
        ),
    )
    tool.fn_metadata.arg_model.model_config["extra"] = "forbid"
    tool.fn_metadata.arg_model.model_rebuild(force=True)
    tool.parameters["additionalProperties"] = False
    return tool


def server() -> MCPServer:
    """The server with all tools, not started yet."""
    return MCPServer(
        "scalerqec",
        title="ScaLERQEC",
        version=version(),
        instructions=INSTRUCTIONS,
        log_level="WARNING",
        tools=[
            _tool(logical_error_rate, "Logical error rate"),
            _tool(diagnose, "Why a circuit fails", writes=True),
            _tool(report, "Details of a diagnosis"),
            _tool(compare, "Compare designs", writes=True),
            _tool(sweep, "How a family scales", writes=True),
            _tool(threshold, "Threshold", writes=True),
            _tool(check_circuit, "Check a circuit"),
            _tool(make_circuit, "Write a circuit", writes=True),
            _tool(draw_diagram, "Draw it", writes=True),
            _tool(list_codes, "Codes and noise models"),
            _tool(find_proved, "What is proved"),
            _tool(wait_for, "Result of a long run"),
            _tool(guide, "Manual"),
        ],
    )


def serve(folder: Path | None = None, wait: float = 45.0) -> None:
    """Serves until the client is gone.

    Reports and circuits are written into `folder`; after `wait` seconds a tool returns while its
    run goes on.
    """
    if not wait > 0:
        raise ValueError(f"wait must be a positive number of seconds, not {wait!r}")
    if folder is not None and folder.exists() and not folder.is_dir():
        raise ValueError(f"{folder} is no folder")
    RUNS.folder, RUNS.wait = (folder.absolute() if folder else RUNS.folder), wait
    try:
        server().run()
    finally:
        RUNS.stop()
