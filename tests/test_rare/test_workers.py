"""Worker processes, started from scripts as people write them: without `if __name__ ==
"__main__":`.
"""

import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

from scalerqec.rare import Experiment, monte_carlo, workers

from .small import repetition

# Monte Carlo judges its first batches itself. 1000 failures of a code with 24 detectors are enough
# work to need the others.
SCRIPT = """
import sys
import pymatching, stim
from scalerqec import rare

print("the script runs")
circuit = stim.Circuit.generated("repetition_code:memory", distance=5, rounds=5, before_round_data_depolarization=0.05, before_measure_flip_probability=0.05)

class Mine:
    def __init__(self, model):
        self.matching = pymatching.Matching.from_detector_error_model(model)
    def decode_batch(self, detectors):
        return self.matching.decode_batch(detectors)

def many(detectors):
    return detectors.sum(axis=1) > 8

def tell(kind, problem, trace):
    sys.__excepthook__(kind, problem, trace)
    print(f"{kind.__name__}: {problem}")

if __name__ == "__main__":
    sys.excepthook = tell
"""


def run(tmp_path, work):
    script = tmp_path / "script.py"
    script.write_text(SCRIPT + work, encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300
    )


def test_a_script_needs_no_guard(tmp_path):
    done = run(
        tmp_path,
        "print(rare.monte_carlo(rare.Experiment(circuit, workers=2), failures=1000).ler > 0)",
    )
    assert done.returncode == 0, done.stderr
    # once, not once more in every worker
    assert done.stdout.split() == ["the", "script", "runs", "True"]


def error(done):
    """The message with which the script ended.

    The script writes it to stdout as well: workers that die write to stderr at the same time, also
    into the middle of a line.
    """
    said = [line for line in done.stdout.split("\n") if line.startswith("RuntimeError: ")]
    assert done.returncode and len(said) == 1, (done.stdout, done.stderr)
    return said[0]


@pytest.mark.parametrize("guard", [True, False])
@pytest.mark.parametrize("mine", ["Mine", "postselect=many"])
def test_a_decoder_or_a_condition_from_the_script_needs_one(tmp_path, mine, guard):
    work = (
        f"print(rare.monte_carlo(rare.Experiment(circuit, {mine}, workers=2), failures=1000).ler > "
        "0)"
    )
    done = run(tmp_path, f'if __name__ == "__main__":\n    {work}' if guard else work)
    if guard:
        assert done.returncode == 0 and "True" in done.stdout, done.stderr
    else:
        assert 'put its work under `if __name__ == "__main__":`' in error(done)


def test_a_worker_that_dies_is_not_blamed_on_the_guard_alone(tmp_path):
    """A decoder ends its process while it works, as compiled ones do after a bad access to memory,
    and the script has its guard.
    """
    script = """
class Dies(Mine):
    def decode_batch(self, detectors):
        if len(detectors) > 100 and "spawn" in " ".join(sys.orig_argv):
            os._exit(3)
        return super().decode_batch(detectors)

if __name__ == "__main__":
    rare.monte_carlo(rare.Experiment(circuit, Dies, workers=2), failures=1000)
"""
    done = run(tmp_path, "import os\n" + script)
    assert (
        "a worker process could not start, or ended while it worked, as if the memory was full"
        in error(done)
    )


@pytest.mark.parametrize(
    "mine, said",
    [
        ("", "a worker process ended before its work was done"),
        ("Mine, ", 'put its work under `if __name__ == "__main__":`'),
    ],
)
def test_nobody_waits_for_a_worker_that_dies_before_it_reads(tmp_path, mine, said):
    """The circuit is larger than a pipe.

    Without a home, Python ends at once. With the decoder of the script, the worker ends when it
    imports the script.
    """
    script = f"""
large = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=60, after_clifford_depolarization=0.004).flattened()
experiment = rare.Experiment(large, {mine}workers=2)
if not {bool(mine)}:
    os.environ["PYTHONHOME"] = "nowhere"
print(len(str(large)) > 1 << 16)
rare.monte_carlo(experiment, failures=1000)
"""
    done = run(tmp_path, "import os\n" + script)
    assert said in error(done) and "True" in done.stdout


def test_a_pipe_that_breaks_while_the_workers_start(monkeypatch):
    """Python has a process of its own beside the workers, except on Windows. If this one ends at once, it is the pipe to it that breaks."""

    def start(*_):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(workers, "start", start)
    with pytest.raises(RuntimeError, match="a worker process ended before its work was done"):
        monte_carlo(Experiment(repetition(5, 5, 0.05), workers=2), failures=1000)


def test_every_worker_gets_a_state_that_is_larger_than_the_pipe(tmp_path):
    """All of them start at the same time.

    One that waits for its state for ever would not end with the pool.
    """
    script = """
import time
from scalerqec.rare import workers

if __name__ == "__main__":
    with workers.start(5, len, b"x" * 1_000_000) as pool:
        jobs = [pool.submit(workers.run, time.sleep, 0.1) for _ in range(10)]
        print([job.result() for job in jobs] == [None] * 10)
"""
    done = run(tmp_path, script)
    assert done.returncode == 0 and "True" in done.stdout and "_hand_over" not in done.stderr, (
        done.stderr
    )


def test_workers_end_when_the_script_is_killed(tmp_path):
    """Nobody tells them.

    Each worker opens a connection when it begins to work, and the system closes it when the process
    ends.
    """
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(300)
        script = tmp_path / "script.py"
        script.write_text(
            SCRIPT
            + f"""
import multiprocessing, os, socket

class Connected(Mine):
    line = None
    def decode_batch(self, detectors):
        if multiprocessing.parent_process() and not Connected.line:
            Connected.line = socket.create_connection(("127.0.0.1", {server.getsockname()[1]}))
            Connected.line.sendall(os.getpid().to_bytes(4, "little"))
        return super().decode_batch(detectors)

if __name__ == "__main__":
    rare.monte_carlo(rare.Experiment(circuit, Connected, workers=2), failures=10**9)
""",
            encoding="utf-8",
        )
        with subprocess.Popen([sys.executable, str(script)]) as process:
            try:
                workers = [server.accept()[0] for _ in range(2)]
                pids = [int.from_bytes(worker.recv(4), "little") for worker in workers]
            finally:
                process.kill()
    ended = []
    for worker, pid in zip(workers, pids):
        with worker:
            worker.settimeout(30)
            try:
                ended.append(worker.recv(1) == b"")
            except ConnectionResetError:
                ended.append(True)
            except TimeoutError:
                ended.append(False)
                os.kill(pid, signal.SIGTERM)
    assert ended == [True, True]


def test_ctrl_c_ends_the_jobs_and_not_the_workers(tmp_path):
    """It reaches all processes of a terminal, as "interrupt" does in a notebook on Linux.

    Here they have a terminal of their own.
    """
    script = tmp_path / "script.py"
    script.write_text(
        SCRIPT
        + """
import ctypes, os, signal, threading, time

def nap(experiment, seconds):
    for _ in range(int(20 * seconds)):
        time.sleep(0.05)
    return os.getpid()

def press():
    if os.name == "nt":
        ctypes.windll.kernel32.GenerateConsoleCtrlEvent(0, 0)
    else:
        os.killpg(0, signal.SIGINT)

def interrupted(work, *arguments):
    threading.Timer(1, press).start()
    try:
        work(*arguments)
    except KeyboardInterrupt:
        print("interrupted")

if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)  # in case that Ctrl+C is ignored where the tests run
    with rare.Experiment(circuit, Mine, workers=2) as experiment:
        workers = set()
        while len(workers) < 2:
            workers.update(experiment.map(nap, [(0.1,)] * 4))
        pool = experiment._pool
        interrupted(time.sleep, 600)
        interrupted(lambda: list(experiment.map(nap, [(600,)] * 2)))
        print(set(experiment.map(nap, [(0.1,)] * 4)) <= workers and experiment._pool is pool)
""",
        encoding="utf-8",
    )
    own = (
        {"creationflags": subprocess.CREATE_NO_WINDOW}
        if sys.platform == "win32"
        else {"start_new_session": True}
    )
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, **own
    )
    assert done.stdout.split()[-3:] == ["interrupted", "interrupted", "True"] and not done.stderr


def test_workers_that_have_ended_are_replaced():
    """Ctrl+C ends them if they are just starting.

    The next call must not say that the memory is full.
    """
    others = multiprocessing.active_children()
    with Experiment(repetition(5, 5, 0.03), workers=2) as experiment:
        first = monte_carlo(experiment, failures=1000)
        for process in multiprocessing.active_children():
            if process not in others:
                process.terminate()
        with pytest.raises(BrokenProcessPool):
            while True:  # until this is noticed
                experiment._pool.submit(int)
                time.sleep(0.01)
        assert monte_carlo(experiment, failures=1000).ler == first.ler


def test_threads_can_start_workers_at_the_same_time():
    script = sys.modules["__main__"]

    def one(seed):
        with Experiment(repetition(5, 5, 0.03), workers=2) as experiment:
            return monte_carlo(experiment, failures=1000, seed=seed)

    with ThreadPoolExecutor(3) as threads:
        assert all(result.ler > 0 for result in threads.map(one, range(3)))
    assert sys.modules["__main__"] is script
