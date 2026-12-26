"""For measurements on a machine that is busy with other things.

Import this module before scalerqec: then all time limits, speeds and durations refer to the CPU
time of this process, as if it had a core of its own. Only for runs with one worker.
"""

import sys
import time

wall = time.perf_counter

# process_time has steps of 16 ms there, so count processor cycles instead
if sys.platform == "win32":
    import ctypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.QueryProcessCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    process, count = kernel.GetCurrentProcess(), ctypes.c_uint64()

    def cycles() -> int:
        kernel.QueryProcessCycleTime(process, ctypes.byref(count))
        return count.value

    def measure(seconds: float) -> float:
        """Cycles per second of process_time."""
        start = step = time.process_time()
        while step == start:
            step = time.process_time()
        first = cycles()
        while time.process_time() < step + seconds:
            pass
        return (cycles() - first) / (time.process_time() - step)

    rate = measure(0.5)
    time.perf_counter = lambda: cycles() / rate
else:
    time.perf_counter = time.process_time
