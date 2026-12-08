"""Process memory probes from /proc (Linux).

`ru_maxrss` (getrusage/wait4) survives fork+exec, so a child reports at least its parent's RSS
at fork time. VmHWM belongs to the address space created by exec, and writing "5" to
/proc/self/clear_refs resets it. That lets a worker measure the peak of the timed phase alone.

Adapters that run an external binary use `run_child`: it polls the child's VmHWM while the child
runs (VmHWM only grows, so the last reading is the peak, missing at most one poll interval at the
end) and keeps the largest child peak. The worker charges that peak minus the input size: the
child loads its own copy of the data, which the worker's baseline already holds.
"""

import subprocess
import time
from pathlib import Path

PROC_STATUS = Path("/proc/self/status")
PROC_CLEAR_REFS = Path("/proc/self/clear_refs")
RESET_PEAK_RSS = "5"
CHILD_POLL_S = 0.01
BYTES_PER_KB = 1024

_child_peak_kb = 0


def status_kb(field: str, status: Path = PROC_STATUS) -> int:
    for line in status.read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1])
    raise KeyError(field)


def current_rss_kb() -> int:
    return status_kb("VmRSS")


def peak_rss_kb() -> int:
    return status_kb("VmHWM")


def reset_peak_rss() -> None:
    PROC_CLEAR_REFS.write_text(RESET_PEAK_RSS)


def child_added_rss_kb(input_bytes: int) -> int:
    """Largest child peak beyond its copy of the input; 0 if no child ran."""
    return max(_child_peak_kb - input_bytes // BYTES_PER_KB, 0)


def _try_peak_kb(status: Path) -> int:
    # An exited (zombie) or reaped child has no VmHWM line or no /proc entry.
    try:
        return status_kb("VmHWM", status)
    except (FileNotFoundError, ProcessLookupError, KeyError):
        return 0


def run_child(command: list[str], env: dict[str, str]) -> None:
    """Run `command` to completion, recording its peak RSS; raise if it fails."""
    global _child_peak_kb
    process = subprocess.Popen(command, env=env)
    status = Path(f"/proc/{process.pid}/status")
    peak_kb = 0
    while process.poll() is None:
        peak_kb = max(peak_kb, _try_peak_kb(status))
        time.sleep(CHILD_POLL_S)
    _child_peak_kb = max(_child_peak_kb, peak_kb)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
