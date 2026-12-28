"""
Memory of the process, for the log: how much the service holds and how much is left in the machine.
Reads /proc only; any failure gives an empty string (never breaks a job).
"""
import ctypes
import gc
import os


def _kb(path: str, key: str) -> int:
    try:
        with open(path, "r") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def mem_line() -> str:
    """"rss=3120MB peak=3300MB | machine: available=1800MB swap_free=900MB"."""
    try:
        rss = _kb("/proc/self/status", "VmRSS") // 1024
        hwm = _kb("/proc/self/status", "VmHWM") // 1024
        av = _kb("/proc/meminfo", "MemAvailable") // 1024
        sw = _kb("/proc/meminfo", "SwapFree") // 1024
        return f"rss={rss}MB peak={hwm}MB | machine: available={av}MB swap_free={sw}MB"
    except Exception:
        return ""


def release_memory() -> None:
    """Between pieces of a long recording: collect the garbage and give the free memory back to the system
    (glibc keeps freed blocks of the big buffers otherwise)."""
    try:
        gc.collect()
    except Exception:
        pass
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
