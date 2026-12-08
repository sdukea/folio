"""Measure the server's memory: GPU memory on CUDA or MPS, and the process's RSS everywhere.

A background thread samples RSS every 50 ms and keeps the peak; CUDA keeps its own exact peak.
"""

from __future__ import annotations

import threading

import psutil
import torch


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class MemoryMonitor:
    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.proc = psutil.Process()  # this process: the server, when started in its lifespan
        self.device = detect_device()
        self._peak_rss = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        self._peak_rss = max(self._peak_rss, self.proc.memory_info().rss)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):  # wait() returns True once stop() is called
            self._sample()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def reset(self) -> None:
        """Start measuring peaks from now. RSS may not shrink after Python frees memory, so the
        peak restarts at the current RSS, not at zero."""
        self._peak_rss = self.proc.memory_info().rss
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def snapshot(self) -> dict[str, int | str | None]:
        """Current and peak numbers, in bytes."""
        self._sample()
        out: dict[str, int | str | None] = {
            "device": self.device,
            "rss": self.proc.memory_info().rss,
            "peak_rss": self._peak_rss,
        }
        if self.device == "cuda":
            out.update(
                allocated=torch.cuda.memory_allocated(),  # tensors alive right now
                reserved=torch.cuda.memory_reserved(),  # what PyTorch holds from the driver
                peak_allocated=torch.cuda.max_memory_allocated(),
            )
        elif self.device == "mps":
            out.update(
                allocated=torch.mps.current_allocated_memory(),
                driver=torch.mps.driver_allocated_memory(),
            )
        return out
