"""GPU energy per run: joules, average power and tokens per joule.

NVML, the library behind nvidia-smi, keeps a counter of the energy the GPU has used since the
driver loaded, in millijoules. Reading it before and after a run gives the run's energy
exactly, with no sampling. It exists on Volta GPUs and newer (the T4 is Turing: it has it).
Anywhere else nvml_meter() returns None and results have no energy section.

A GPU draws power even when it does nothing, so a run's energy has two parts:

    total energy = idle power x duration + what the work added
    net energy   = total energy - idle power x duration

tokens/J uses the total (what the electricity bill sees); net tokens/J uses only what the
work added, which compares configurations more fairly when runs take different times.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol


class EnergyMeter(Protocol):
    def joules(self) -> float:
        """Energy used since some fixed moment. Only differences between readings matter."""
        ...


class NvmlEnergyMeter:
    def __init__(self, index: int = 0) -> None:
        import pynvml  # from the nvidia-ml-py package: pip install -e ".[energy]"

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.joules()  # fails here, not mid-run, if this GPU has no energy counter

    def joules(self) -> float:
        return self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle) / 1000  # mJ -> J


def nvml_meter(index: int = 0) -> NvmlEnergyMeter | None:
    """The GPU's energy counter, or None (no NVIDIA GPU, no driver, or no nvidia-ml-py)."""
    try:
        return NvmlEnergyMeter(index)
    except Exception:
        return None


def idle_power(
    meter: EnergyMeter,
    seconds: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> float:
    """Watts drawn while nothing runs: measure it with the server up and no requests."""
    j0, t0 = meter.joules(), clock()
    sleep(seconds)
    return (meter.joules() - j0) / (clock() - t0)


def energy_summary(joules: float, duration_s: float, idle_w: float, output_tokens: int) -> dict:
    net = max(0.0, joules - idle_w * duration_s)  # can't go below zero, even with noisy idle
    return {
        "energy_j": joules,
        "avg_power_w": joules / duration_s if duration_s > 0 else 0.0,
        "idle_w": idle_w,
        "net_energy_j": net,
        "tokens_per_j": output_tokens / joules if joules > 0 else 0.0,
        "net_tokens_per_j": output_tokens / net if net > 0 else None,
    }
