"""Integration hook for the DASCOT static scheduler (the ``wisq`` tool).

DASCOT (Molavi et al., OOPSLA 2025) produces a static schedule that assumes magic
states are always available at fixed peripheral distillation factories.  The
PureMagic paper compares against it by running Clifford+T circuits through the
mapping-and-routing mode of DASCOT's ``wisq`` tool and computing volume as the
number of time steps times the device area, then augmenting the area by 121
qubits per magic patch to account for distillation (the number required to
deliver one magic state per cycle from a 15-to-1 factory pipeline).

``wisq`` is an external tool (https://github.com/qqq-wisc/wisq) and is not
vendored here.  This module provides the volume-accounting conventions and an
optional subprocess entry point; if ``wisq`` is not installed the call raises a
clear error rather than fabricating numbers.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass

# Distillation patches required to deliver one magic state per logical cycle from
# a staggered 15-to-1 pipeline (Litinski 2019).
DISTILLATION_PATCHES_PER_PORT = 121


@dataclass
class DascotResult:
    time_steps: int
    device_area: int
    magic_ports: int
    include_distillation: bool

    @property
    def volume(self) -> int:
        area = self.device_area
        if self.include_distillation:
            area += DISTILLATION_PATCHES_PER_PORT * self.magic_ports
        return self.time_steps * area

    @property
    def efficiency(self) -> float:
        v = self.volume
        return 1.0 / v if v else 0.0


def wisq_available() -> bool:
    return shutil.which("wisq") is not None


def run_wisq(qasm_path: str, timeout_s: int = 14400) -> DascotResult:
    """Run wisq mapping/routing on a QASM file and parse its volume.

    Raises ``RuntimeError`` if wisq is not installed.  The parsing of wisq's
    output (time steps, device area, magic ports) is intentionally left as the
    integration point for a local wisq build, since its output format is
    version-specific.
    """
    if not wisq_available():
        raise RuntimeError(
            "wisq is not installed; install from https://github.com/qqq-wisc/wisq "
            "to run the DASCOT comparison"
        )
    raise NotImplementedError(
        "wisq output parsing is environment-specific; wire it up to your local "
        "wisq build here, returning DascotResult(time_steps, device_area, magic_ports)"
    )
