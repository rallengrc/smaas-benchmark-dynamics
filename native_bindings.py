from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np


def native_library_path(environment_name: str = "SMAAS_NATIVE_RK4") -> Path | None:
    configured = os.environ.get(environment_name)
    if not configured:
        return None
    path = Path(configured)
    if not path.is_file():
        raise FileNotFoundError(f"{environment_name} does not exist: {path}")
    return path


def rk4_native_probe(state: np.ndarray, parameters: np.ndarray, time: float, step: float) -> np.ndarray:
    library_path = native_library_path()
    if library_path is None:
        raise RuntimeError("SMAAS_NATIVE_RK4 is not configured")
    library = ctypes.CDLL(library_path.as_posix())
    function = library.rk4_rotor_step
    double_pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    function.argtypes = [double_pointer, double_pointer, ctypes.c_double, ctypes.c_double, double_pointer]
    function.restype = None
    output = np.empty_like(state, dtype=np.float64)
    function(state, parameters, time, step, output)
    return output


def fortran_thermal_rate(velocity: float, speed: float, temperature: float) -> float:
    library_path = native_library_path("SMAAS_NATIVE_FORTRAN")
    if library_path is None:
        raise RuntimeError("SMAAS_NATIVE_FORTRAN is not configured")
    library = ctypes.CDLL(library_path.as_posix())
    function = library.rotor_thermal_rate
    output = ctypes.c_double()
    function.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    function.restype = None
    function(velocity, speed, temperature, ctypes.byref(output))
    return output.value
