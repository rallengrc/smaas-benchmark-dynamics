from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

Domain = Literal["rotor", "reactor"]


@dataclass(frozen=True)
class Trajectory:
    domain: Domain
    times: np.ndarray
    states: np.ndarray
    derivatives: np.ndarray
    parameters: np.ndarray


@dataclass(frozen=True)
class TrajectoryDataset:
    branch_inputs: np.ndarray
    trunk_inputs: np.ndarray
    targets: np.ndarray
    case_ids: np.ndarray


def _rotor_rhs(parameters: np.ndarray):
    speed, damping, eccentricity = parameters

    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        displacement, velocity, temperature = state
        acceleration = (
            -14.0**2 * displacement
            - damping * velocity
            + eccentricity * speed**2 * np.cos(speed * _time)
            - 18.0 * displacement**3
        )
        temperature_rate = 0.018 * velocity**2 + 0.0004 * speed - 0.05 * (temperature - 300.0)
        return np.asarray([velocity, acceleration, temperature_rate], dtype=np.float64)

    return rhs


def _reactor_rhs(parameters: np.ndarray):
    reactivity_drop, cooling_rate, thermal_inertia = parameters

    def rhs(_time: float, state: np.ndarray) -> np.ndarray:
        power, reactivity, temperature = state
        target_reactivity = -reactivity_drop
        reactivity_rate = 0.8 * (target_reactivity - reactivity)
        feedback = -0.0015 * (temperature - 300.0)
        power_rate = ((reactivity + feedback) / 0.012) * power
        temperature_rate = (0.22 * power - cooling_rate * (temperature - 300.0)) / thermal_inertia
        return np.asarray([power_rate, reactivity_rate, temperature_rate], dtype=np.float64)

    return rhs


def _parameters(domain: Domain, case_id: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + case_id * 104_729)
    if domain == "rotor":
        parameters = np.asarray(
            [rng.uniform(9.0, 18.0), rng.uniform(0.2, 1.2), rng.uniform(0.0004, 0.0015)],
            dtype=np.float64,
        )
        initial = np.asarray([rng.uniform(-0.01, 0.01), rng.uniform(-0.05, 0.05), 300.0])
    elif domain == "reactor":
        parameters = np.asarray(
            [rng.uniform(0.012, 0.040), rng.uniform(0.15, 0.45), rng.uniform(5.0, 12.0)],
            dtype=np.float64,
        )
        initial = np.asarray([rng.uniform(0.95, 1.05), 0.0, rng.uniform(299.0, 301.0)])
    else:
        raise ValueError(f"unsupported domain: {domain}")
    return parameters, initial


def generate_trajectory(domain: Domain, case_id: int, steps: int, seed: int = 1234) -> Trajectory:
    if steps < 3:
        raise ValueError("steps must be at least 3")
    parameters, initial = _parameters(domain, case_id, seed)
    rhs = _rotor_rhs(parameters) if domain == "rotor" else _reactor_rhs(parameters)
    horizon = 0.8 if domain == "rotor" else 20.0
    times = np.linspace(0.0, horizon, steps, dtype=np.float64)
    solution = solve_ivp(
        rhs,
        (times[0], times[-1]),
        initial,
        method="DOP853",
        t_eval=times,
        rtol=1e-7,
        atol=1e-9,
    )
    if not solution.success:
        raise RuntimeError(f"adaptive integration failed: {solution.message}")
    states = solution.y.T
    derivatives = np.asarray([rhs(time, state) for time, state in zip(times, states)])
    return Trajectory(
        domain=domain,
        times=times,
        states=states.astype(np.float32),
        derivatives=derivatives.astype(np.float32),
        parameters=parameters.astype(np.float32),
    )


def generate_dataset(domain: Domain, cases: int, steps: int, seed: int = 1234) -> TrajectoryDataset:
    if cases < 2:
        raise ValueError("cases must be at least 2 for train/validation splitting")
    trajectories = [generate_trajectory(domain, case_id, steps, seed) for case_id in range(cases)]
    branch_inputs = np.concatenate(
        [
            np.concatenate(
                [trajectory.states, np.broadcast_to(trajectory.parameters, trajectory.states.shape)],
                axis=1,
            )
            for trajectory in trajectories
        ]
    )
    trunk_inputs = np.concatenate([trajectory.times[:, None] for trajectory in trajectories])
    targets = np.concatenate([trajectory.derivatives for trajectory in trajectories])
    case_ids = np.concatenate(
        [np.full(len(trajectory.times), case_id, dtype=np.int64) for case_id, trajectory in enumerate(trajectories)]
    )
    return TrajectoryDataset(
        branch_inputs=branch_inputs.astype(np.float32),
        trunk_inputs=trunk_inputs.astype(np.float32),
        targets=targets.astype(np.float32),
        case_ids=case_ids,
    )
