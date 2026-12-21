"""Tip stiffness under a working load.

A tool at the tip (e.g. a burr pressed into bone) pushes back along the tip direction. On a
curved robot that load mostly bends the notched sections, so the tip moves and the notch
strains rise. :func:`tip_load_response` solves the robot with the load applied (actuators
held at the design push/pull) and reports how far the tip moves.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import cppr_core
import numpy as np

from cppr_curve_optimization.design import RobotSpec
from cppr_curve_optimization.solver import SolveResult, evaluate_cosserat


@dataclass
class TipLoadResponse:
    """Robot response to a force at the tip."""

    force_n: float
    #: World-frame unit vector the force acts along (into the robot, against the tip tangent).
    direction: np.ndarray
    #: Tip displacement under the load, mm.
    deflection_mm: float
    #: The loaded solve (strains under load are in ``loaded.max_strain`` / ``notch_strains``).
    loaded: SolveResult

    @property
    def stiffness_n_per_mm(self) -> float:
        return float(self.force_n / max(self.deflection_mm, 1e-9))


def tip_direction(solve: SolveResult | np.ndarray) -> np.ndarray:
    """Unit tangent at the tip of a solved centerline or point array (pointing out of the tip)."""
    pts = np.asarray(solve.centerline if isinstance(solve, SolveResult) else solve, dtype=float)
    for k in range(2, len(pts) + 1):
        d = pts[-1] - pts[-k]
        n = float(np.linalg.norm(d))
        if n > 1e-9:
            return d / n
    return np.array([0.0, 0.0, 1.0])


def tip_load_response(
    robot: RobotSpec,
    force_n: float,
    *,
    solve: SolveResult | None = None,
    session: cppr_core.CosseratSession | None = None,
    **solve_kwargs,
) -> TipLoadResponse:
    """Applies ``force_n`` at the tip, pushing back along the tip tangent (an axial working load).

    ``solve`` is the unloaded solve of ``robot`` (computed when omitted). The load is added to any
    tip wrench the robot already carries. ``session`` and ``solve_kwargs`` go to
    :func:`evaluate_cosserat`; use a session separate from the unloaded solves so warm starts stay
    on one load case.
    """
    if solve is None:
        solve = evaluate_cosserat(robot, **solve_kwargs)
    direction = -tip_direction(solve)
    loaded_robot = copy.copy(robot)
    wrench = list(robot.tip_load_world)
    for i in range(3):
        wrench[3 + i] += float(force_n) * float(direction[i])
    loaded_robot.tip_load_world = tuple(wrench)
    loaded = evaluate_cosserat(loaded_robot, session, **solve_kwargs)
    deflection = float(np.linalg.norm(np.asarray(loaded.tip) - np.asarray(solve.tip)))
    return TipLoadResponse(float(force_n), direction, deflection, loaded)
