"""Wrappers around cppr-core's PCC and 3D Cosserat solvers + curve error metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import cppr_core
from cppr_curve_optimization.curves import resample_arclength
from cppr_curve_optimization.design import RobotSpec


@dataclass
class SolveResult:
    """Solved robot centerline and solver diagnostics."""

    model: str
    centerline: np.ndarray
    tip: np.ndarray
    converged: bool
    iterations: int
    residual: float
    solve_time_ms: float
    message: str | None = None
    section_centerlines: list[np.ndarray] | None = None
    #: Largest notch bending strain (fraction) anywhere in the robot.
    max_strain: float = 0.0
    #: Largest strain / material strain limit anywhere in the robot (> 1 means over the limit).
    max_strain_utilization: float = 0.0
    #: Per-section lists of per-notch utilizations (strain / strain limit), base to tip.
    notch_utilizations: list[list[float]] | None = None
    #: Per-section lists of per-notch peak strains (fraction), base to tip.
    notch_strains: list[list[float]] | None = None
    #: Per-section lists of per-notch in-plane curvatures ``(outer, inner)``, 1/m, base to tip.
    notch_kappas: list[list[tuple[float, float]]] | None = None

    @property
    def within_strain_limit(self) -> bool:
        return self.max_strain_utilization <= 1.0 + 1e-9


@dataclass
class CurveFitMetrics:
    """Curve-fitting error metrics (in millimetres) against a target curve."""

    rms_mm: float
    max_mm: float
    mean_mm: float
    tip_error_mm: float
    nearest_rms_mm: float
    pointwise_mm: np.ndarray
    s_norm: np.ndarray


def _solve_result(raw: dict) -> SolveResult:
    sections = raw.get("sections", [])
    return SolveResult(
        model=str(raw["model"]),
        centerline=np.asarray(raw["centerline"], dtype=float),
        tip=np.asarray(raw["tip"], dtype=float),
        converged=bool(raw["converged"]),
        iterations=int(raw["iterations"]),
        residual=float(raw["residual"]),
        solve_time_ms=float(raw["solve_time_ms"]),
        message=raw["message"],
        section_centerlines=[np.asarray(sec["centerline"], dtype=float) for sec in sections],
        max_strain=float(raw.get("max_strain", 0.0)),
        max_strain_utilization=float(raw.get("max_strain_utilization", 0.0)),
        notch_utilizations=[
            [float(n["utilization"]) for n in sec.get("notch_strains", [])] for sec in sections
        ],
        notch_strains=[[float(n["max_strain"]) for n in sec.get("notch_strains", [])] for sec in sections],
        notch_kappas=[
            [
                (float(n.get("kappa_outer_per_m", 0.0)), float(n.get("kappa_inner_per_m", 0.0)))
                for n in sec.get("notch_strains", [])
            ]
            for sec in sections
        ],
    )


def evaluate_pcc(robot: RobotSpec) -> SolveResult:
    """Evaluates the Piecewise-Constant Curvature (PCC) model from ``cppr-core``."""
    raw = cppr_core.solve_pcc(
        [s.to_core_dict(pcc=True) for s in robot.sections],
        list(robot.rolls_deg),
        list(robot.q_mm),
        robot.base_pose.to_core_dict(),
    )
    return _solve_result(raw)


def evaluate_cosserat(
    robot: RobotSpec,
    session: cppr_core.CosseratSession | None = None,
    *,
    samples_per_notch: int = 4,
    curvature_modes: int = 3,
    torsion_modes: int = 2,
    planar: bool = False,
    centroid_scale: float = 1.0,
    max_iterations: int = 80,
    residual_tolerance: float = 1e-7,
    max_push_pull_fraction: float = 0.5,
) -> SolveResult:
    """Evaluates the 3D Cosserat rod model from ``cppr-core``."""
    sec_dicts = [s.to_core_dict() for s in robot.sections]
    rolls = list(robot.rolls_deg)
    pp = list(robot.push_pull_mm)
    base = robot.base_pose.to_core_dict()
    grav = list(robot.gravity_m_s2)
    tip_load = list(robot.tip_load_world)

    if session is not None:
        raw = session.solve(
            sec_dicts,
            rolls,
            pp,
            base_pose=base,
            gravity_enabled=robot.gravity_enabled,
            gravity_m_s2=grav,
            tip_load_world=tip_load,
        )
    else:
        raw = cppr_core.solve_cosserat(
            sec_dicts,
            rolls,
            pp,
            base_pose=base,
            gravity_enabled=robot.gravity_enabled,
            gravity_m_s2=grav,
            tip_load_world=tip_load,
            samples_per_notch=samples_per_notch,
            curvature_modes=curvature_modes,
            torsion_modes=torsion_modes,
            planar=planar,
            centroid_scale=centroid_scale,
            max_iterations=max_iterations,
            residual_tolerance=residual_tolerance,
            max_push_pull_fraction=max_push_pull_fraction,
        )

    return _solve_result(raw)


def compute_curve_metrics(
    centerline_mm: np.ndarray,
    target_mm: np.ndarray,
    n_samples: int = 80,
) -> CurveFitMetrics:
    """Computes arc-length-matched and nearest-point 3D fitting error metrics."""
    actual, _, _ = resample_arclength(centerline_mm, n_samples=n_samples)
    target, _, _ = resample_arclength(target_mm, n_samples=n_samples)
    pointwise = np.linalg.norm(actual - target, axis=1)
    rms = float(np.sqrt(np.mean(pointwise**2)))
    tip_err = float(np.linalg.norm(actual[-1] - target[-1]))

    # Nearest-point RMS between actual samples and dense target samples.
    diff_mat = actual[:, None, :] - target[None, :, :]
    nearest_d = np.min(np.linalg.norm(diff_mat, axis=2), axis=1)
    nearest_rms = float(np.sqrt(np.mean(nearest_d**2)))

    return CurveFitMetrics(
        rms_mm=rms,
        max_mm=float(np.max(pointwise)),
        mean_mm=float(np.mean(pointwise)),
        tip_error_mm=tip_err,
        nearest_rms_mm=nearest_rms,
        pointwise_mm=pointwise,
        s_norm=np.linspace(0.0, 1.0, n_samples),
    )
