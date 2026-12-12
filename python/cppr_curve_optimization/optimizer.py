"""Multi-stage CPPR design optimization: PCC initialization -> 3D Cosserat refinement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

import cppr_core
from cppr_curve_optimization.curves import analyze_curve, resample_arclength
from cppr_curve_optimization.design import BasePoseSpec, MaterialSpec, RobotSpec, SectionSpec
from cppr_curve_optimization.solver import (
    CurveFitMetrics,
    SolveResult,
    compute_curve_metrics,
    evaluate_cosserat,
    evaluate_pcc,
)


@dataclass
class OptimizationResult:
    """Output of a single optimization stage (PCC or Cosserat)."""

    stage: str
    robot: RobotSpec
    solve: SolveResult
    metrics: CurveFitMetrics
    nfev: int
    history_rms_mm: list[float] = field(default_factory=list)


def depths_from_coeffs(
    segments: int,
    coeffs: np.ndarray | list[float],
    d_min: float,
    d_max: float,
) -> list[float]:
    """Maps polynomial coefficients ``c0 + c1*u + c2*(2u^2 - 1)`` over ``u in [-1, 1]`` to clipped depths."""
    if segments <= 1:
        val = float(np.clip(coeffs[0], d_min, d_max))
        return [val]
    u = np.linspace(-1.0, 1.0, segments)
    vals = np.full(segments, float(coeffs[0]), dtype=float)
    if len(coeffs) >= 2:
        vals = vals + float(coeffs[1]) * u
    if len(coeffs) >= 3:
        vals = vals + float(coeffs[2]) * (1.5 * u**2 - 0.5)
    vals = np.clip(vals, d_min, d_max)
    return [float(v) for v in vals]


def coeffs_from_depths(depths: list[float], degree: int) -> list[float]:
    """Fits initial Legendre-like coefficients ``[c0, c1, ...]`` to a depth array."""
    mean = float(np.mean(depths))
    if degree <= 0 or len(depths) <= 1:
        return [mean]
    u = np.linspace(-1.0, 1.0, len(depths))
    y = np.asarray(depths, dtype=float)
    c1 = float(np.dot(u, y - mean) / max(np.dot(u, u), 1e-12))
    if degree == 1:
        return [mean, c1]
    p2 = 1.5 * u**2 - 0.5
    c2 = float(np.dot(p2, y - mean - c1 * u) / max(np.dot(p2, p2), 1e-12))
    return [mean, c1, c2]


def _depth_bounds(sec: SectionSpec) -> tuple[tuple[float, float], tuple[float, float]]:
    """Safe manufacturing bounds for outer and inner notch depths (mm)."""
    d_outer = 2.0 * sec.radius_outer_mm
    d_inner = 2.0 * sec.radius_inner_mm
    return (0.20 * d_outer, 0.85 * d_outer), (0.15 * d_inner, 0.85 * d_inner)


def initialize_robot_for_curve(
    target_mm: np.ndarray,
    num_sections: int | None = None,
    template_section: SectionSpec | None = None,
    template_sections: Sequence[SectionSpec] | None = None,
    segments_per_section: int | None = None,
    gravity_enabled: bool = False,
) -> RobotSpec:
    """Seeds a multi-section CPPR robot whose arc length, rolls, and actuations match ``target_mm``."""
    if template_sections is not None:
        templates = list(template_sections)
        if not templates:
            raise ValueError("template_sections cannot be empty")
        if num_sections is None:
            num_sections = len(templates)
        elif len(templates) != num_sections:
            raise ValueError(
                f"template_sections length ({len(templates)}) != num_sections ({num_sections})"
            )
    else:
        num_sections = 2 if num_sections is None else int(num_sections)
        templates = [template_section or SectionSpec()] * num_sections

    analysis = analyze_curve(target_mm, num_sections=num_sections)

    sections: list[SectionSpec] = []
    q_init: list[float] = []

    for i in range(num_sections):
        base_sec = templates[i]
        y_outer, y_inner = cppr_core.pcc_neutral_axes(
            base_sec.radius_outer_mm,
            base_sec.radius_inner_mm,
            base_sec.wall_outer_mm,
            base_sec.wall_inner_mm,
            base_sec.notch_depth_outer_mm,
            base_sec.notch_depth_inner_mm,
        )
        sec_len = analysis.section_lengths_mm[i]
        pitch_target = base_sec.notch_length_mm + base_sec.uncut_length_mm
        segs = segments_per_section or max(4, min(16, round(sec_len / max(pitch_target, 1.0))))
        pitch = sec_len / segs
        ratio = base_sec.notch_length_mm / max(pitch_target, 1e-6)
        notch_len = float(np.clip(pitch * ratio, 0.5, 45.0))
        uncut_len = float(np.clip(pitch - notch_len, 0.5, 45.0))

        sec = SectionSpec(
            radius_outer_mm=base_sec.radius_outer_mm,
            radius_inner_mm=base_sec.radius_inner_mm,
            wall_outer_mm=base_sec.wall_outer_mm,
            wall_inner_mm=base_sec.wall_inner_mm,
            notch_depth_outer_mm=base_sec.notch_depth_outer_mm,
            notch_depth_inner_mm=base_sec.notch_depth_inner_mm,
            notch_length_mm=notch_len,
            uncut_length_mm=uncut_len,
            segments=segs,
            end_effector_mm=base_sec.end_effector_mm if i == num_sections - 1 else 0.0,
            material=base_sec.material,
            inner_material=base_sec.inner_material,
            cut_type=base_sec.cut_type,
        )
        sections.append(sec)
        q_est = float(np.clip(analysis.suggested_bend_angles_rad[i] * (y_outer + y_inner), -18.0, 18.0))
        q_init.append(q_est)

    rolls = [float(r) for r in analysis.suggested_rolls_deg]
    return RobotSpec(
        sections=sections,
        rolls_deg=rolls,
        q_mm=q_init,
        push_pull_mm=[-q for q in q_init],
        base_pose=BasePoseSpec(),
        gravity_enabled=gravity_enabled,
    )


def optimize_pcc(
    robot: RobotSpec,
    target_mm: np.ndarray,
    *,
    optimize_rolls: bool = True,
    optimize_lengths: bool = True,
    optimize_depths: bool = True,
    optimize_base: bool = False,
    n_sample_points: int = 60,
    tip_weight: float = 1.5,
    max_nfev: int = 250,
) -> OptimizationResult:
    """Stage 1: Fast PCC multi-section optimization over actuations, rolls, lengths, and depths."""
    target_resampled, _, _ = resample_arclength(target_mm, n_samples=n_sample_points)
    work = robot.clone()
    n_sec = len(work.sections)

    x0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []

    # 1. Actuations q_mm
    for i in range(n_sec):
        max_q = min(19.5, 0.85 * work.sections[i].notched_span_mm)
        x0.append(float(np.clip(work.q_mm[i], -max_q, max_q)))
        lb.append(-max_q)
        ub.append(max_q)

    # 2. Roll angles
    if optimize_rolls:
        for i in range(n_sec):
            x0.append(float(np.clip(work.rolls_deg[i], -180.0, 180.0)))
            lb.append(-180.0)
            ub.append(180.0)

    # 3. Section pitch scale (adjusts notch_length & uncut_length proportionally)
    if optimize_lengths:
        for i in range(n_sec):
            x0.append(1.0)
            lb.append(0.5)
            ub.append(1.8)

    # 4. Uniform outer & inner notch depths
    if optimize_depths:
        for sec in work.sections:
            (lo_o, hi_o), (lo_i, hi_i) = _depth_bounds(sec)
            x0.append(float(np.clip(sec.notch_depth_outer_mm, lo_o, hi_o)))
            lb.append(lo_o)
            ub.append(hi_o)
            x0.append(float(np.clip(sec.notch_depth_inner_mm, lo_i, hi_i)))
            lb.append(lo_i)
            ub.append(hi_i)

    # 5. Optional base pose
    if optimize_base:
        bp = work.base_pose
        for val, lo_b, hi_b in [
            (bp.x, -100.0, 100.0),
            (bp.y, -100.0, 100.0),
            (bp.z, -100.0, 100.0),
            (bp.roll_deg, -180.0, 180.0),
            (bp.pitch_deg, -180.0, 180.0),
            (bp.yaw_deg, -180.0, 180.0),
        ]:
            x0.append(float(np.clip(val, lo_b, hi_b)))
            lb.append(lo_b)
            ub.append(hi_b)

    orig_notch = [s.notch_length_mm for s in work.sections]
    orig_uncut = [s.uncut_length_mm for s in work.sections]
    history: list[float] = []

    def unpack(x: np.ndarray) -> RobotSpec:
        cand = work.clone()
        k = 0
        for i in range(n_sec):
            cand.q_mm[i] = float(x[k])
            k += 1
        if optimize_rolls:
            for i in range(n_sec):
                cand.rolls_deg[i] = float(x[k])
                k += 1
        if optimize_lengths:
            for i in range(n_sec):
                scale = float(x[k])
                k += 1
                cand.sections[i].notch_length_mm = float(np.clip(orig_notch[i] * scale, 0.5, 45.0))
                cand.sections[i].uncut_length_mm = float(np.clip(orig_uncut[i] * scale, 0.5, 45.0))
        if optimize_depths:
            for i in range(n_sec):
                cand.sections[i].notch_depth_outer_mm = float(x[k])
                cand.sections[i].notch_depth_inner_mm = float(x[k + 1])
                cand.sections[i].notch_depths_outer_mm = None
                cand.sections[i].notch_depths_inner_mm = None
                k += 2
        if optimize_base:
            cand.base_pose = BasePoseSpec(
                x=float(x[k]),
                y=float(x[k + 1]),
                z=float(x[k + 2]),
                roll_deg=float(x[k + 3]),
                pitch_deg=float(x[k + 4]),
                yaw_deg=float(x[k + 5]),
            )
        return cand

    def residual(x: np.ndarray) -> np.ndarray:
        cand = unpack(x)
        res = evaluate_pcc(cand)
        pts, _, _ = resample_arclength(res.centerline, n_samples=n_sample_points)
        diff = (pts - target_resampled).ravel()
        tip_diff = tip_weight * (res.tip - target_resampled[-1])
        rms = float(np.sqrt(np.mean(np.sum((pts - target_resampled) ** 2, axis=1))))
        history.append(rms)
        return np.concatenate([diff, tip_diff])

    opt = least_squares(
        residual,
        x0=np.asarray(x0, dtype=float),
        bounds=(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
        method="trf",
        diff_step=1e-3,
        x_scale="jac",
        ftol=1e-6,
        xtol=1e-6,
        max_nfev=max_nfev,
    )

    best = unpack(opt.x)
    # Transfer PCC q -> Cosserat push_pull (opposite sign convention).
    best.push_pull_mm = [-float(q) for q in best.q_mm]
    solve = evaluate_pcc(best)
    metrics = compute_curve_metrics(solve.centerline, target_mm)
    return OptimizationResult(
        stage="pcc",
        robot=best,
        solve=solve,
        metrics=metrics,
        nfev=int(opt.nfev),
        history_rms_mm=history,
    )


def optimize_cosserat(
    robot: RobotSpec,
    target_mm: np.ndarray,
    *,
    profile_degree: int = 1,
    optimize_rolls: bool = True,
    optimize_depths: bool = True,
    optimize_base: bool = False,
    n_sample_points: int = 60,
    samples_per_notch: int = 3,
    curvature_modes: int = 3,
    torsion_modes: int = 2,
    planar: bool = False,
    centroid_scale: float = 1.0,
    tip_weight: float = 1.5,
    depth_reg: float = 0.1,
    max_nfev: int = 35,
    max_push_pull_fraction: float = 0.5,
    verbose: bool = True,
) -> OptimizationResult:
    """Stage 2: 3D Cosserat rod refinement with optional tapered per-notch depth profiles."""
    if profile_degree < 0 or profile_degree > 2:
        raise ValueError("profile_degree must be 0 (uniform), 1 (linear), or 2 (quadratic)")

    target_resampled, _, _ = resample_arclength(target_mm, n_samples=n_sample_points)
    work = robot.clone()
    n_sec = len(work.sections)

    session = cppr_core.CosseratSession(
        samples_per_notch=samples_per_notch,
        curvature_modes=curvature_modes,
        torsion_modes=torsion_modes,
        planar=planar,
        centroid_scale=centroid_scale,
        max_iterations=80,
        residual_tolerance=1e-6,
        max_push_pull_fraction=max_push_pull_fraction,
    )

    x0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []

    # 1. Push/pull actuations (mm)
    for i, sec in enumerate(work.sections):
        max_pp = max(1.0, 0.9 * max_push_pull_fraction * sec.notched_span_mm)
        x0.append(float(np.clip(work.push_pull_mm[i], -max_pp, max_pp)))
        lb.append(-max_pp)
        ub.append(max_pp)

    # 2. Roll angles (deg)
    if optimize_rolls:
        for i in range(n_sec):
            x0.append(float(np.clip(work.rolls_deg[i], -180.0, 180.0)))
            lb.append(-180.0)
            ub.append(180.0)

    # 3. Smooth per-notch depth profile coefficients (outer & inner)
    if optimize_depths:
        for sec in work.sections:
            (lo_o, hi_o), (lo_i, hi_i) = _depth_bounds(sec)
            c_o = coeffs_from_depths(sec.effective_outer_depths(), profile_degree)
            c_i = coeffs_from_depths(sec.effective_inner_depths(), profile_degree)
            half_o = 0.5 * (hi_o - lo_o)
            half_i = 0.5 * (hi_i - lo_i)

            x0.append(float(np.clip(c_o[0], lo_o, hi_o)))
            lb.append(lo_o)
            ub.append(hi_o)
            for c in c_o[1:]:
                x0.append(float(np.clip(c, -half_o, half_o)))
                lb.append(-half_o)
                ub.append(half_o)

            x0.append(float(np.clip(c_i[0], lo_i, hi_i)))
            lb.append(lo_i)
            ub.append(hi_i)
            for c in c_i[1:]:
                x0.append(float(np.clip(c, -half_i, half_i)))
                lb.append(-half_i)
                ub.append(half_i)

    # 4. Optional base pose
    if optimize_base:
        bp = work.base_pose
        for val, lo_b, hi_b in [
            (bp.x, -100.0, 100.0),
            (bp.y, -100.0, 100.0),
            (bp.z, -100.0, 100.0),
            (bp.roll_deg, -180.0, 180.0),
            (bp.pitch_deg, -180.0, 180.0),
            (bp.yaw_deg, -180.0, 180.0),
        ]:
            x0.append(float(np.clip(val, lo_b, hi_b)))
            lb.append(lo_b)
            ub.append(hi_b)

    history: list[float] = []
    n_coeffs = profile_degree + 1

    def unpack(x: np.ndarray) -> RobotSpec:
        cand = work.clone()
        k = 0
        for i in range(n_sec):
            cand.push_pull_mm[i] = float(x[k])
            k += 1
        if optimize_rolls:
            for i in range(n_sec):
                cand.rolls_deg[i] = float(x[k])
                k += 1
        if optimize_depths:
            for sec in cand.sections:
                (lo_o, hi_o), (lo_i, hi_i) = _depth_bounds(sec)
                c_o = x[k : k + n_coeffs]
                k += n_coeffs
                c_i = x[k : k + n_coeffs]
                k += n_coeffs
                d_o = depths_from_coeffs(sec.segments, c_o, lo_o, hi_o)
                d_i = depths_from_coeffs(sec.segments, c_i, lo_i, hi_i)
                sec.notch_depths_outer_mm = d_o
                sec.notch_depths_inner_mm = d_i
                sec.notch_depth_outer_mm = float(np.mean(d_o))
                sec.notch_depth_inner_mm = float(np.mean(d_i))
        if optimize_base:
            cand.base_pose = BasePoseSpec(
                x=float(x[k]),
                y=float(x[k + 1]),
                z=float(x[k + 2]),
                roll_deg=float(x[k + 3]),
                pitch_deg=float(x[k + 4]),
                yaw_deg=float(x[k + 5]),
            )
        return cand

    eval_counter = 0

    def residual(x: np.ndarray) -> np.ndarray:
        nonlocal eval_counter
        eval_counter += 1
        cand = unpack(x)
        res = evaluate_cosserat(cand, session=session)
        pts, _, _ = resample_arclength(res.centerline, n_samples=n_sample_points)
        diff = (pts - target_resampled).ravel()
        tip_diff = tip_weight * (res.tip - target_resampled[-1])
        rms = float(np.sqrt(np.mean(np.sum((pts - target_resampled) ** 2, axis=1))))
        history.append(rms)

        reg_terms: list[float] = []
        if optimize_depths and depth_reg > 0.0:
            for sec in cand.sections:
                d_o = np.asarray(sec.effective_outer_depths())
                d_i = np.asarray(sec.effective_inner_depths())
                if len(d_o) > 1:
                    reg_terms.extend((depth_reg * np.diff(d_o)).tolist())
                    reg_terms.extend((depth_reg * np.diff(d_i)).tolist())

        conv_penalty = 0.0 if res.converged else min(50.0, 5.0 + 1e3 * res.residual)
        if verbose and (eval_counter == 1 or eval_counter % 5 == 0):
            print(
                f"  [cosserat eval {eval_counter:2d}] rms={rms:.3f} mm "
                f"tip={np.linalg.norm(res.tip - target_resampled[-1]):.3f} mm "
                f"conv={res.converged} ({res.solve_time_ms:.1f} ms)"
            )
        return np.concatenate([diff, tip_diff, np.asarray(reg_terms, dtype=float), [conv_penalty]])

    opt = least_squares(
        residual,
        x0=np.asarray(x0, dtype=float),
        bounds=(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
        method="trf",
        diff_step=1e-2,
        ftol=1e-4,
        xtol=1e-4,
        max_nfev=max_nfev,
    )

    best = unpack(opt.x)
    # High-fidelity verification solve.
    verify_solve = evaluate_cosserat(
        best,
        samples_per_notch=max(6, samples_per_notch),
        curvature_modes=max(4, curvature_modes),
        torsion_modes=torsion_modes,
        planar=planar,
        centroid_scale=centroid_scale,
        max_iterations=100,
        residual_tolerance=1e-8,
        max_push_pull_fraction=max_push_pull_fraction,
    )
    metrics = compute_curve_metrics(verify_solve.centerline, target_mm)
    return OptimizationResult(
        stage="cosserat",
        robot=best,
        solve=verify_solve,
        metrics=metrics,
        nfev=int(opt.nfev),
        history_rms_mm=history,
    )
