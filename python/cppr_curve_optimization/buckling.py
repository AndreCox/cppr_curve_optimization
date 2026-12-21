"""Backbone buckling check for notched CPPR sections.

Inside a notch only a strip of tube wall is left (the backbone). The push/pull actuation
force runs through the backbones: tension in one tube, compression in the other. A
backbone is a short column between two uncut rings, so it can buckle when the
compressive force approaches its Euler load. Tall notches (short rings) and deep cuts
(thin backbones) both lower that load, which is what keeps the optimizer from trading
rings for notch height without limit.

The cross-section formulas mirror cppr-core's ``CrossSection::notched_with_type``
(Tummers et al. 2025, Appendix B), in millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cppr_curve_optimization.design import RobotSpec
from cppr_curve_optimization.solver import SolveResult


@dataclass(frozen=True)
class NotchSection:
    """Remaining wall of one notched tube (mm, mm², mm⁴).

    The cut is on the ``-Y`` side; ``iz`` is the in-plane bending stiffness term (about
    the centroidal ``Z`` axis) and ``iy`` the out-of-plane one.
    """

    area: float
    centroid_offset: float
    iy: float
    iz: float

    @property
    def i_min(self) -> float:
        return min(self.iy, self.iz)


def _disk_segment(radius: float, alpha: float) -> tuple[float, float, float, float]:
    """Area, centroid y, jy, jz of the part of a disk on the ``Y > alpha`` side."""
    if radius <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    ratio = min(1.0, max(-1.0, alpha / radius))
    phi = 2.0 * np.arccos(ratio)
    area = radius * radius * (phi - np.sin(phi)) / 2.0
    den = 3.0 * (phi - np.sin(phi))
    yc = 4.0 * radius * np.sin(0.5 * phi) ** 3 / den if abs(den) > 1e-15 else 0.0
    psi = 0.5 * np.pi - 0.5 * phi
    psi_y = 6.0 * np.pi - 12.0 * psi - 8.0 * np.sin(2.0 * psi) - np.sin(4.0 * psi)
    psi_z = 2.0 * np.pi - 4.0 * psi + np.sin(4.0 * psi)
    return float(area), float(yc), float(radius**4 / 48.0 * psi_y), float(radius**4 / 16.0 * psi_z)


def notch_section(radius_outer: float, radius_inner: float, depth: float, cut_type: str) -> NotchSection:
    """Section left by a notch of ``depth`` (chord: from the outer surface; radial: half-arc ``g = R θ``)."""
    r = max(0.0, float(radius_outer))
    a = min(max(0.0, float(radius_inner)), r)
    if str(cut_type) == "radial":
        if r <= 1e-12:
            return NotchSection(0.0, 0.0, 0.0, 0.0)
        theta = min(np.pi, max(0.0, float(depth) / r))
        alpha = np.pi - theta
        r2, a2 = r * r, a * a
        if theta <= 0.0:
            i = 0.25 * np.pi * (r2 * r2 - a2 * a2)
            area, my, jy, jz = np.pi * (r2 - a2), 0.0, i, i
        elif theta < np.pi:
            s, s2 = np.sin(theta), np.sin(2.0 * theta)
            area = alpha * (r2 - a2)
            my = (2.0 / 3.0) * s * (r2 * r - a2 * a)
            jy = 0.25 * (alpha + 0.5 * s2) * (r2 * r2 - a2 * a2)
            jz = 0.25 * (alpha - 0.5 * s2) * (r2 * r2 - a2 * a2)
        else:
            return NotchSection(0.0, 0.0, 0.0, 0.0)
        c = my / area if abs(area) > 1e-15 else 0.0
        return NotchSection(float(area), float(c), float(max(0.0, jy)), float(max(0.0, jz - area * c * c)))
    alpha = float(depth) - r
    ao, yo, jyo, jzo = _disk_segment(r, alpha)
    ai, yi, jyi, jzi = _disk_segment(a, alpha)
    area = ao - ai
    c = (yo * ao - yi * ai) / area if abs(area) > 1e-15 else 0.0
    return NotchSection(float(area), float(c), float(max(0.0, jyo - jyi)), float(max(0.0, jzo - jzi - area * c * c)))


@dataclass(frozen=True)
class NotchBuckling:
    """Push/pull force at one notch and the buckling load of each tube's backbone there."""

    force_n: float
    critical_outer_n: float
    critical_inner_n: float

    @property
    def critical_n(self) -> float:
        return min(self.critical_outer_n, self.critical_inner_n)

    def utilization(self, safety_factor: float = 1.0) -> float:
        """``safety_factor * force / critical load`` (> 1 means the backbone may buckle)."""
        return float(safety_factor * self.force_n / max(self.critical_n, 1e-12))


def notch_buckling(robot: RobotSpec, solve: SolveResult) -> list[list[NotchBuckling]]:
    """Per-section, per-notch buckling check for a solved robot.

    The actuation force at each notch is the in-plane bending moment the pair carries
    (``E Iz κ`` of both tubes, curvatures from the solver) divided by the distance between
    the two tubes' neutral axes; it puts one backbone in compression and the other in
    tension. Both backbones are checked, as which one is compressed depends on the sign of
    the push/pull. Each backbone is a fixed-fixed column between two rigid uncut rings:
    ``P_cr = 4 π² E I_min / h²``, with ``h`` the notch height.
    """
    kappas = solve.notch_kappas or []
    out: list[list[NotchBuckling]] = []
    for si, sec in enumerate(robot.sections):
        e_o = sec.material.youngs_modulus_pa * 1e-6  # N/mm²
        e_i = (sec.inner_material or sec.material).youngs_modulus_pa * 1e-6
        r_o, r_i = sec.radius_outer_mm, sec.radius_inner_mm
        bore_o, bore_i = r_o - sec.wall_outer_mm, r_i - sec.wall_inner_mm
        heights = sec.effective_notch_lengths()
        d_o, d_i = sec.effective_outer_depths(), sec.effective_inner_depths()
        sec_kappas = kappas[si] if si < len(kappas) else []
        rows: list[NotchBuckling] = []
        for j in range(int(sec.segments)):
            cs_o = notch_section(r_o, bore_o, d_o[j], sec.cut_type)
            cs_i = notch_section(r_i, bore_i, d_i[j], sec.cut_type)
            k_o, k_i = sec_kappas[j] if j < len(sec_kappas) else (0.0, 0.0)
            moment = abs(e_o * cs_o.iz * k_o * 1e-3 + e_i * cs_i.iz * k_i * 1e-3)  # N·mm
            lever = max(1e-6, abs(cs_o.centroid_offset) + abs(cs_i.centroid_offset))
            h = max(1e-6, heights[j])
            factor = 4.0 * np.pi**2 / (h * h)
            rows.append(
                NotchBuckling(
                    force_n=float(moment / lever),
                    critical_outer_n=float(factor * e_o * cs_o.i_min),
                    critical_inner_n=float(factor * e_i * cs_i.i_min),
                )
            )
        out.append(rows)
    return out


def max_buckling_utilization(robot: RobotSpec, solve: SolveResult, safety_factor: float = 1.0) -> float:
    rows = [n.utilization(safety_factor) for sec in notch_buckling(robot, solve) for n in sec]
    return max(rows) if rows else 0.0


def buckling_penalty(
    robot: RobotSpec,
    solve: SolveResult,
    weight: float,
    safety_factor: float | None,
    n_notches: int,
) -> np.ndarray:
    """``n_notches`` residual terms ``weight * max(0, utilization - 0.97)`` (empty when off)."""
    if not safety_factor or weight <= 0.0:
        return np.zeros(0)
    util = [n.utilization(safety_factor) for sec in notch_buckling(robot, solve) for n in sec]
    util = (util + [0.0] * n_notches)[:n_notches]
    return weight * np.maximum(0.0, np.asarray(util, dtype=float) - 0.97)
