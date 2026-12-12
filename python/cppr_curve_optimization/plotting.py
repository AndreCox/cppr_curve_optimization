"""Matplotlib visualizations for curves, PCC/Cosserat fits, notch schedules, and sweeps."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from cppr_curve_optimization.curves import CurveAnalysis
from cppr_curve_optimization.design import RobotSpec
from cppr_curve_optimization.optimizer import OptimizationResult
from cppr_curve_optimization.solver import evaluate_cosserat


def _equal_aspect_3d(ax, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = 0.5 * (mins + maxs)
    span = max(float(np.max(maxs - mins)), 10.0)
    half = 0.55 * span
    ax.set_xlim(centers[0] - half, centers[0] + half)
    ax.set_ylim(centers[1] - half, centers[1] + half)
    ax.set_zlim(centers[2] - half, centers[2] + half)


def plot_target_curve(target_mm: np.ndarray, analysis: CurveAnalysis | None = None):
    """Plots the target 3D curve and, if provided, its curvature profile."""
    ncols = 2 if analysis is not None else 1
    fig = plt.figure(figsize=(6 * ncols, 5))
    ax = fig.add_subplot(1, ncols, 1, projection="3d")
    ax.plot(target_mm[:, 0], target_mm[:, 1], target_mm[:, 2], "k-", lw=2.5, label="Target")
    ax.scatter(*target_mm[0], color="#2ca02c", s=50, label="Base")
    ax.scatter(*target_mm[-1], color="#d62728", s=50, label="Tip")
    _equal_aspect_3d(ax, target_mm)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title("Target 3D Curve")
    ax.legend()

    if analysis is not None:
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(analysis.arc_length_mm, analysis.curvature_per_mm, color="#1f77b4", lw=2)
        s_acc = 0.0
        for length in analysis.section_lengths_mm[:-1]:
            s_acc += length
            ax2.axvline(s_acc, color="#ff7f0e", ls="--", lw=1.2, label="Section boundary")
        ax2.set_xlabel("Arc length s (mm)")
        ax2.set_ylabel("Curvature κ (1/mm)")
        ax2.set_title("Curve Curvature & Section Split")
        ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_fit_comparison(
    target_mm: np.ndarray,
    pcc_result: OptimizationResult | None = None,
    cosserat_result: OptimizationResult | None = None,
    title: str = "CPPR Curve Optimization Results",
):
    """Plots 3D overlay, orthographic projections, and pointwise error along arc length."""
    fig = plt.figure(figsize=(14, 9))
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax_xz = fig.add_subplot(2, 2, 2)
    ax_yz = fig.add_subplot(2, 2, 3)
    ax_err = fig.add_subplot(2, 2, 4)

    all_pts = [target_mm]
    ax3d.plot(target_mm[:, 0], target_mm[:, 1], target_mm[:, 2], "k--", lw=2.2, label="Target")
    ax_xz.plot(target_mm[:, 2], target_mm[:, 0], "k--", lw=2.2, label="Target")
    ax_yz.plot(target_mm[:, 2], target_mm[:, 1], "k--", lw=2.2, label="Target")

    if pcc_result is not None:
        pts = pcc_result.solve.centerline
        all_pts.append(pts)
        lbl = f"PCC (RMS {pcc_result.metrics.rms_mm:.2f} mm)"
        ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#1f77b4", lw=2.0, label=lbl)
        ax_xz.plot(pts[:, 2], pts[:, 0], color="#1f77b4", lw=2.0, label=lbl)
        ax_yz.plot(pts[:, 2], pts[:, 1], color="#1f77b4", lw=2.0, label=lbl)
        ax_err.plot(
            pcc_result.metrics.s_norm,
            pcc_result.metrics.pointwise_mm,
            color="#1f77b4",
            lw=2.0,
            label=f"PCC (max {pcc_result.metrics.max_mm:.2f} mm)",
        )

    if cosserat_result is not None:
        pts = cosserat_result.solve.centerline
        all_pts.append(pts)
        lbl = f"Cosserat 3D (RMS {cosserat_result.metrics.rms_mm:.2f} mm)"
        ax3d.plot(pts[:, 0], pts[:, 1], pts[:, 2], color="#d62728", lw=2.2, label=lbl)
        ax_xz.plot(pts[:, 2], pts[:, 0], color="#d62728", lw=2.2, label=lbl)
        ax_yz.plot(pts[:, 2], pts[:, 1], color="#d62728", lw=2.2, label=lbl)
        ax_err.plot(
            cosserat_result.metrics.s_norm,
            cosserat_result.metrics.pointwise_mm,
            color="#d62728",
            lw=2.2,
            label=f"Cosserat 3D (max {cosserat_result.metrics.max_mm:.2f} mm)",
        )

    _equal_aspect_3d(ax3d, np.vstack(all_pts))
    ax3d.set_xlabel("X (mm)")
    ax3d.set_ylabel("Y (mm)")
    ax3d.set_zlabel("Z (mm)")
    ax3d.set_title("3D Centerline Overlay")
    ax3d.legend(fontsize=8)

    ax_xz.set_xlabel("Z (mm)")
    ax_xz.set_ylabel("X (mm)")
    ax_xz.set_title("XZ Projection")
    ax_xz.axis("equal")
    ax_xz.grid(True, alpha=0.3)

    ax_yz.set_xlabel("Z (mm)")
    ax_yz.set_ylabel("Y (mm)")
    ax_yz.set_title("YZ Projection")
    ax_yz.axis("equal")
    ax_yz.grid(True, alpha=0.3)

    ax_err.set_xlabel("Normalized arc length s / L")
    ax_err.set_ylabel("Position error (mm)")
    ax_err.set_title("Pointwise Fitting Error")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(fontsize=8)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


def plot_notch_profiles(robot: RobotSpec):
    """Plots outer and inner per-notch cut depths for each section."""
    n = len(robot.sections)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4), squeeze=False)
    for i, sec in enumerate(robot.sections):
        ax = axes[0, i]
        idx = np.arange(sec.segments)
        outer = sec.effective_outer_depths()
        inner = sec.effective_inner_depths()
        w = 0.36
        ax.bar(
            idx - w / 2,
            outer,
            width=w,
            color="#1f77b4",
            label=f"Outer Ø{2 * sec.radius_outer_mm:.2f} mm (mm)",
        )
        ax.bar(
            idx + w / 2,
            inner,
            width=w,
            color="#ff7f0e",
            label=f"Inner Ø{2 * sec.radius_inner_mm:.2f} mm (mm)",
        )
        ax.set_xlabel("Notch index (proximal → distal)")
        ax.set_ylabel("Notch depth (mm)")
        ax.set_title(
            f"Section {i} (roll={robot.rolls_deg[i]:.1f}°, Δa={robot.push_pull_mm[i]:.2f} mm)"
        )
        ax.set_xticks(idx)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_actuation_sweep(
    robot: RobotSpec,
    target_mm: np.ndarray,
    fractions: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
):
    """Shows Cosserat actuation sweep from rest (0%) to optimized actuation (100%)."""
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(target_mm[:, 0], target_mm[:, 1], target_mm[:, 2], "k--", lw=2.2, label="Target")

    colors = plt.cm.viridis(np.linspace(0.15, 0.95, len(fractions)))
    all_pts = [target_mm]
    for frac, col in zip(fractions, colors):
        cand = robot.clone()
        cand.push_pull_mm = [frac * v for v in robot.push_pull_mm]
        res = evaluate_cosserat(cand, samples_per_notch=3, curvature_modes=3)
        all_pts.append(res.centerline)
        ax.plot(
            res.centerline[:, 0],
            res.centerline[:, 1],
            res.centerline[:, 2],
            color=col,
            lw=2.0,
            label=f"{int(round(frac * 100))}% actuation",
        )

    _equal_aspect_3d(ax, np.vstack(all_pts))
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title("Cosserat 3D Actuation Sweep")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
