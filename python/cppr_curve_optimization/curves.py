"""Target 3D curve loading, generation, resampling, and differential-geometry analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass
class Curve:
    """A 3D target centerline sampled in millimetres (shape ``(N, 3)``)."""

    points_mm: np.ndarray
    name: str = "target_curve"

    def __post_init__(self) -> None:
        pts = np.asarray(self.points_mm, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
            raise ValueError(f"Expected curve of shape (N>=2, 3), got {pts.shape}")
        self.points_mm = pts

    @property
    def length_mm(self) -> float:
        diffs = np.diff(self.points_mm, axis=0)
        return float(np.linalg.norm(diffs, axis=1).sum())

    @property
    def start_mm(self) -> np.ndarray:
        return self.points_mm[0].copy()

    @property
    def tip_mm(self) -> np.ndarray:
        return self.points_mm[-1].copy()

    def resample(self, n_samples: int = 120) -> "Curve":
        pts, _, _ = resample_arclength(self.points_mm, n_samples=n_samples)
        return Curve(points_mm=pts, name=self.name)


@dataclass
class CurveAnalysis:
    """Differential-geometry summary of a target curve split into ``N`` sections."""

    total_length_mm: float
    arc_length_mm: np.ndarray
    curvature_per_mm: np.ndarray
    section_lengths_mm: list[float]
    suggested_rolls_deg: list[float]
    suggested_bend_angles_rad: list[float]


def resample_arclength(
    points_mm: np.ndarray, n_samples: int = 120
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resamples a 3D polyline uniformly by arc length."""
    pts = np.asarray(points_mm, dtype=float)
    diffs = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate(([True], seg_lengths > 1e-12))
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError("Curve has fewer than 2 distinct points.")
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    total = float(s[-1])
    s_new = np.linspace(0.0, total, n_samples)
    out = np.column_stack([np.interp(s_new, s, pts[:, axis]) for axis in range(3)])
    return out, s_new, total


def _match_xyz_columns(header_tokens: list[str]) -> tuple[int, int, int] | None:
    def find_axis(axis: str) -> int | None:
        for i, tok in enumerate(header_tokens):
            clean = tok.strip().strip("\"'").lower()
            if clean == axis or clean.startswith(f"{axis}_") or clean.startswith(f"{axis} ") or clean.startswith(f"{axis}(") or clean.startswith(f"{axis}[") or clean == f"{axis}mm":
                return i
        return None

    ix, iy, iz = find_axis("x"), find_axis("y"), find_axis("z")
    if ix is not None and iy is not None and iz is not None:
        return ix, iy, iz
    return None


def load_csv_curve(path: str | Path, name: str | None = None) -> Curve:
    """Loads a 3D CSV curve (millimetres), auto-detecting ``x,y,z`` or ``s,x,y,z`` columns."""
    path = Path(path)
    raw_rows: list[list[float]] = []
    col_indices: tuple[int, int, int] | None = None
    checked_header = False

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [p.strip() for p in stripped.replace(";", ",").split(",")]
        if len(parts) < 3:
            parts = stripped.split()
        try:
            vals = [float(p) for p in parts]
            if len(vals) >= 3:
                raw_rows.append(vals)
            checked_header = True
        except ValueError:
            if not checked_header and len(parts) >= 3:
                col_indices = _match_xyz_columns(parts)
            checked_header = True
            continue

    if len(raw_rows) < 2:
        raise ValueError(f"Could not parse >=2 3D points from {path}")

    if col_indices is None:
        n_cols = min(len(r) for r in raw_rows)
        if n_cols >= 4 and all(raw_rows[k][0] >= raw_rows[k - 1][0] - 1e-12 for k in range(1, len(raw_rows))):
            col_indices = (1, 2, 3)
        else:
            col_indices = (0, 1, 2)

    ix, iy, iz = col_indices
    pts = np.asarray([[r[ix], r[iy], r[iz]] for r in raw_rows], dtype=float)
    return Curve(points_mm=pts, name=name or path.stem)


def curve_from_waypoints(
    waypoints_mm: np.ndarray | list[list[float]],
    n_samples: int = 120,
    name: str = "waypoint_curve",
) -> Curve:
    """Builds a smooth arc-length cubic spline through 3D waypoints (mm)."""
    pts = np.asarray(waypoints_mm, dtype=float)
    if len(pts) < 2:
        raise ValueError("Need at least 2 waypoints")
    if len(pts) == 2:
        t = np.linspace(0.0, 1.0, n_samples)[:, None]
        return Curve(points_mm=(1.0 - t) * pts[0] + t * pts[1], name=name)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    bc = "not-a-knot" if len(pts) >= 4 else "natural"
    splines = [CubicSpline(s, pts[:, axis], bc_type=bc) for axis in range(3)]
    s_dense = np.linspace(0.0, s[-1], max(n_samples * 3, 200))
    dense = np.column_stack([sp(s_dense) for sp in splines])
    uniform, _, _ = resample_arclength(dense, n_samples=n_samples)
    return Curve(points_mm=uniform, name=name)


def parametric_curve(
    fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray],
    t_min: float = 0.0,
    t_max: float = 1.0,
    n_samples: int = 120,
    name: str = "parametric_curve",
) -> Curve:
    """Samples a user-provided parametric function ``t -> (x, y, z)`` uniformly by arc length."""
    t_dense = np.linspace(t_min, t_max, max(n_samples * 4, 300))
    res = fn(t_dense)
    if isinstance(res, tuple):
        pts = np.column_stack([np.asarray(c, dtype=float) for c in res])
    else:
        pts = np.asarray(res, dtype=float)
    uniform, _, _ = resample_arclength(pts, n_samples=n_samples)
    return Curve(points_mm=uniform, name=name)


def make_planar_s_curve(
    length_mm: float = 150.0,
    bend_deg_1: float = 42.0,
    bend_deg_2: float = -42.0,
    n_samples: int = 120,
    name: str = "planar_s_curve",
) -> Curve:
    """Generates a smooth planar S-curve in the XZ plane starting at origin along +Z."""
    s = np.linspace(0.0, length_mm, n_samples)
    half = 0.5 * length_mm
    kappa = np.where(
        s <= half,
        np.deg2rad(bend_deg_1) / half,
        np.deg2rad(bend_deg_2) / half,
    )
    # Smooth transition across the inflection point.
    sigma = 0.08 * length_mm
    w = 0.5 * (1.0 + np.tanh((s - half) / sigma))
    kappa = (1.0 - w) * (np.deg2rad(bend_deg_1) / half) + w * (np.deg2rad(bend_deg_2) / half)
    ds = np.gradient(s)
    psi = np.cumsum(kappa * ds)
    psi -= psi[0]
    x = np.cumsum(np.sin(psi) * ds)
    z = np.cumsum(np.cos(psi) * ds)
    x -= x[0]
    z -= z[0]
    pts = np.column_stack([x, np.zeros_like(x), z])
    uniform, _, _ = resample_arclength(pts, n_samples=n_samples)
    return Curve(points_mm=uniform, name=name)


def make_spatial_3d_curve(
    length_mm: float = 150.0,
    n_samples: int = 120,
    name: str = "spatial_3d_curve",
) -> Curve:
    """Generates a smooth 2-bend 3D target curve starting at origin along +Z."""
    s = np.linspace(0.0, length_mm, 400)
    ds = s[1] - s[0]
    # Section 1 bends ~45 deg in the XZ plane; section 2 rolls ~75 deg and bends ~50 deg.
    k1 = np.deg2rad(45.0) / (0.5 * length_mm)
    k2 = np.deg2rad(50.0) / (0.5 * length_mm)
    roll2 = np.deg2rad(75.0)
    sigma = 0.05 * length_mm
    w = 0.5 * (1.0 + np.tanh((s - 0.5 * length_mm) / sigma))

    pos = np.zeros((len(s), 3))
    frame = np.eye(3)  # columns: x_b, y_b, z_b (tangent)
    for i in range(1, len(s)):
        # Bend in local (x_b cos(phi) + y_b sin(phi)) toward tangent z_b
        wi = w[i]
        kappa_vec = (1.0 - wi) * np.array([k1, 0.0, 0.0]) + wi * np.array(
            [k2 * np.cos(roll2), k2 * np.sin(roll2), 0.0]
        )
        # Rotate frame around local bending axis (-y_b * kx + x_b * ky)
        omega_local = np.array([-kappa_vec[1], kappa_vec[0], 0.0]) * ds
        angle = np.linalg.norm(omega_local)
        if angle > 1e-12:
            axis = omega_local / angle
            K = np.array(
                [
                    [0.0, -axis[2], axis[1]],
                    [axis[2], 0.0, -axis[0]],
                    [-axis[1], axis[0], 0.0],
                ]
            )
            R_step = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
            frame = frame @ R_step
        pos[i] = pos[i - 1] + frame[:, 2] * ds
    uniform, _, _ = resample_arclength(pos, n_samples=n_samples)
    return Curve(points_mm=uniform, name=name)


def align_curve_to_robot_frame(
    points_mm: np.ndarray, *, tangent_window_mm: float = 8.0
) -> tuple[np.ndarray, dict[str, float]]:
    """Computes a ``BasePose`` dict aligning ``+Z`` to the curve's start tangent.

    Returns ``(local_points_mm, base_pose_dict)`` where ``base_pose_dict`` maps
    the robot's default base ``(0, 0, 0)`` / ``+Z`` onto the curve's start
    point and tangent.
    """
    pts = np.asarray(points_mm, dtype=float)
    start = pts[0]
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    if len(pts) > 4 and s[-1] > 1e-6:
        win_idx = max(1, min(len(pts) - 1, int(np.searchsorted(s, min(tangent_window_mm, 0.05 * s[-1])))))
    else:
        win_idx = min(3, len(pts) - 1)
    tangent = pts[win_idx] - start
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-9:
        tangent = pts[-1] - start
        norm = float(np.linalg.norm(tangent))
    t = tangent / max(norm, 1e-9)
    # Rz(yaw) * Ry(pitch) * [0, 0, 1]^T = [cos(yaw)*sin(pitch), sin(yaw)*sin(pitch), cos(pitch)]^T
    pitch = float(np.arccos(np.clip(t[2], -1.0, 1.0)))
    yaw = float(np.arctan2(t[1], t[0])) if np.hypot(t[0], t[1]) > 1e-7 else 0.0

    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    R = Rz @ Ry
    local_pts = (pts - start) @ R
    base_pose = {
        "x": float(start[0]),
        "y": float(start[1]),
        "z": float(start[2]),
        "roll_deg": 0.0,
        "pitch_deg": float(np.rad2deg(pitch)),
        "yaw_deg": float(np.rad2deg(yaw)),
    }
    return local_pts, base_pose


def analyze_curve(points_mm: np.ndarray, num_sections: int = 2) -> CurveAnalysis:
    """Computes arc-length curvature and suggests section lengths and roll angles."""
    pts, s, total = resample_arclength(points_mm, n_samples=max(80, num_sections * 40))
    dp_ds = np.gradient(pts, s, axis=0)
    norms = np.linalg.norm(dp_ds, axis=1, keepdims=True)
    tangents = dp_ds / np.maximum(norms, 1e-9)
    dt_ds = np.gradient(tangents, s, axis=0)
    kappa = np.linalg.norm(dt_ds, axis=1)

    # Split into equal arc-length intervals and estimate each section's dominant bend plane.
    section_lengths: list[float] = []
    suggested_rolls_deg: list[float] = []
    suggested_angles_rad: list[float] = []

    edges = np.linspace(0.0, total, num_sections + 1)
    cumulative_roll = 0.0
    frame_x = np.array([1.0, 0.0, 0.0])
    frame_y = np.array([0.0, 1.0, 0.0])

    for i in range(num_sections):
        s0, s1 = edges[i], edges[i + 1]
        section_lengths.append(float(s1 - s0))
        mask = (s >= s0) & (s <= s1)
        idx = np.where(mask)[0]
        if len(idx) < 3:
            suggested_rolls_deg.append(0.0)
            suggested_angles_rad.append(0.0)
            continue

        t_start = tangents[idx[0]]
        t_end = tangents[idx[-1]]
        bend_angle = float(np.arccos(np.clip(np.dot(t_start, t_end), -1.0, 1.0)))

        # Mean normal vector projected onto the section's entry transverse plane.
        n_mean = np.mean(dt_ds[idx], axis=0)
        # Parallel-transport transverse frame from previous tangent to t_start.
        if i > 0:
            t_prev = tangents[max(0, idx[0] - 1)]
            axis = np.cross(t_prev, t_start)
            ax_norm = np.linalg.norm(axis)
            if ax_norm > 1e-8:
                axis /= ax_norm
                ang = float(np.arccos(np.clip(np.dot(t_prev, t_start), -1.0, 1.0)))
                K = np.array(
                    [
                        [0.0, -axis[2], axis[1]],
                        [axis[2], 0.0, -axis[0]],
                        [-axis[1], axis[0], 0.0],
                    ]
                )
                R_pt = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
                frame_x = R_pt @ frame_x
                frame_y = R_pt @ frame_y

        nx = float(np.dot(n_mean, frame_x))
        ny = float(np.dot(n_mean, frame_y))
        if np.hypot(nx, ny) > 1e-6:
            delta_roll_rad = float(np.arctan2(ny, nx))
            delta_roll_deg = float(np.rad2deg(delta_roll_rad))
            c, sn = np.cos(delta_roll_rad), np.sin(delta_roll_rad)
            new_x = c * frame_x + sn * frame_y
            new_y = -sn * frame_x + c * frame_y
            frame_x, frame_y = new_x, new_y
            cumulative_roll += delta_roll_deg
            suggested_rolls_deg.append(delta_roll_deg)
            suggested_angles_rad.append(bend_angle)
        else:
            suggested_rolls_deg.append(0.0)
            suggested_angles_rad.append(0.0)

    return CurveAnalysis(
        total_length_mm=total,
        arc_length_mm=s,
        curvature_per_mm=kappa,
        section_lengths_mm=section_lengths,
        suggested_rolls_deg=suggested_rolls_deg,
        suggested_bend_angles_rad=suggested_angles_rad,
    )
