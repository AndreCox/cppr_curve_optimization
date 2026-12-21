"""Robot and section design dataclasses with CPPR Studio JSON serialization."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

# Baseline material entries matching CPPR Studio's library (E in MPa, density in g/cm^3).
_CPPR_STUDIO_DEFAULT_MATERIALS: list[dict[str, Any]] = [
    {
        "id": "nitinol",
        "name": "Nitinol (superelastic)",
        "E": 60000.0,
        "nu": 0.33,
        "strainLimit": 0.02,
        "density": 6.45,
        "color": "#8c9ba8",
        "note": "Laser-cut hypotube. 2 % linear-elastic limit (paper Table I).",
    },
    {
        "id": "stainless304",
        "name": "Stainless 304",
        "E": 193000.0,
        "nu": 0.29,
        "strainLimit": 0.004,
        "density": 8.0,
        "color": "#a7b0b8",
        "note": "0.2 % proof strain scaled for notch stress concentrations.",
    },
    {
        "id": "springsteel",
        "name": "Spring steel (1095)",
        "E": 200000.0,
        "nu": 0.29,
        "strainLimit": 0.006,
        "density": 7.85,
        "color": "#6f7b86",
        "note": "Use a strain limit below yield with a safety factor.",
    },
    {
        "id": "aluminium6061",
        "name": "Aluminium 6061-T6",
        "E": 69000.0,
        "nu": 0.33,
        "strainLimit": 0.004,
        "density": 2.7,
        "color": "#b8c4cc",
        "note": "Low fatigue tolerance at notches.",
    },
    {
        "id": "nylon910",
        "name": "Nylon Alloy 910 (3D print)",
        "E": 1600.0,
        "nu": 0.39,
        "strainLimit": 0.10,
        "density": 1.04,
        "color": "#d9c9a8",
        "note": "Tough, high-strain FDM material used in the paper. Print along the axis.",
    },
    {
        "id": "nylon12",
        "name": "Nylon 12 (SLS/MJF)",
        "E": 1700.0,
        "nu": 0.4,
        "strainLimit": 0.08,
        "density": 1.01,
        "color": "#d8d4c8",
        "note": "Isotropic powder-bed parts; good for functional prototypes.",
    },
    {
        "id": "nylon_cf",
        "name": "Nylon + carbon fibre (markforged)",
        "E": 3000.0,
        "nu": 0.35,
        "strainLimit": 0.02,
        "density": 1.15,
        "color": "#5c5c5c",
        "note": "Stiffer, low strain — useful for larger robots.",
    },
    {
        "id": "petg",
        "name": "PETG (3D print)",
        "E": 2000.0,
        "nu": 0.38,
        "strainLimit": 0.05,
        "density": 1.27,
        "color": "#9ec6d8",
        "note": "Layers must run along the tube axis.",
    },
    {
        "id": "pla",
        "name": "PLA (3D print)",
        "E": 3500.0,
        "nu": 0.35,
        "strainLimit": 0.02,
        "density": 1.24,
        "color": "#c8b6d9",
        "note": "Brittle; only for desk-top demonstrations.",
    },
    {
        "id": "resin_standard",
        "name": "Standard resin (MSLA print)",
        "E": 1500.0,
        "nu": 0.38,
        "strainLimit": 0.015,
        "density": 1.15,
        "color": "#e8e4da",
        "note": "Anycubic-type standard photopolymer. Brittle; shape and fit prototypes only.",
    },
    {
        "id": "resin_anycubic_white",
        "name": "Anycubic Standard Resin V2 (white)",
        "E": 1300.0,
        "nu": 0.38,
        "strainLimit": 0.015,
        "density": 1.15,
        "color": "#f2f0ea",
        "note": "Datasheet: E 1.2-1.4 GPa, tensile 35-45 MPa. Brittle; shape and fit prototypes only.",
    },
    {
        "id": "tpu95",
        "name": "TPU 95A (3D print)",
        "E": 50.0,
        "nu": 0.48,
        "strainLimit": 0.25,
        "density": 1.21,
        "color": "#e7a9b8",
        "note": "Very soft; large deflections invalidate the small-strain assumptions.",
    },
    {
        "id": "peek",
        "name": "PEEK",
        "E": 3600.0,
        "nu": 0.4,
        "strainLimit": 0.04,
        "density": 1.3,
        "color": "#c7a97a",
        "note": "Autoclavable, high-performance polymer.",
    },
    {
        "id": "custom",
        "name": "Custom material",
        "E": 2000.0,
        "nu": 0.35,
        "strainLimit": 0.03,
        "density": 1.2,
        "color": "#7f8fa6",
        "note": "Edit E, Poisson ratio and strain limit in the inspector.",
    },
]


def full_cut_depth_mm(radius_mm: float, cut_type: str) -> float:
    """Notch depth that would cut the tube all the way through, in the convention of ``cut_type``.

    Chord (flat-floor) depth ``g`` is measured across the tube, so a full cut is the OD (``2R``).
    Radial depth ``g`` is the half-window arc length on the outer surface (``g = R * theta``,
    as in cppr-core and CPPR Studio), so a full cut is half the circumference (``pi R``).
    Depth fractions such as ``max_depth_frac`` are fractions of this value.
    """
    r = float(radius_mm)
    return float(np.pi * r) if str(cut_type) == "radial" else 2.0 * r


def _chord_equivalent_depth(radius_mm: float, radial_depth_mm: float) -> float:
    """Chord depth whose flat cut opens the same window as a radial cut of arc depth ``g``."""
    r = float(radius_mm)
    theta = min(np.pi, max(0.0, float(radial_depth_mm) / max(r, 1e-9)))
    return float(r * (1.0 - np.cos(theta)))


def _rel_close(a: float, b: float, rtol: float = 0.005) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-9)


def _resolve_studio_material(mat: "MaterialSpec", materials: list[dict[str, Any]]) -> str:
    """Reuses a matching CPPR Studio material ID or adds a dedicated entry."""
    e_mpa = float(mat.youngs_modulus_pa) / 1e6
    nu = float(mat.poisson_ratio)
    density = float(mat.density_kg_m3) / 1000.0
    strain_limit = float(mat.strain_limit)
    mat_base = mat.name.strip().lower()

    for entry in materials:
        if not (
            _rel_close(float(entry["E"]), e_mpa)
            and _rel_close(float(entry["nu"]), nu)
            and _rel_close(float(entry["density"]), density)
            and _rel_close(float(entry.get("strainLimit", strain_limit)), strain_limit)
        ):
            continue
        entry_id = str(entry["id"]).lower()
        entry_name = str(entry["name"]).strip().lower()
        if entry_name == mat_base or entry_id == mat_base or entry_name.startswith(mat_base):
            return str(entry["id"])

    slug = re.sub(r"[^a-z0-9]+", "_", mat_base).strip("_") or "material"
    base_id = f"opt_{slug}"
    existing_ids = {str(e["id"]) for e in materials}
    candidate = base_id
    suffix = 2
    while candidate in existing_ids:
        candidate = f"{base_id}_{suffix}"
        suffix += 1

    materials.append(
        {
            "id": candidate,
            "name": str(mat.name),
            "E": e_mpa,
            "nu": nu,
            "strainLimit": strain_limit,
            "density": density,
            "color": "#7f8fa6",
            "note": "Imported from cppr_curve_optimization",
        }
    )
    return candidate


def _section_local_waypoints(
    sec: "SectionSpec",
    push_pull_mm: float,
    n_waypoints: int = 8,
) -> tuple[list[dict[str, float]], float]:
    """Solves one section in its local X-Z frame to generate CPPR Studio waypoints."""
    import cppr_core

    length = max(float(sec.notched_span_mm), 1e-6)
    sec_dict = sec.to_core_dict()
    pts_3d: np.ndarray | None = None

    try:
        raw = cppr_core.solve_cosserat(
            [sec_dict],
            [0.0],
            [float(push_pull_mm)],
            planar=True,
            samples_per_notch=4,
            curvature_modes=4,
            torsion_modes=0,
        )
        if raw.get("converged"):
            pts_3d = np.asarray(raw["centerline"], dtype=float)
    except Exception:
        pts_3d = None

    if pts_3d is None or len(pts_3d) < 2:
        raw_pcc = cppr_core.solve_pcc([sec.to_core_dict(pcc=True)], [0.0], [-float(push_pull_mm)])
        pts_3d = np.asarray(raw_pcc["centerline"], dtype=float)

    xz = pts_3d[:, [0, 2]]
    diffs = np.diff(xz, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    s_cum = np.concatenate(([0.0], np.cumsum(ds)))
    total_s = float(s_cum[-1])
    if total_s < 1e-6:
        wps = [{"x": 0.0, "z": float(i / max(1, n_waypoints - 1))} for i in range(n_waypoints)]
        return wps, 1e-4

    s_targets = np.linspace(0.0, total_s, n_waypoints)
    wx = np.interp(s_targets, s_cum, xz[:, 0]) / length
    wz = np.interp(s_targets, s_cum, xz[:, 1]) / length
    waypoints = [{"x": float(x), "z": float(z)} for x, z in zip(wx, wz)]

    valid = ds > 1e-6
    if np.any(valid):
        psi = np.unwrap(np.arctan2(diffs[valid, 0], diffs[valid, 1]))
        if len(psi) >= 2:
            ds_mid = 0.5 * (ds[valid][:-1] + ds[valid][1:])
            kappa_est = np.abs(np.diff(psi)) / np.maximum(ds_mid, 1e-6)
            kappa_max = float(np.clip(np.max(kappa_est), 1e-4, 0.25))
        else:
            kappa_max = 1e-4
    else:
        kappa_max = 1e-4

    return waypoints, kappa_max


@dataclass
class MaterialSpec:
    """Isotropic linear-elastic material properties (SI units)."""

    name: str
    youngs_modulus_pa: float
    poisson_ratio: float
    density_kg_m3: float
    #: Maximum usable bending strain (fraction, 0.02 = 2 %), as in CPPR Studio's material library.
    strain_limit: float = 0.02

    @classmethod
    def pla(cls) -> "MaterialSpec":
        """PLA defaults from Tummers et al. (2025)."""
        return cls(
            name="PLA",
            youngs_modulus_pa=5.39e9,
            poisson_ratio=0.35,
            density_kg_m3=1240.0,
            strain_limit=0.02,
        )

    @classmethod
    def standard_resin(cls) -> "MaterialSpec":
        """Standard MSLA photopolymer (Anycubic-type): E 1.2-1.8 GPa, tensile strength 36-52 MPa.

        The 1.5 % limit is about half the breaking strain: standard resin is brittle and
        notch-sensitive, so it suits shape and fit prototypes rather than repeated flexing.
        """
        return cls(
            name="Standard resin (MSLA print)",
            youngs_modulus_pa=1.5e9,
            poisson_ratio=0.38,
            density_kg_m3=1150.0,
            strain_limit=0.015,
        )

    @classmethod
    def anycubic_standard_white(cls) -> "MaterialSpec":
        """Anycubic Standard Resin V2, white, from its datasheet: E 1.2-1.4 GPa (1.3 used), tensile
        strength 35-45 MPa. Same 1.5 % limit as :meth:`standard_resin` (about half the elastic limit;
        the 25-30 % elongation at break is a single smooth-bar pull, not repeated notched bending).
        Poisson ratio and density are typical photopolymer values (not on the datasheet).
        """
        return cls(
            name="Anycubic Standard Resin V2 (white)",
            youngs_modulus_pa=1.3e9,
            poisson_ratio=0.38,
            density_kg_m3=1150.0,
            strain_limit=0.015,
        )

    @classmethod
    def nitinol(cls) -> "MaterialSpec":
        """Superelastic nitinol defaults from Oliver-Butler et al. (2022) (2 % linear-elastic limit)."""
        return cls(
            name="Nitinol",
            youngs_modulus_pa=60.0e9,
            poisson_ratio=0.33,
            density_kg_m3=6450.0,
            strain_limit=0.02,
        )

    @classmethod
    def nylon(cls) -> "MaterialSpec":
        return cls(
            name="Nylon",
            youngs_modulus_pa=2.0e9,
            poisson_ratio=0.40,
            density_kg_m3=1150.0,
            strain_limit=0.05,
        )

    @classmethod
    def from_preset(cls, preset_id: str, name: str | None = None) -> "MaterialSpec":
        """Material from ``cppr_core.material_presets()`` (CPPR Studio's library ids, e.g. ``'nitinol'``)."""
        import cppr_core

        presets = cppr_core.material_presets()
        if preset_id not in presets:
            raise ValueError(f"Unknown material preset {preset_id!r}; choose from {sorted(presets)}")
        p = presets[preset_id]
        return cls(
            name=name or preset_id,
            youngs_modulus_pa=float(p["youngs_modulus_pa"]),
            poisson_ratio=float(p["poisson_ratio"]),
            density_kg_m3=float(p["density_kg_m3"]),
            strain_limit=float(p["strain_limit"]),
        )

    def to_core_dict(self) -> dict[str, float]:
        return {
            "youngs_modulus_pa": float(self.youngs_modulus_pa),
            "poisson_ratio": float(self.poisson_ratio),
            "density_kg_m3": float(self.density_kg_m3),
            "strain_limit": float(self.strain_limit),
        }


@dataclass
class BasePoseSpec:
    """6-DOF base pose in millimetres and degrees."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0

    def to_core_dict(self) -> dict[str, float]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "roll_deg": float(self.roll_deg),
            "pitch_deg": float(self.pitch_deg),
            "yaw_deg": float(self.yaw_deg),
        }


@dataclass
class TubeSpec:
    """Concentric tube dimensions (OD x Wall x ID in millimetres)."""

    od_mm: float
    wall_mm: float
    id_mm: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        self.od_mm = float(self.od_mm)
        self.wall_mm = float(self.wall_mm)
        if self.od_mm <= 0.0:
            raise ValueError(f"Tube OD must be positive, got {self.od_mm}")
        if self.wall_mm <= 0.0:
            raise ValueError(f"Tube wall thickness must be positive, got {self.wall_mm}")
        expected_id = self.od_mm - 2.0 * self.wall_mm
        if expected_id <= 0.0:
            raise ValueError(
                f"Tube wall ({self.wall_mm} mm) leaves non-positive ID ({expected_id:.4f} mm)"
            )
        if self.id_mm is None:
            self.id_mm = expected_id
        else:
            self.id_mm = float(self.id_mm)
            if abs(self.id_mm - expected_id) > 0.02:
                raise ValueError(
                    f"Inconsistent tube dimensions: OD={self.od_mm} - 2*wall={expected_id:.4f}, "
                    f"but id_mm={self.id_mm}"
                )

    @property
    def radius_mm(self) -> float:
        return 0.5 * self.od_mm

    @classmethod
    def parse(cls, spec: str, *, name: str = "") -> "TubeSpec":
        """Parses ``'ODxWallxID'`` (or ``'ODxWall'``) in millimetres."""
        parts = [p.strip() for p in spec.lower().split("x") if p.strip()]
        if len(parts) == 2:
            return cls(od_mm=float(parts[0]), wall_mm=float(parts[1]), name=name)
        if len(parts) == 3:
            return cls(
                od_mm=float(parts[0]),
                wall_mm=float(parts[1]),
                id_mm=float(parts[2]),
                name=name,
            )
        raise ValueError(f"Expected 'ODxWallxID' or 'ODxWall', got {spec!r}")


@dataclass
class SectionSpec:
    """One notched two-tube CPPR section (lengths in millimetres)."""

    radius_outer_mm: float = 3.0
    radius_inner_mm: float = 1.5
    wall_outer_mm: float = 1.0
    wall_inner_mm: float = 1.0
    notch_depth_outer_mm: float = 4.2
    notch_depth_inner_mm: float = 2.0
    notch_length_mm: float = 5.0
    uncut_length_mm: float = 5.0
    segments: int = 8
    end_effector_mm: float = 0.0
    notch_depths_outer_mm: list[float] | None = None
    notch_depths_inner_mm: list[float] | None = None
    material: MaterialSpec = field(default_factory=MaterialSpec.pla)
    inner_material: MaterialSpec | None = None
    cut_type: str = "chord"
    #: Optional per-notch heights h_j (mm), base to tip; ``notch_length_mm`` is then their mean.
    notch_lengths_mm: list[float] | None = None
    #: Model each notch + ring cell as springs in series (the ring as full tube) in the
    #: Cosserat model, instead of smearing the notched section over the whole cell.
    #: Needed for per-notch heights to mean anything; always on when they are set.
    rigid_rings: bool = False

    @classmethod
    def from_tubes(
        cls,
        outer: TubeSpec,
        inner: TubeSpec,
        *,
        notch_depth_frac_outer: float = 0.75,
        notch_depth_frac_inner: float = 0.70,
        notch_length_mm: float = 5.0,
        uncut_length_mm: float = 5.0,
        segments: int = 8,
        end_effector_mm: float = 0.0,
        material: MaterialSpec | None = None,
        inner_material: MaterialSpec | None = None,
        cut_type: str = "chord",
    ) -> "SectionSpec":
        """Creates a two-tube CPPR section from outer and inner ``TubeSpec`` dimensions.

        ``notch_depth_frac_*`` are fractions of a full cut-through depth for ``cut_type``
        (the OD for chord cuts, half the circumference for radial cuts; see ``full_cut_depth_mm``).
        """
        assert outer.id_mm is not None
        radial_clearance = 0.5 * (outer.id_mm - inner.od_mm)
        if radial_clearance <= 0.0:
            raise ValueError(
                f"Inner tube OD ({inner.od_mm:.3f} mm) does not fit inside outer tube ID "
                f"({outer.id_mm:.3f} mm); radial clearance = {radial_clearance:.4f} mm"
            )
        return cls(
            radius_outer_mm=outer.radius_mm,
            radius_inner_mm=inner.radius_mm,
            wall_outer_mm=outer.wall_mm,
            wall_inner_mm=inner.wall_mm,
            notch_depth_outer_mm=float(notch_depth_frac_outer * full_cut_depth_mm(outer.radius_mm, cut_type)),
            notch_depth_inner_mm=float(notch_depth_frac_inner * full_cut_depth_mm(inner.radius_mm, cut_type)),
            notch_length_mm=float(notch_length_mm),
            uncut_length_mm=float(uncut_length_mm),
            segments=int(segments),
            end_effector_mm=float(end_effector_mm),
            material=material if material is not None else MaterialSpec.pla(),
            inner_material=inner_material,
            cut_type=str(cut_type),
        )

    @property
    def pitch_mm(self) -> float:
        """Mean notch + ring pitch (exact when all notches share one height)."""
        return float(self.notched_span_mm / max(int(self.segments), 1))

    @property
    def notched_span_mm(self) -> float:
        return float(sum(self.effective_notch_lengths()) + self.segments * self.uncut_length_mm)

    def effective_notch_lengths(self) -> list[float]:
        """Per-notch heights h_j (mm), base to tip."""
        if self.notch_lengths_mm is not None and len(self.notch_lengths_mm) == int(self.segments):
            return [float(v) for v in self.notch_lengths_mm]
        return [float(self.notch_length_mm)] * int(self.segments)

    @property
    def total_length_mm(self) -> float:
        return self.notched_span_mm + float(self.end_effector_mm)

    def effective_outer_depths(self) -> list[float]:
        if self.notch_depths_outer_mm is not None:
            return [float(v) for v in self.notch_depths_outer_mm]
        return [float(self.notch_depth_outer_mm)] * self.segments

    def effective_inner_depths(self) -> list[float]:
        if self.notch_depths_inner_mm is not None:
            return [float(v) for v in self.notch_depths_inner_mm]
        return [float(self.notch_depth_inner_mm)] * self.segments

    def to_core_dict(self, *, pcc: bool = False) -> dict:
        """Section dict for cppr-core.

        Per-notch depth arrays are always sent: cppr-core clamps the section-wide fallback depth
        to the OD (a chord-cut limit), which would cap radial depths at a ~115 deg window.

        ``pcc=True`` prepares the section for cppr-core's PCC model, which only knows chord cuts
        and one uniform depth: radial depths are replaced by the chord depth that opens the same
        window on the outer surface, ``R (1 - cos(g / R))``. That is an approximation; the
        Cosserat model handles radial sections exactly.
        """
        g_out = self.effective_outer_depths()
        g_in = self.effective_inner_depths()
        cut_type = str(self.cut_type)
        if pcc and cut_type == "radial":
            g_out = [_chord_equivalent_depth(self.radius_outer_mm, g) for g in g_out]
            g_in = [_chord_equivalent_depth(self.radius_inner_mm, g) for g in g_in]
            cut_type = "chord"
        if pcc:
            g_out = [min(g, 2.0 * self.radius_outer_mm * 0.999) for g in g_out]
            g_in = [min(g, 2.0 * self.radius_inner_mm * 0.999) for g in g_in]
        return {
            "radius_outer_mm": float(self.radius_outer_mm),
            "radius_inner_mm": float(self.radius_inner_mm),
            "wall_outer_mm": float(self.wall_outer_mm),
            "wall_inner_mm": float(self.wall_inner_mm),
            "notch_depth_outer_mm": float(np.mean(g_out)),
            "notch_depth_inner_mm": float(np.mean(g_in)),
            "notch_length_mm": float(self.notch_length_mm),
            "uncut_length_mm": float(self.uncut_length_mm),
            "segments": int(self.segments),
            "end_effector_mm": float(self.end_effector_mm),
            "notch_depths_outer_mm": [float(v) for v in g_out],
            "notch_depths_inner_mm": [float(v) for v in g_in],
            # PCC is a constant-curvature arc model: it keeps the mean height.
            "notch_lengths_mm": (
                None if pcc or self.notch_lengths_mm is None else self.effective_notch_lengths()
            ),
            "rigid_rings": bool(not pcc and (self.rigid_rings or self.notch_lengths_mm is not None)),
            "material": self.material.to_core_dict(),
            "inner_material": (
                self.inner_material.to_core_dict()
                if self.inner_material is not None
                else None
            ),
            "cut_type": cut_type,
        }


def sections_from_stacked_tubes(
    tubes: Sequence[TubeSpec | str],
    *,
    sort_outer_to_inner: bool = True,
    **section_kwargs: Any,
) -> list[SectionSpec]:
    """Builds telescoping CPPR section pairs from a stack of concentric tubes.

    When ``sort_outer_to_inner`` is True, tubes are ordered from largest OD (proximal
    section outer tube) to smallest OD (distal section inner tube), validating positive
    radial clearance across every consecutive tube pair.
    """
    parsed = [t if isinstance(t, TubeSpec) else TubeSpec.parse(t) for t in tubes]
    if len(parsed) < 2 or len(parsed) % 2 != 0:
        raise ValueError(
            f"Expected an even number (>= 2) of stacked tubes, got {len(parsed)}"
        )
    ordered = sorted(parsed, key=lambda t: t.od_mm, reverse=True) if sort_outer_to_inner else parsed
    for k in range(1, len(ordered)):
        outer_id = ordered[k - 1].id_mm
        assert outer_id is not None
        radial_clearance = 0.5 * (outer_id - ordered[k].od_mm)
        if radial_clearance <= 0.0:
            raise ValueError(
                f"Tube {k} (OD={ordered[k].od_mm:.3f} mm) interferes with tube {k - 1} "
                f"(ID={outer_id:.3f} mm); radial clearance = {radial_clearance:.4f} mm"
            )
    return [
        SectionSpec.from_tubes(ordered[2 * i], ordered[2 * i + 1], **section_kwargs)
        for i in range(len(ordered) // 2)
    ]


@dataclass
class RobotSpec:
    """Complete multi-section CPPR robot design and actuation state."""

    sections: list[SectionSpec]
    rolls_deg: list[float]
    q_mm: list[float]
    push_pull_mm: list[float]
    base_pose: BasePoseSpec = field(default_factory=BasePoseSpec)
    gravity_enabled: bool = False
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, -9.81)
    tip_load_world: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    #: The CPPR Studio project this robot was loaded from (``load_json``). On export, fields the
    #: optimizer does not own (tip features, extensions, transmissions, names, settings, extra
    #: materials, disabled segments) are carried over from it instead of being reset to defaults.
    studio_source: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def clone(self) -> "RobotSpec":
        return copy.deepcopy(self)

    @property
    def total_length_mm(self) -> float:
        return sum(sec.total_length_mm for sec in self.sections)

    def to_dict(self) -> dict:
        out = asdict(self)
        out.pop("studio_source", None)
        return out

    def _studio_source_segments(self) -> tuple[dict[str, Any], list[int]] | None:
        """The loaded Studio project and the indices of its segments that map onto ``sections``."""
        src = self.studio_source
        if not src or not isinstance(src.get("segments"), list):
            return None
        raw_segs = src["segments"]
        idx = [i for i, s in enumerate(raw_segs) if s.get("enabled", True)] or list(range(len(raw_segs)))
        if len(idx) != len(self.sections):
            return None
        return src, idx

    def to_cppr_studio_dict(
        self,
        *,
        name: str | None = None,
        author: str | None = None,
    ) -> dict[str, Any]:
        """Serializes the robot as a CPPR Studio ``Project`` (version 1) JSON dict.

        If the robot was loaded from a Studio project (``studio_source``), that project is the
        starting point: only the optimizer-owned fields (tubes, cut type, roll, lengths, notch
        schedule, actuation, preview shape) are replaced, and each downstream transmission keeps
        its length beyond the upstream notched span.
        """
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        source = self._studio_source_segments()
        src_project: dict[str, Any] = copy.deepcopy(source[0]) if source else {}
        src_idx = source[1] if source else []
        src_segs: list[dict[str, Any]] = src_project.get("segments", [])
        materials = copy.deepcopy(src_project.get("materials") or _CPPR_STUDIO_DEFAULT_MATERIALS)
        segments: list[dict[str, Any]] = []
        upstream_active_length = 0.0
        src_upstream_active_length = 0.0

        for idx, sec in enumerate(self.sections):
            outer_mat_id = _resolve_studio_material(sec.material, materials)
            inner_mat_id = (
                _resolve_studio_material(sec.inner_material, materials)
                if sec.inner_material is not None
                else outer_mat_id
            )
            push_pull = float(self.push_pull_mm[idx])
            roll_deg = float(self.rolls_deg[idx])
            waypoints, kappa_max = _section_local_waypoints(sec, push_pull)
            active_len = float(sec.notched_span_mm)
            pitch = max(float(sec.pitch_mm), 1e-6)
            beta = min(1.0 - 1e-4, max(1e-4, float(sec.uncut_length_mm) / pitch))
            tx_length = 0.0 if idx == 0 else round(upstream_active_length, 2)
            tx_pattern = "solid" if idx == 0 else "discrete"

            segments.append(
                {
                    "id": f"seg-{idx + 1}",
                    "name": f"Section {idx + 1}",
                    "enabled": True,
                    "rollDeg": roll_deg,
                    "activeLength": active_len,
                    "notches": int(sec.segments),
                    "beta": beta,
                    "outerTube": {
                        "od": 2.0 * float(sec.radius_outer_mm),
                        "wall": float(sec.wall_outer_mm),
                        "materialId": outer_mat_id,
                    },
                    "innerTube": {
                        "od": 2.0 * float(sec.radius_inner_mm),
                        "wall": float(sec.wall_inner_mm),
                        "materialId": inner_mat_id,
                    },
                    "innerExtension": 0.0,
                    "outerExtension": 0.0,
                    "tipFeature": {
                        "enabled": sec.end_effector_mm > 0.0,
                        "extension": (
                            float(sec.end_effector_mm) if sec.end_effector_mm > 0.0 else 6.0
                        ),
                        "holeDiameter": 2.0,
                        "holeDistance": 2.0,
                        "angleDeg": 90.0,
                    },
                    "cutType": str(sec.cut_type),
                    "shape": {
                        "kind": "waypoints",
                        "preset": "constant",
                        "kappaMax": kappa_max,
                        "waypoints": waypoints,
                    },
                    "fitMode": "sequential",
                    "strainLimitOverride": None,
                    "safetyFactor": 1.0,
                    "minBackbone": 0.15,
                    "maxDepthFrac": 0.95,
                    "firstNotchLockout": False,
                    "minClearance": 0.05,
                    "transmission": {
                        "length": tx_length,
                        "coupler": {"enabled": False, "tubes": "both", "length": 14.0},
                        "pattern": tx_pattern,
                        "innerPattern": "same",
                        "cutsPerRev": 6,
                        "kerf": 0.08,
                        "pitch": 0.35,
                        "separationDeg": 15.0,
                        "overlapDeg": 15.0,
                        "levels": 6,
                        "gap": 0.0,
                        "riffleDeg": 68.75,
                        "maxCurvature": 0.02,
                        # Studio sizes it from the upstream sections' peak notch curvature
                        "maxCurvatureAuto": True,
                    },
                    "customNotches": {
                        "gOuter": sec.effective_outer_depths(),
                        "gInner": sec.effective_inner_depths(),
                        "qDesign": push_pull,
                        "notchLength": float(sec.notch_length_mm),
                        "uncutLength": float(sec.uncut_length_mm),
                        **(
                            {"notchLengths": sec.effective_notch_lengths()}
                            if sec.notch_lengths_mm is not None
                            else {}
                        ),
                        "phiOuter": 0.0,
                    },
                    "notes": (
                        f"Cosserat-optimized section ({sec.segments} notches, "
                        f"roll={roll_deg:.2f} deg, push/pull={push_pull:.3f} mm)."
                    ),
                }
            )
            if source:
                generated = segments[-1]
                merged = copy.deepcopy(src_segs[src_idx[idx]])
                for key in ("rollDeg", "activeLength", "notches", "beta", "cutType", "shape", "customNotches"):
                    merged[key] = generated[key]
                for tube in ("outerTube", "innerTube"):
                    merged[tube] = {**merged.get(tube, {}), **generated[tube]}
                tx = merged.get("transmission")
                if isinstance(tx, dict) and idx > 0 and float(tx.get("length", 0.0)) > 0.0:
                    beyond = float(tx["length"]) - src_upstream_active_length
                    tx["length"] = round(upstream_active_length + max(0.0, beyond), 3)
                if not str(merged.get("notes", "")).strip() or str(merged.get("notes", "")).startswith(
                    "Cosserat-optimized section"
                ):
                    merged["notes"] = generated["notes"]
                segments[-1] = merged
                src_upstream_active_length += float(src_segs[src_idx[idx]].get("activeLength", active_len))
            upstream_active_length += active_len

        if source:
            all_segments = copy.deepcopy(src_segs)
            for idx, seg in zip(src_idx, segments):
                all_segments[idx] = seg
        else:
            all_segments = segments

        return {
            **{k: v for k, v in src_project.items() if k not in ("segments", "materials", "cpprOptimization")},
            "version": 1,
            "name": name or src_project.get("name") or "Optimized CPPR Robot",
            "author": author or src_project.get("author") or "cppr_curve_optimization",
            "createdAt": src_project.get("createdAt") or now,
            "updatedAt": now,
            "materials": materials,
            "settings": src_project.get("settings")
            or {
                "showActuationFan": True,
                "colourByStrain": True,
                "strictFabrication": True,
                "bedWidth": 200,
                "bedHeight": 200,
            },
            "segments": all_segments,
            "cpprOptimization": {
                "basePose": self.base_pose.to_core_dict(),
                "qMm": [float(v) for v in self.q_mm],
                "gravityEnabled": bool(self.gravity_enabled),
                "gravityMS2": [float(v) for v in self.gravity_m_s2],
                "tipLoadWorld": [float(v) for v in self.tip_load_world],
                "endEffectorMm": [float(s.end_effector_mm) for s in self.sections],
            },
        }

    def save_json(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        author: str | None = None,
    ) -> Path:
        """Saves the design as a CPPR Studio compatible ``Project`` JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_cppr_studio_dict(name=name, author=author)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def _from_cppr_studio_dict(cls, data: dict) -> "RobotSpec":
        default_mats = {m["id"]: m for m in _CPPR_STUDIO_DEFAULT_MATERIALS}
        all_mats = {**default_mats, **{m["id"]: m for m in data.get("materials", [])}}

        def to_material_spec(mat_id: str) -> MaterialSpec:
            entry = all_mats.get(mat_id) or default_mats["pla"]
            return MaterialSpec(
                name=str(entry.get("name", mat_id)),
                youngs_modulus_pa=float(entry["E"]) * 1e6,
                poisson_ratio=float(entry["nu"]),
                density_kg_m3=float(entry["density"]) * 1000.0,
                strain_limit=float(entry.get("strainLimit", 0.02)),
            )

        raw_segs = data.get("segments", [])
        enabled_segs = [s for s in raw_segs if s.get("enabled", True)]
        segs = enabled_segs if enabled_segs else raw_segs

        opt_meta = data.get("cpprOptimization") or {}
        meta_q = opt_meta.get("qMm")
        meta_ee = opt_meta.get("endEffectorMm")

        sections: list[SectionSpec] = []
        rolls_deg: list[float] = []
        push_pull_mm: list[float] = []
        q_mm: list[float] = []

        for idx, s in enumerate(segs):
            outer_tube = s["outerTube"]
            inner_tube = s["innerTube"]
            outer_mat_id = str(outer_tube["materialId"])
            inner_mat_id = str(inner_tube["materialId"])
            mat_outer = to_material_spec(outer_mat_id)
            mat_inner = None if inner_mat_id == outer_mat_id else to_material_spec(inner_mat_id)

            cn = s.get("customNotches") or {}
            g_outer_raw = cn.get("gOuter")
            g_inner_raw = cn.get("gInner")
            n_seg = int(len(g_outer_raw)) if g_outer_raw else int(s.get("notches", 8))

            active_len = float(s["activeLength"])
            beta = float(s.get("beta", 0.5))
            notch_len = (
                float(cn["notchLength"])
                if cn.get("notchLength") is not None
                else active_len * (1.0 - beta) / max(n_seg, 1)
            )
            uncut_len = (
                float(cn["uncutLength"])
                if cn.get("uncutLength") is not None
                else active_len * beta / max(n_seg, 1)
            )

            h_raw = cn.get("notchLengths")
            notch_lengths = (
                [float(v) for v in h_raw] if isinstance(h_raw, list) and len(h_raw) == n_seg else None
            )
            if notch_lengths:
                notch_len = float(sum(notch_lengths) / len(notch_lengths))

            g_outer = [float(v) for v in g_outer_raw] if g_outer_raw else None
            g_inner = [float(v) for v in g_inner_raw] if g_inner_raw else None
            mean_go = float(sum(g_outer) / len(g_outer)) if g_outer else 0.0
            mean_gi = float(sum(g_inner) / len(g_inner)) if g_inner else 0.0

            if isinstance(meta_ee, list) and idx < len(meta_ee):
                ee_mm = float(meta_ee[idx])
            elif s.get("tipFeature", {}).get("enabled"):
                ee_mm = float(s["tipFeature"].get("extension", 0.0))
            else:
                ee_mm = 0.0

            sections.append(
                SectionSpec(
                    radius_outer_mm=0.5 * float(outer_tube["od"]),
                    radius_inner_mm=0.5 * float(inner_tube["od"]),
                    wall_outer_mm=float(outer_tube["wall"]),
                    wall_inner_mm=float(inner_tube["wall"]),
                    notch_depth_outer_mm=mean_go,
                    notch_depth_inner_mm=mean_gi,
                    notch_length_mm=notch_len,
                    uncut_length_mm=uncut_len,
                    segments=n_seg,
                    end_effector_mm=ee_mm,
                    notch_depths_outer_mm=g_outer,
                    notch_depths_inner_mm=g_inner,
                    material=mat_outer,
                    inner_material=mat_inner,
                    cut_type=str(s.get("cutType", "chord")),
                    notch_lengths_mm=notch_lengths,
                    rigid_rings=notch_lengths is not None,
                )
            )

            pp = float(cn["qDesign"]) if cn.get("qDesign") is not None else 0.0
            push_pull_mm.append(pp)
            q_val = float(meta_q[idx]) if isinstance(meta_q, list) and idx < len(meta_q) else -pp
            q_mm.append(q_val)
            rolls_deg.append(float(s.get("rollDeg", 0.0)))

        base = BasePoseSpec(**(opt_meta.get("basePose") or {}))
        return cls(
            sections=sections,
            rolls_deg=rolls_deg,
            q_mm=q_mm,
            push_pull_mm=push_pull_mm,
            base_pose=base,
            gravity_enabled=bool(opt_meta.get("gravityEnabled", False)),
            gravity_m_s2=tuple(
                float(v) for v in opt_meta.get("gravityMS2", (0.0, 0.0, -9.81))
            ),
            tip_load_world=tuple(
                float(v) for v in opt_meta.get("tipLoadWorld", (0.0,) * 6)
            ),
            studio_source=copy.deepcopy(data),
        )

    @classmethod
    def from_dict(cls, data: dict) -> "RobotSpec":
        if data.get("version") == 1 and "segments" in data:
            return cls._from_cppr_studio_dict(data)

        sections: list[SectionSpec] = []
        for s in data["sections"]:
            mat = MaterialSpec(**s["material"])
            inner_mat = MaterialSpec(**s["inner_material"]) if s.get("inner_material") else None
            sec_data = {k: v for k, v in s.items() if k not in ("material", "inner_material")}
            sections.append(SectionSpec(**sec_data, material=mat, inner_material=inner_mat))
        base = BasePoseSpec(**data.get("base_pose", {}))
        return cls(
            sections=sections,
            rolls_deg=[float(v) for v in data["rolls_deg"]],
            q_mm=[float(v) for v in data["q_mm"]],
            push_pull_mm=[float(v) for v in data["push_pull_mm"]],
            base_pose=base,
            gravity_enabled=bool(data.get("gravity_enabled", False)),
            gravity_m_s2=tuple(float(v) for v in data.get("gravity_m_s2", (0.0, 0.0, -9.81))),
            tip_load_world=tuple(float(v) for v in data.get("tip_load_world", (0.0,) * 6)),
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "RobotSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
