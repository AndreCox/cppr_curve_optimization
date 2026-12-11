"""Robot and section design dataclasses with JSON serialization."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class MaterialSpec:
    """Isotropic linear-elastic material properties (SI units)."""

    name: str
    youngs_modulus_pa: float
    poisson_ratio: float
    density_kg_m3: float

    @classmethod
    def pla(cls) -> "MaterialSpec":
        """PLA defaults from Tummers et al. (2025)."""
        return cls(
            name="PLA",
            youngs_modulus_pa=5.39e9,
            poisson_ratio=0.35,
            density_kg_m3=1240.0,
        )

    @classmethod
    def nitinol(cls) -> "MaterialSpec":
        """Superelastic nitinol defaults from Oliver-Butler et al. (2022)."""
        return cls(
            name="Nitinol",
            youngs_modulus_pa=60.0e9,
            poisson_ratio=0.33,
            density_kg_m3=6450.0,
        )

    @classmethod
    def nylon(cls) -> "MaterialSpec":
        return cls(
            name="Nylon",
            youngs_modulus_pa=2.0e9,
            poisson_ratio=0.40,
            density_kg_m3=1150.0,
        )

    def to_core_dict(self) -> dict[str, float]:
        return {
            "youngs_modulus_pa": float(self.youngs_modulus_pa),
            "poisson_ratio": float(self.poisson_ratio),
            "density_kg_m3": float(self.density_kg_m3),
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

    @property
    def pitch_mm(self) -> float:
        return float(self.notch_length_mm + self.uncut_length_mm)

    @property
    def notched_span_mm(self) -> float:
        return float(self.segments * self.pitch_mm)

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

    def to_core_dict(self) -> dict:
        return {
            "radius_outer_mm": float(self.radius_outer_mm),
            "radius_inner_mm": float(self.radius_inner_mm),
            "wall_outer_mm": float(self.wall_outer_mm),
            "wall_inner_mm": float(self.wall_inner_mm),
            "notch_depth_outer_mm": float(self.notch_depth_outer_mm),
            "notch_depth_inner_mm": float(self.notch_depth_inner_mm),
            "notch_length_mm": float(self.notch_length_mm),
            "uncut_length_mm": float(self.uncut_length_mm),
            "segments": int(self.segments),
            "end_effector_mm": float(self.end_effector_mm),
            "notch_depths_outer_mm": (
                [float(v) for v in self.notch_depths_outer_mm]
                if self.notch_depths_outer_mm is not None
                else None
            ),
            "notch_depths_inner_mm": (
                [float(v) for v in self.notch_depths_inner_mm]
                if self.notch_depths_inner_mm is not None
                else None
            ),
            "material": self.material.to_core_dict(),
            "inner_material": (
                self.inner_material.to_core_dict()
                if self.inner_material is not None
                else None
            ),
            "cut_type": str(self.cut_type),
        }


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

    def clone(self) -> "RobotSpec":
        return copy.deepcopy(self)

    @property
    def total_length_mm(self) -> float:
        return sum(sec.total_length_mm for sec in self.sections)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_dict(cls, data: dict) -> "RobotSpec":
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
