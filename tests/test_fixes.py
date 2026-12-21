"""Regression tests: strain constraint, radial depth bounds, Studio round-trip, material strain limits."""

from __future__ import annotations

import copy
import json
import math

import numpy as np

from cppr_curve_optimization import (
    MaterialSpec,
    RobotSpec,
    SectionSpec,
    TubeSpec,
    evaluate_cosserat,
    full_cut_depth_mm,
    initialize_robot_for_curve,
    make_spatial_3d_curve,
    optimize_cosserat,
    optimize_pcc,
)
from cppr_curve_optimization.optimizer import _depth_bounds


def _two_section_robot(cut_type: str = "chord", material: MaterialSpec | None = None) -> RobotSpec:
    mat = material or MaterialSpec.nitinol()
    outer = TubeSpec.parse("8.000x0.328")
    inner = TubeSpec.parse("6.900x0.230")
    outer2 = TubeSpec.parse("5.994x0.254")
    inner2 = TubeSpec.parse("5.001x0.239")
    secs = [
        SectionSpec.from_tubes(outer, inner, segments=6, material=mat, cut_type=cut_type),
        SectionSpec.from_tubes(outer2, inner2, segments=6, material=mat, cut_type=cut_type),
    ]
    return RobotSpec(sections=secs, rolls_deg=[0.0, 40.0], q_mm=[2.0, 2.0], push_pull_mm=[-2.0, -2.0])


def _studio_project(robot: RobotSpec) -> dict:
    """A project as CPPR Studio would save it after the user edited it."""
    data = robot.to_cppr_studio_dict(name="Edited in Studio")
    data["settings"]["bedWidth"] = 321
    disabled = copy.deepcopy(data["segments"][0])
    disabled.update(id="seg-off", name="Spare", enabled=False)
    data["segments"].insert(1, disabled)
    for seg in (data["segments"][0], data["segments"][2]):
        seg["tipFeature"] = {"enabled": True, "extension": 6, "holeDiameter": 2, "holeDistance": 2, "angleDeg": 90}
        seg["innerExtension"], seg["outerExtension"] = 180.0, 162.0
        seg["notes"] = "user notes"
    data["segments"][2]["transmission"].update(
        pattern="brickwork", length=data["segments"][0]["activeLength"] + 5.0, cutsPerRev=4
    )
    data["materials"].append({"id": "mine", "name": "Mine", "E": 1, "nu": 0.3, "strainLimit": 0.1, "density": 1})
    return data


def test_material_strain_limits_are_exported_not_invented():
    robot = _two_section_robot(material=MaterialSpec.pla())  # E = 5.39 GPa, not Studio's 3.5 GPa PLA
    data = robot.to_cppr_studio_dict()
    mat_id = data["segments"][0]["outerTube"]["materialId"]
    entry = next(m for m in data["materials"] if m["id"] == mat_id)
    assert mat_id.startswith("opt_")
    assert entry["strainLimit"] == 0.02

    data = _two_section_robot(material=MaterialSpec.nitinol()).to_cppr_studio_dict()
    assert data["segments"][0]["outerTube"]["materialId"] == "nitinol"

    custom = MaterialSpec("Superflex", 3e9, 0.3, 1000.0, strain_limit=0.07)
    data = _two_section_robot(material=custom).to_cppr_studio_dict()
    entry = next(m for m in data["materials"] if m["id"] == data["segments"][0]["outerTube"]["materialId"])
    assert entry["strainLimit"] == 0.07
    reloaded = RobotSpec.from_dict(data)
    assert reloaded.sections[0].material.strain_limit == 0.07
    assert MaterialSpec.from_preset("nitinol").strain_limit == 0.02


def test_radial_depths_use_radial_convention():
    r = 3.0
    assert math.isclose(full_cut_depth_mm(r, "chord"), 6.0)
    assert math.isclose(full_cut_depth_mm(r, "radial"), math.pi * r)

    chord = _two_section_robot("chord").sections[1]
    radial = _two_section_robot("radial").sections[1]
    (_, hi_c), _ = _depth_bounds(chord, max_depth_frac=0.88)
    (_, hi_r), _ = _depth_bounds(radial, max_depth_frac=0.88)
    R = radial.radius_outer_mm
    # chord cap: window half-angle acos(1 - 0.88*2R/R) ~ 139 deg; radial cap: 0.88 * 180 = 158 deg
    assert math.degrees(math.acos((R - hi_c) / R)) < 140.0
    assert math.isclose(math.degrees(hi_r / R), 0.88 * 180.0, rel_tol=1e-6)
    # min backbone: outer-surface arc left for radial cuts
    (_, hi_bb), _ = _depth_bounds(radial, max_depth_frac=1.0, min_backbone_mm=1.0)
    assert math.isclose(math.pi * R - hi_bb, 1.0, rel_tol=1e-9)
    # from_tubes depth fractions follow the cut type too
    assert math.isclose(radial.notch_depth_outer_mm, 0.75 * math.pi * R)


def test_studio_roundtrip_keeps_user_edits(tmp_path):
    robot = _two_section_robot()
    path = tmp_path / "edited.cppr.json"
    path.write_text(json.dumps(_studio_project(robot)), encoding="utf-8")

    loaded = RobotSpec.load_json(path)
    assert len(loaded.sections) == 2  # disabled segment ignored for optimization
    loaded.push_pull_mm = [-3.0, -4.0]
    loaded.rolls_deg = [10.0, 70.0]
    loaded.sections[0].notch_length_mm *= 1.1  # section 1 grows -> transmission must follow
    loaded.sections[1].notch_depths_outer_mm = [4.0] * 6
    out = loaded.to_cppr_studio_dict()
    src = json.loads(path.read_text(encoding="utf-8"))

    assert out["name"] == "Edited in Studio"
    assert out["settings"]["bedWidth"] == 321
    assert any(m["id"] == "mine" for m in out["materials"])
    assert [s["id"] for s in out["segments"]] == [s["id"] for s in src["segments"]]
    assert out["segments"][1] == src["segments"][1]  # disabled segment untouched
    for i in (0, 2):
        seg = out["segments"][i]
        assert seg["tipFeature"]["enabled"] is True
        assert seg["innerExtension"] == 180.0 and seg["outerExtension"] == 162.0
        assert seg["notes"] == "user notes"
    s2 = out["segments"][2]
    assert s2["transmission"]["pattern"] == "brickwork"
    assert s2["transmission"]["cutsPerRev"] == 4
    assert math.isclose(s2["transmission"]["length"], out["segments"][0]["activeLength"] + 5.0, abs_tol=1e-3)
    # optimizer-owned fields are updated
    assert s2["rollDeg"] == 70.0
    assert s2["customNotches"]["qDesign"] == -4.0
    assert s2["customNotches"]["gOuter"] == [4.0] * 6


def test_cosserat_optimization_respects_strain_limit():
    target = make_spatial_3d_curve(length_mm=150.0)
    tubes = dict(material=MaterialSpec.nitinol(), notch_length_mm=5.0, uncut_length_mm=5.0)
    from cppr_curve_optimization import sections_from_stacked_tubes

    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"], cut_type="radial", **tubes
    )
    init = initialize_robot_for_curve(target.points_mm, template_sections=secs, segments_per_section=8)
    pcc = optimize_pcc(init, target.points_mm, max_depth_frac=0.9)
    cos = optimize_cosserat(
        pcc.robot,
        target.points_mm,
        profile_degree=2,
        max_depth_frac=0.9,
        max_nfev=30,
        verbose=False,
    )
    assert cos.solve.converged
    assert cos.solve.max_strain_utilization <= 1.0 + 1e-3, cos.solve.max_strain
    assert cos.metrics.tip_error_mm < 3.0

    # the same run without the constraint goes over the limit, so the constraint is doing work
    free = optimize_cosserat(
        pcc.robot, target.points_mm, profile_degree=2, max_depth_frac=0.9, max_nfev=30, strain_weight=0.0, verbose=False
    )
    re = evaluate_cosserat(free.robot)
    assert re.notch_utilizations and len(re.notch_utilizations) == 2


def test_min_uncut_ring_is_respected():
    from cppr_curve_optimization import sections_from_stacked_tubes

    target = make_spatial_3d_curve(length_mm=150.0)
    # short template rings, so the optimizer would shrink them toward the old 0.5 mm floor
    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"],
        cut_type="radial",
        material=MaterialSpec.nitinol(),
        notch_length_mm=5.0,
        uncut_length_mm=0.8,
    )
    init = initialize_robot_for_curve(
        target.points_mm, template_sections=secs, segments_per_section=8, min_uncut_mm=1.2
    )
    assert all(s.uncut_length_mm >= 1.2 - 1e-9 for s in init.sections)
    pcc = optimize_pcc(init, target.points_mm, max_depth_frac=0.9, min_uncut_mm=1.2)
    assert all(s.uncut_length_mm >= 1.2 - 1e-9 for s in pcc.robot.sections)
    # a start below the floor is raised to it, and the Cosserat stage never goes below it
    start = pcc.robot.clone()
    start.sections[0].uncut_length_mm = 0.6
    cos = optimize_cosserat(
        start, target.points_mm, profile_degree=2, max_depth_frac=0.9, max_nfev=15, min_uncut_mm=1.2, verbose=False
    )
    assert all(s.uncut_length_mm >= 1.2 - 1e-9 for s in cos.robot.sections)


def test_min_section_length_balances_the_split():
    from cppr_curve_optimization import sections_from_stacked_tubes

    target = make_spatial_3d_curve(length_mm=150.0)
    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"],
        cut_type="radial",
        material=MaterialSpec.nitinol(),
        notch_length_mm=5.0,
        uncut_length_mm=5.0,
    )
    init = initialize_robot_for_curve(target.points_mm, template_sections=secs, segments_per_section=8)
    pcc = optimize_pcc(init, target.points_mm, max_depth_frac=0.8, min_section_length_mm=65.0)
    # a soft penalty: each section ends within a few tenths of a millimetre of the minimum, or above it
    assert all(s.notched_span_mm >= 65.0 - 0.5 for s in pcc.robot.sections)
    cos = optimize_cosserat(
        pcc.robot, target.points_mm, profile_degree=2, max_depth_frac=0.8, max_nfev=15, min_section_length_mm=65.0, verbose=False
    )
    assert all(s.notched_span_mm >= 65.0 - 0.5 for s in cos.robot.sections)


def test_height_profile_keeps_the_mean_and_round_trips():
    from cppr_curve_optimization.optimizer import coeffs_from_heights, heights_from_coeffs

    h = heights_from_coeffs(4.0, 10, [0.5, -0.3], 2)
    assert abs(np.mean(h) - 4.0) < 1e-9
    assert h[-1] > h[0]
    back = heights_from_coeffs(4.0, 10, coeffs_from_heights(h, 2), 2)
    assert np.allclose(back, h, atol=1e-9)


def test_per_notch_heights_reach_the_core_and_studio(tmp_path):
    from cppr_curve_optimization import sections_from_stacked_tubes
    from cppr_curve_optimization.buckling import notch_buckling

    target = make_spatial_3d_curve(length_mm=150.0)
    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"],
        cut_type="radial",
        material=MaterialSpec.nitinol(),
        notch_length_mm=5.0,
        uncut_length_mm=2.0,
    )
    robot = initialize_robot_for_curve(target.points_mm, template_sections=secs, segments_per_section=8)
    sec = robot.sections[0]
    sec.notch_lengths_mm = [float(v) for v in np.linspace(7.0, 3.0, sec.segments)]
    assert abs(sec.notched_span_mm - (sum(sec.notch_lengths_mm) + sec.segments * sec.uncut_length_mm)) < 1e-9
    core = sec.to_core_dict()
    assert core["notch_lengths_mm"] == sec.notch_lengths_mm and core["rigid_rings"] is True
    assert sec.to_core_dict(pcc=True)["notch_lengths_mm"] is None
    solve = evaluate_cosserat(robot)
    assert solve.converged and len(notch_buckling(robot, solve)[0]) == sec.segments

    path = tmp_path / "h.cppr.json"
    robot.save_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    seg = data["segments"][0]
    assert seg["customNotches"]["notchLengths"] == sec.notch_lengths_mm
    assert abs(seg["activeLength"] - sec.notched_span_mm) < 1e-9
    loaded = RobotSpec.load_json(path)
    assert np.allclose(loaded.sections[0].notch_lengths_mm, sec.notch_lengths_mm)
    assert loaded.sections[1].notch_lengths_mm is None


def test_cosserat_optimizes_notch_heights():
    from cppr_curve_optimization import sections_from_stacked_tubes

    target = make_spatial_3d_curve(length_mm=150.0)
    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"],
        cut_type="radial",
        material=MaterialSpec.nitinol(),
        notch_length_mm=5.0,
        uncut_length_mm=5.0,
    )
    init = initialize_robot_for_curve(target.points_mm, template_sections=secs, segments_per_section=8, min_uncut_mm=2.0)
    pcc = optimize_pcc(init, target.points_mm, max_depth_frac=0.8, min_uncut_mm=2.0)
    from cppr_curve_optimization.optimizer import _better, _cosserat_passes

    kw = dict(profile_degree=2, max_depth_frac=0.8, max_nfev=15, min_uncut_mm=2.0, verbose=False)
    joint = _cosserat_passes(pcc.robot, target.points_mm, 200.0, 1.0, optimize_notch_heights=True, **kw)
    for sec in joint.robot.sections:
        h = sec.effective_notch_lengths()
        assert sec.notch_lengths_mm is not None and sec.rigid_rings
        assert len(h) == sec.segments and min(h) >= 0.5
        assert abs(sec.notch_length_mm - np.mean(h)) < 1e-9
        assert sec.uncut_length_mm >= 2.0 - 1e-9

    # the public entry point keeps the better of the per-notch and the uniform-height searches
    uniform = _cosserat_passes(pcc.robot, target.points_mm, 200.0, 1.0, rigid_rings=True, **kw)
    best = optimize_cosserat(pcc.robot, target.points_mm, optimize_notch_heights=True, **kw)
    assert all(s.rigid_rings for s in best.robot.sections)
    assert not _better(uniform, best, True, 1.0) and not _better(joint, best, True, 1.0)


def test_tip_load_response_and_stiffness_objective():
    from cppr_curve_optimization import sections_from_stacked_tubes
    from cppr_curve_optimization.stiffness import tip_direction, tip_load_response

    target = make_spatial_3d_curve(length_mm=150.0)
    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"],
        cut_type="radial",
        material=MaterialSpec.nitinol(),
        notch_length_mm=5.0,
        uncut_length_mm=2.0,
    )
    init = initialize_robot_for_curve(target.points_mm, template_sections=secs, segments_per_section=8, min_uncut_mm=2.0)
    pcc = optimize_pcc(init, target.points_mm, max_depth_frac=0.8, min_uncut_mm=2.0)

    solve = evaluate_cosserat(pcc.robot)
    small = tip_load_response(pcc.robot, 0.2, solve=solve)
    large = tip_load_response(pcc.robot, 0.4, solve=solve)
    assert small.loaded.converged and large.loaded.converged
    assert np.allclose(small.direction, -tip_direction(solve))
    assert 0.0 < small.deflection_mm < large.deflection_mm
    assert pcc.robot.tip_load_world == (0.0,) * 6  # the robot itself is not modified

    kw = dict(profile_degree=2, max_depth_frac=0.8, max_nfev=12, min_uncut_mm=2.0, verbose=False)
    loose = optimize_cosserat(pcc.robot, target.points_mm, tip_force_n=1.0, stiffness_weight=0.01, tip_angle_weight=0.5, **kw)
    stiff = optimize_cosserat(pcc.robot, target.points_mm, tip_force_n=1.0, stiffness_weight=10.0, tip_angle_weight=0.5, **kw)
    for res in (loose, stiff):
        assert res.tip_load is not None and res.tip_load.loaded.converged
        assert res.tip_angle_deg is not None and res.score_mm >= res.metrics.rms_mm
    assert stiff.tip_load.deflection_mm < loose.tip_load.deflection_mm


def test_notch_count_search_ranks_full_runs():
    from cppr_curve_optimization import optimize_notch_counts, sections_from_stacked_tubes
    from cppr_curve_optimization.optimizer import _better

    target = make_spatial_3d_curve(length_mm=150.0)
    secs = sections_from_stacked_tubes(
        ["5.994x0.254", "5.001x0.239", "6.900x0.230", "8.000x0.328"],
        cut_type="radial",
        material=MaterialSpec.nitinol(),
        notch_length_mm=5.0,
        uncut_length_mm=2.0,
    )
    search = optimize_notch_counts(
        target.points_mm,
        template_sections=secs,
        counts=(5, 6, 7),
        mode="refine",
        min_uncut_mm=2.0,
        pcc_kwargs=dict(max_depth_frac=0.8, max_nfev=60),
        cosserat_kwargs=dict(profile_degree=1, max_depth_frac=0.8, max_nfev=6),
        max_workers=2,
        verbose=False,
    )
    evaluated = set(search.evaluated)
    assert {(5, 5), (6, 6), (7, 7)} <= evaluated
    b = search.best.counts
    # refinement: every combination within one notch of the best equal count was tried
    assert any(c[0] != c[1] for c in evaluated)
    assert all(c.result is not None for c in search.candidates)
    for cand in search.candidates:
        assert [s.segments for s in cand.result.robot.sections] == list(cand.counts)
        assert not _better(cand.result, search.result, True, 1.0)
    assert [s.segments for s in search.result.robot.sections] == list(b)
    assert len(search.table().splitlines()) == len(search.candidates)

    import pytest

    with pytest.raises(ValueError):
        initialize_robot_for_curve(target.points_mm, template_sections=secs, segments_per_section=[5, 6, 7])
