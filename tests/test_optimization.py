"""Tests for cppr-core PyO3 bindings and multi-stage CPPR curve optimization."""

from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

from cppr_curve_optimization import (
    MaterialSpec,
    RobotSpec,
    SectionSpec,
    TubeSpec,
    align_curve_to_robot_frame,
    evaluate_cosserat,
    evaluate_pcc,
    initialize_robot_for_curve,
    load_csv_curve,
    make_planar_s_curve,
    make_spatial_3d_curve,
    optimize_cosserat,
    optimize_pcc,
    sections_from_stacked_tubes,
)


def test_core_pcc_and_cosserat_sign_agreement():
    sec = SectionSpec(
        radius_outer_mm=3.0,
        radius_inner_mm=1.5,
        wall_outer_mm=1.0,
        wall_inner_mm=1.0,
        notch_depth_outer_mm=5.0,
        notch_depth_inner_mm=2.0,
        notch_length_mm=5.0,
        uncut_length_mm=5.0,
        segments=15,
    )
    robot = RobotSpec(
        sections=[sec],
        rolls_deg=[0.0],
        q_mm=[3.0],
        push_pull_mm=[-3.0],
        gravity_enabled=False,
    )
    pcc = evaluate_pcc(robot)
    cos = evaluate_cosserat(robot, samples_per_notch=4, curvature_modes=4)

    assert pcc.converged
    assert cos.converged
    assert pcc.tip[0] > 10.0, f"expected PCC +X tip, got {pcc.tip}"
    assert cos.tip[0] > 10.0, f"expected Cosserat +X tip, got {cos.tip}"


def test_cosserat_per_notch_depths_and_radial_cut():
    sec = SectionSpec(
        radius_outer_mm=3.0,
        radius_inner_mm=1.5,
        wall_outer_mm=1.0,
        wall_inner_mm=1.0,
        notch_depth_outer_mm=4.5,
        notch_depth_inner_mm=2.0,
        notch_depths_outer_mm=[3.5 + 0.15 * i for i in range(10)],
        notch_depths_inner_mm=[1.5 + 0.08 * i for i in range(10)],
        notch_length_mm=5.0,
        uncut_length_mm=5.0,
        segments=10,
        material=MaterialSpec.pla(),
        inner_material=MaterialSpec.nitinol(),
        cut_type="radial",
    )
    robot = RobotSpec(
        sections=[sec],
        rolls_deg=[0.0],
        q_mm=[0.0],
        push_pull_mm=[-2.5],
        gravity_enabled=False,
    )
    res = evaluate_cosserat(robot, samples_per_notch=3)
    assert res.converged
    assert np.all(np.isfinite(res.centerline))
    assert res.tip[0] > 1.0


def test_pcc_stage_fits_planar_s_curve():
    target = make_planar_s_curve(length_mm=140.0, bend_deg_1=35.0, bend_deg_2=-35.0)
    init = initialize_robot_for_curve(
        target.points_mm,
        num_sections=2,
        template_section=SectionSpec(
            radius_outer_mm=3.0,
            radius_inner_mm=1.5,
            wall_outer_mm=1.0,
            wall_inner_mm=1.0,
            notch_depth_outer_mm=4.5,
            notch_depth_inner_mm=2.0,
            notch_length_mm=5.0,
            uncut_length_mm=5.0,
        ),
    )
    res = optimize_pcc(init, target.points_mm, optimize_lengths=True, optimize_depths=True)
    assert res.metrics.rms_mm < 3.0
    assert res.metrics.tip_error_mm < 4.0


def test_cosserat_stage_refines_3d_curve_and_roundtrips_json(tmp_path):
    target = make_spatial_3d_curve(length_mm=150.0)
    init = initialize_robot_for_curve(
        target.points_mm,
        num_sections=2,
        template_section=SectionSpec(
            radius_outer_mm=3.0,
            radius_inner_mm=1.5,
            wall_outer_mm=1.0,
            wall_inner_mm=1.0,
            notch_depth_outer_mm=4.8,
            notch_depth_inner_mm=2.1,
            notch_length_mm=5.0,
            uncut_length_mm=5.0,
        ),
    )
    pcc_res = optimize_pcc(init, target.points_mm, optimize_lengths=True, optimize_depths=True)
    assert pcc_res.metrics.rms_mm < 3.5

    cos_res = optimize_cosserat(
        pcc_res.robot,
        target.points_mm,
        profile_degree=1,
        samples_per_notch=3,
        curvature_modes=3,
        torsion_modes=2,
        max_nfev=25,
        verbose=False,
    )
    assert cos_res.solve.converged
    assert cos_res.metrics.rms_mm < 3.0
    assert cos_res.metrics.tip_error_mm < 4.0

    out_path = tmp_path / "robot.cppr.json"
    cos_res.robot.save_json(out_path, name="Test Spiral")
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert raw["name"] == "Test Spiral"
    assert len(raw["segments"]) == 2
    assert raw["segments"][0]["shape"]["kind"] == "waypoints"
    assert len(raw["segments"][0]["shape"]["waypoints"]) == 8
    assert raw["segments"][0]["outerTube"]["od"] == 6.0
    assert raw["segments"][0]["customNotches"]["gOuter"] == cos_res.robot.sections[0].notch_depths_outer_mm
    assert raw["segments"][0]["customNotches"]["qDesign"] == cos_res.robot.push_pull_mm[0]

    reloaded = RobotSpec.load_json(out_path)
    assert len(reloaded.sections) == 2
    assert np.allclose(reloaded.push_pull_mm, cos_res.robot.push_pull_mm)
    assert np.allclose(reloaded.rolls_deg, cos_res.robot.rolls_deg)
    assert reloaded.sections[0].notch_depths_outer_mm == cos_res.robot.sections[0].notch_depths_outer_mm
    assert reloaded.sections[0].notch_depths_inner_mm == cos_res.robot.sections[0].notch_depths_inner_mm

    orig_eval = evaluate_cosserat(cos_res.robot, samples_per_notch=3, curvature_modes=3, torsion_modes=2)
    re_eval = evaluate_cosserat(reloaded, samples_per_notch=3, curvature_modes=3, torsion_modes=2)
    assert np.allclose(re_eval.tip, orig_eval.tip, atol=1e-6)
    assert np.allclose(re_eval.tip, cos_res.solve.tip, atol=0.05)

    # Legacy RobotSpec dictionary format continues to deserialize cleanly.
    legacy = RobotSpec.from_dict(cos_res.robot.to_dict())
    assert np.allclose(legacy.push_pull_mm, cos_res.robot.push_pull_mm)


def test_stacked_telescoping_tubes_and_per_section_optimization(tmp_path):
    stacked = [
        "5.994x0.254x5.486",
        "5.001x0.239x4.523",
        "6.900x0.230x6.440",
        "8.000x0.328x7.344",
    ]
    sections = sections_from_stacked_tubes(
        stacked,
        notch_depth_frac_outer=0.75,
        notch_depth_frac_inner=0.70,
        material=MaterialSpec.pla(),
    )
    assert len(sections) == 2
    # Proximal section: 8.000 outer, 6.900 inner
    assert np.isclose(2.0 * sections[0].radius_outer_mm, 8.000)
    assert np.isclose(sections[0].wall_outer_mm, 0.328)
    assert np.isclose(2.0 * sections[0].radius_inner_mm, 6.900)
    assert np.isclose(sections[0].wall_inner_mm, 0.230)
    # Distal section: 5.994 outer, 5.001 inner
    assert np.isclose(2.0 * sections[1].radius_outer_mm, 5.994)
    assert np.isclose(sections[1].wall_outer_mm, 0.254)
    assert np.isclose(2.0 * sections[1].radius_inner_mm, 5.001)
    assert np.isclose(sections[1].wall_inner_mm, 0.239)

    with pytest.raises(ValueError, match="interferes|does not fit"):
        sections_from_stacked_tubes(["6.0x0.5x5.0", "5.5x0.5x4.5"])

    target = make_spatial_3d_curve(length_mm=150.0)
    init = initialize_robot_for_curve(
        target.points_mm,
        template_sections=sections,
    )
    assert np.isclose(2.0 * init.sections[0].radius_outer_mm, 8.000)
    assert np.isclose(2.0 * init.sections[1].radius_outer_mm, 5.994)

    pcc_res = optimize_pcc(init, target.points_mm, optimize_lengths=True, optimize_depths=True)
    assert pcc_res.metrics.rms_mm < 3.0

    cos_res = optimize_cosserat(
        pcc_res.robot,
        target.points_mm,
        profile_degree=1,
        samples_per_notch=3,
        curvature_modes=3,
        torsion_modes=2,
        max_nfev=25,
        verbose=False,
    )
    assert cos_res.solve.converged
    assert cos_res.metrics.rms_mm < 3.0

    out_path = tmp_path / "stacked_robot.cppr.json"
    cos_res.robot.save_json(out_path, name="Stacked 4-Tube Spiral")
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert np.isclose(raw["segments"][0]["outerTube"]["od"], 8.000)
    assert np.isclose(raw["segments"][0]["innerTube"]["od"], 6.900)
    assert np.isclose(raw["segments"][1]["outerTube"]["od"], 5.994)
    assert np.isclose(raw["segments"][1]["innerTube"]["od"], 5.001)

    reloaded = RobotSpec.load_json(out_path)
    orig_eval = evaluate_cosserat(cos_res.robot, samples_per_notch=3, curvature_modes=3, torsion_modes=2)
    re_eval = evaluate_cosserat(reloaded, samples_per_notch=3, curvature_modes=3, torsion_modes=2)
    assert np.allclose(re_eval.tip, orig_eval.tip, atol=1e-6)


def test_load_4col_csv_and_fit_curve_3d(tmp_path):
    csv_path = Path(__file__).resolve().parents[1] / "examples" / "curves" / "curve_3d.csv"
    curve = load_csv_curve(csv_path)
    assert len(curve.points_mm) == 400
    assert abs(curve.length_mm - 157.5) < 0.5
    assert np.allclose(curve.points_mm[0], [12.6034, 103.1726, 30.8981], atol=1e-3)

    local_pts, _ = align_curve_to_robot_frame(curve.points_mm)
    sections = sections_from_stacked_tubes(
        [
            "5.994x0.254x5.486",
            "5.001x0.239x4.523",
            "6.900x0.230x6.440",
            "8.000x0.328x7.344",
        ],
        material=MaterialSpec.pla(),
    )
    # 12 notches per section and 90 % depth: with only 8 notches (or an 82 % cap) the 2 % strain
    # limit leaves too little bend per notch for this curve and results vary from run to run.
    init = initialize_robot_for_curve(
        local_pts,
        template_sections=sections,
        segments_per_section=12,
    )
    pcc_res = optimize_pcc(
        init,
        local_pts,
        optimize_lengths=True,
        optimize_depths=True,
        multi_start=True,
        max_depth_frac=0.9,
    )
    # The PCC stage is only a seed. curve_3d has ~6 mm-radius bends, and inside the 2 % strain
    # limit two 8-notch sections cannot follow them as closely as an over-strained design could.
    assert pcc_res.metrics.rms_mm < 5.0
    assert pcc_res.solve.max_strain_utilization <= 1.0

    cos_res = optimize_cosserat(
        pcc_res.robot,
        local_pts,
        profile_degree=2,
        optimize_lengths=True,
        seed_depths_from_curvature=False,
        min_depth_frac=0.25,
        max_depth_frac=0.9,
        depth_reg=0.15,
        samples_per_notch=4,
        curvature_modes=4,
        torsion_modes=2,
        max_push_pull_fraction=0.50,
        max_nfev=35,
        verbose=False,
    )
    assert cos_res.solve.converged
    assert cos_res.solve.max_strain_utilization <= 1.0
    assert cos_res.metrics.rms_mm < 3.0
    assert cos_res.metrics.tip_error_mm < 2.5

    out_path = tmp_path / "curve_3d_fit.cppr.json"
    cos_res.robot.save_json(out_path, name="curve_3d Fit")
    reloaded = RobotSpec.load_json(out_path)
    re_eval = evaluate_cosserat(
        reloaded,
        samples_per_notch=6,
        curvature_modes=4,
        torsion_modes=2,
        max_iterations=80,
        residual_tolerance=1e-8,
        max_push_pull_fraction=0.95,
    )
    assert re_eval.converged
    assert np.allclose(re_eval.tip, cos_res.solve.tip, atol=1e-4)


def test_decoupled_lengths_segments_and_per_notch_depths():
    target = make_spatial_3d_curve(length_mm=150.0)
    init = initialize_robot_for_curve(
        target.points_mm,
        num_sections=2,
        segments_per_section=8,
        template_section=SectionSpec(
            radius_outer_mm=3.0,
            radius_inner_mm=1.5,
            wall_outer_mm=1.0,
            wall_inner_mm=1.0,
            notch_depth_outer_mm=4.8,
            notch_depth_inner_mm=2.1,
            notch_length_mm=5.0,
            uncut_length_mm=5.0,
        ),
    )
    pcc_res = optimize_pcc(
        init,
        target.points_mm,
        optimize_lengths=True,
        optimize_depths=True,
        optimize_segments=True,
        segment_candidates=(6, 8, 10),
    )
    assert pcc_res.metrics.rms_mm < 3.0
    assert all(sec.segments in (6, 8, 10) for sec in pcc_res.robot.sections)

    cos_res = optimize_cosserat(
        pcc_res.robot,
        target.points_mm,
        profile_degree="per_notch",
        optimize_lengths=True,
        depth_reg=0.10,
        samples_per_notch=3,
        curvature_modes=3,
        torsion_modes=2,
        max_nfev=25,
        verbose=False,
    )
    assert cos_res.solve.converged
    assert cos_res.metrics.rms_mm < 2.5
    for sec in cos_res.robot.sections:
        assert sec.notch_depths_outer_mm is not None
        assert sec.notch_depths_inner_mm is not None
        assert len(sec.notch_depths_outer_mm) == sec.segments
        assert len(sec.notch_depths_inner_mm) == sec.segments
        # Per-notch optimization should produce non-uniform depths (not constant curvature).
        assert np.std(sec.notch_depths_outer_mm) > 1e-4 or np.std(sec.notch_depths_inner_mm) > 1e-4

