"""Multi-section CPPR robot design optimization powered by cppr-core."""

from cppr_curve_optimization.curves import (
    Curve,
    CurveAnalysis,
    align_curve_to_robot_frame,
    analyze_curve,
    curve_from_waypoints,
    load_csv_curve,
    make_planar_s_curve,
    make_spatial_3d_curve,
    parametric_curve,
    resample_arclength,
)
from cppr_curve_optimization.design import (
    BasePoseSpec,
    MaterialSpec,
    RobotSpec,
    SectionSpec,
    TubeSpec,
    full_cut_depth_mm,
    sections_from_stacked_tubes,
)
from cppr_curve_optimization.optimizer import (
    OptimizationResult,
    coeffs_from_depths,
    depths_from_coeffs,
    initialize_robot_for_curve,
    optimize_cosserat,
    optimize_pcc,
    seed_depths_from_curve,
)
from cppr_curve_optimization.plotting import (
    plot_actuation_sweep,
    plot_fit_comparison,
    plot_notch_profiles,
    plot_target_curve,
)
from cppr_curve_optimization.search import (
    NotchCountCandidate,
    NotchCountSearch,
    optimize_notch_counts,
)
from cppr_curve_optimization.solver import (
    CurveFitMetrics,
    SolveResult,
    compute_curve_metrics,
    evaluate_cosserat,
    evaluate_pcc,
)

__all__ = [
    "BasePoseSpec",
    "Curve",
    "CurveAnalysis",
    "CurveFitMetrics",
    "MaterialSpec",
    "NotchCountCandidate",
    "NotchCountSearch",
    "OptimizationResult",
    "RobotSpec",
    "SectionSpec",
    "SolveResult",
    "TubeSpec",
    "align_curve_to_robot_frame",
    "full_cut_depth_mm",
    "analyze_curve",
    "coeffs_from_depths",
    "compute_curve_metrics",
    "curve_from_waypoints",
    "depths_from_coeffs",
    "evaluate_cosserat",
    "evaluate_pcc",
    "initialize_robot_for_curve",
    "load_csv_curve",
    "make_planar_s_curve",
    "make_spatial_3d_curve",
    "optimize_cosserat",
    "optimize_notch_counts",
    "optimize_pcc",
    "parametric_curve",
    "plot_actuation_sweep",
    "plot_fit_comparison",
    "plot_notch_profiles",
    "plot_target_curve",
    "resample_arclength",
    "sections_from_stacked_tubes",
    "seed_depths_from_curve",
]
