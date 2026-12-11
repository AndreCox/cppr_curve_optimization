//! PyO3 Python bindings to `cppr-core` for CPPR curve optimization.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use cppr_core::design::{
    BasePose, Config, CutType, Material, ModuleDesign, RobotDesign, RollDesign, SectionDesign,
};
use cppr_core::models::cosserat::CosseratSolver;
use cppr_core::models::cosserat::section::SolverSettings;
use cppr_core::models::pcc::PccSolver;
use cppr_core::models::pcc::section::NotchedTube;
use cppr_core::solver::{DeformedState, ModelSolver};

fn parse_material(dict: Option<&Bound<'_, PyDict>>) -> PyResult<Material> {
    let Some(dict) = dict else {
        return Ok(Material::PLA);
    };
    let youngs_modulus_pa: f64 = dict
        .get_item("youngs_modulus_pa")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(Material::PLA.youngs_modulus_pa);
    let poisson_ratio: f64 = dict
        .get_item("poisson_ratio")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(Material::PLA.poisson_ratio);
    let density_kg_m3: f64 = dict
        .get_item("density_kg_m3")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(Material::PLA.density_kg_m3);
    Ok(Material {
        youngs_modulus_pa,
        poisson_ratio,
        density_kg_m3,
    })
}

fn parse_base_pose(dict: Option<&Bound<'_, PyDict>>) -> PyResult<BasePose> {
    let Some(dict) = dict else {
        return Ok(BasePose::default());
    };
    let get_f32 = |key: &str| -> PyResult<f32> {
        Ok(dict
            .get_item(key)?
            .map(|v| v.extract::<f32>())
            .transpose()?
            .unwrap_or(0.0))
    };
    Ok(BasePose::new(
        get_f32("x")?,
        get_f32("y")?,
        get_f32("z")?,
        get_f32("roll_deg")?,
        get_f32("pitch_deg")?,
        get_f32("yaw_deg")?,
    ))
}

fn build_design(
    sections: &Bound<'_, PyList>,
    rolls_deg: &[f64],
    q_mm: Option<&[f64]>,
    base_pose: Option<&Bound<'_, PyDict>>,
    gravity_m_s2: Option<[f64; 3]>,
) -> PyResult<RobotDesign> {
    if sections.len() != rolls_deg.len() {
        return Err(PyValueError::new_err(format!(
            "sections ({}) and rolls_deg ({}) must have the same length",
            sections.len(),
            rolls_deg.len()
        )));
    }
    if let Some(q) = q_mm {
        if q.len() != sections.len() {
            return Err(PyValueError::new_err(format!(
                "q_mm ({}) and sections ({}) must have the same length",
                q.len(),
                sections.len()
            )));
        }
    }

    let base = parse_base_pose(base_pose)?;
    let mut modules = Vec::with_capacity(sections.len() * 2);

    for (index, item) in sections.iter().enumerate() {
        let dict = item.downcast::<PyDict>()?;
        let roll = rolls_deg[index];
        if roll.abs() > 1e-9 || !modules.is_empty() || index == 0 {
            modules.push(ModuleDesign::Roll(RollDesign { angle_deg: roll }));
        }

        let get_f32 = |key: &str, default: f32| -> PyResult<f32> {
            Ok(dict
                .get_item(key)?
                .map(|v| v.extract::<f32>())
                .transpose()?
                .unwrap_or(default))
        };

        let segments: usize = dict
            .get_item("segments")?
            .map(|v| v.extract::<usize>())
            .transpose()?
            .unwrap_or(10)
            .max(1);

        let outer_depths: Option<Vec<f64>> = dict
            .get_item("notch_depths_outer_mm")?
            .and_then(|v| if v.is_none() { None } else { Some(v) })
            .map(|v| v.extract())
            .transpose()?;
        let inner_depths: Option<Vec<f64>> = dict
            .get_item("notch_depths_inner_mm")?
            .and_then(|v| if v.is_none() { None } else { Some(v) })
            .map(|v| v.extract())
            .transpose()?;

        let default_outer = outer_depths
            .as_ref()
            .filter(|d| !d.is_empty())
            .map(|d| (d.iter().sum::<f64>() / d.len() as f64) as f32)
            .unwrap_or(5.0);
        let default_inner = inner_depths
            .as_ref()
            .filter(|d| !d.is_empty())
            .map(|d| (d.iter().sum::<f64>() / d.len() as f64) as f32)
            .unwrap_or(2.0);

        let mut config = Config::new(
            get_f32("radius_outer_mm", 3.0)?,
            get_f32("radius_inner_mm", 1.5)?,
            get_f32("wall_outer_mm", 1.0)?,
            get_f32("wall_inner_mm", 1.0)?,
            get_f32("notch_depth_outer_mm", default_outer)?,
            get_f32("notch_depth_inner_mm", default_inner)?,
            get_f32("notch_length_mm", 5.0)?,
            get_f32("uncut_length_mm", 5.0)?,
            segments,
            get_f32("end_effector_mm", 0.0)?,
        );
        config.sanitize();

        let mat_dict = dict
            .get_item("material")?
            .and_then(|v| if v.is_none() { None } else { Some(v) })
            .map(|v| v.downcast_into::<PyDict>())
            .transpose()?;
        let material = parse_material(mat_dict.as_ref())?;

        let inner_mat_dict = dict
            .get_item("inner_material")?
            .and_then(|v| if v.is_none() { None } else { Some(v) })
            .map(|v| v.downcast_into::<PyDict>())
            .transpose()?;
        let inner_material = inner_mat_dict
            .as_ref()
            .map(|d| parse_material(Some(d)))
            .transpose()?;

        let cut_type = dict
            .get_item("cut_type")?
            .and_then(|v| if v.is_none() { None } else { Some(v) })
            .map(|v| v.extract::<String>())
            .transpose()?
            .as_deref()
            .map(CutType::parse)
            .unwrap_or(CutType::Chord);

        let mut design = SectionDesign::new(config, material);
        design.inner_material = inner_material;
        design.cut_type = cut_type;
        if let Some(q) = q_mm {
            design.q = q[index];
        }
        if let Some(depths) = outer_depths {
            if depths.len() == segments {
                design.notch_depths_outer_mm = Some(depths);
            } else if !depths.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "section {index} notch_depths_outer_mm length ({}) != segments ({segments})",
                    depths.len()
                )));
            }
        }
        if let Some(depths) = inner_depths {
            if depths.len() == segments {
                design.notch_depths_inner_mm = Some(depths);
            } else if !depths.is_empty() {
                return Err(PyValueError::new_err(format!(
                    "section {index} notch_depths_inner_mm length ({}) != segments ({segments})",
                    depths.len()
                )));
            }
        }
        modules.push(ModuleDesign::Section(design));
    }

    let mut robot = RobotDesign::new(base, modules);
    if let Some(gravity) = gravity_m_s2 {
        robot.gravity_world_m_s2 = gravity;
    }
    Ok(robot)
}

fn state_to_pydict<'py>(py: Python<'py>, state: &DeformedState) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("model", state.model.as_str())?;
    out.set_item("centerline", state.centerline.clone())?;
    out.set_item("tip", state.tip)?;
    out.set_item("module_poses", state.module_poses.clone())?;
    out.set_item("converged", state.diagnostics.converged)?;
    out.set_item("iterations", state.diagnostics.iterations)?;
    out.set_item("residual", state.diagnostics.residual)?;
    out.set_item("solve_time_ms", state.diagnostics.solve_time_ms)?;
    out.set_item("message", state.diagnostics.message.clone())?;

    let section_list = PyList::empty(py);
    for section in &state.sections {
        let sec = PyDict::new(py);
        sec.set_item("section_index", section.section_index)?;
        sec.set_item("centerline", section.centerline.clone())?;
        section_list.append(sec)?;
    }
    out.set_item("sections", section_list)?;
    Ok(out)
}

fn apply_base_and_rolls(
    controls: &mut cppr_core::solver::ControlState,
    descriptors: &[cppr_core::solver::ControlDescriptor],
    design: &RobotDesign,
    rolls_deg: &[f64],
) -> PyResult<()> {
    for (key, value) in [
        ("base.x", design.base.x as f64),
        ("base.y", design.base.y as f64),
        ("base.z", design.base.z as f64),
        ("base.roll", design.base.roll_degrees as f64),
        ("base.pitch", design.base.pitch_degrees as f64),
        ("base.yaw", design.base.yaw_degrees as f64),
    ] {
        controls
            .set(descriptors, key, value)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    for (index, &angle) in rolls_deg.iter().enumerate() {
        let key = format!("roll.{index}.angle");
        controls
            .set(descriptors, &key, angle)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    Ok(())
}

/// Evaluates the Piecewise-Constant Curvature (PCC) kinematic model.
#[pyfunction]
#[pyo3(signature = (sections, rolls_deg, q_mm, base_pose=None))]
fn solve_pcc<'py>(
    py: Python<'py>,
    sections: &Bound<'_, PyList>,
    rolls_deg: Vec<f64>,
    q_mm: Vec<f64>,
    base_pose: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let design = build_design(sections, &rolls_deg, Some(&q_mm), base_pose, None)?;
    let mut solver = PccSolver;
    let descriptors = solver.controls(&design);
    let mut controls = solver.default_controls(&design);
    apply_base_and_rolls(&mut controls, &descriptors, &design, &rolls_deg)?;
    for (index, &q) in q_mm.iter().enumerate() {
        controls
            .set(&descriptors, &format!("section.{index}.q"), q)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    let state = solver
        .solve(&design, &controls)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    state_to_pydict(py, &state)
}

/// Computes outer and inner neutral-axis offsets `(y_outer_mm, y_inner_mm)` for PCC bending.
#[pyfunction]
fn pcc_neutral_axes(
    radius_outer_mm: f32,
    radius_inner_mm: f32,
    wall_outer_mm: f32,
    wall_inner_mm: f32,
    notch_depth_outer_mm: f32,
    notch_depth_inner_mm: f32,
) -> (f64, f64) {
    let outer_bore = (radius_outer_mm - wall_outer_mm).max(0.0);
    let inner_bore = (radius_inner_mm - wall_inner_mm).max(0.0);
    let outer = NotchedTube::new(radius_outer_mm, outer_bore, notch_depth_outer_mm);
    let inner = NotchedTube::new(radius_inner_mm, inner_bore, notch_depth_inner_mm);
    (
        outer.neutral_axis().abs() as f64,
        inner.neutral_axis().abs() as f64,
    )
}

fn make_cosserat_solver(
    samples_per_notch: usize,
    curvature_modes: usize,
    torsion_modes: usize,
    planar: bool,
    centroid_scale: f64,
    max_iterations: usize,
    residual_tolerance: f64,
    max_push_pull_fraction: f64,
) -> CosseratSolver {
    let settings = SolverSettings {
        samples_per_notch: samples_per_notch.clamp(2, 32),
        curvature_modes: curvature_modes.clamp(1, 8),
        torsion_modes: torsion_modes.clamp(0, 8),
        planar,
        centroid_scale: centroid_scale.clamp(0.5, 2.0),
        max_iterations: max_iterations.clamp(5, 400),
        residual_tolerance: residual_tolerance.max(1e-12),
        ..Default::default()
    };
    CosseratSolver::new(settings).with_push_pull_limits(max_push_pull_fraction.clamp(0.05, 0.95), None)
}

fn run_cosserat<'py>(
    py: Python<'py>,
    solver: &mut CosseratSolver,
    sections: &Bound<'_, PyList>,
    rolls_deg: Vec<f64>,
    push_pull_mm: Vec<f64>,
    base_pose: Option<&Bound<'_, PyDict>>,
    gravity_enabled: bool,
    gravity_m_s2: Option<[f64; 3]>,
    tip_load_world: Option<[f64; 6]>,
) -> PyResult<Bound<'py, PyDict>> {
    if push_pull_mm.len() != sections.len() {
        return Err(PyValueError::new_err(format!(
            "push_pull_mm ({}) and sections ({}) must have the same length",
            push_pull_mm.len(),
            sections.len()
        )));
    }
    let design = build_design(sections, &rolls_deg, None, base_pose, gravity_m_s2)?;
    let descriptors = solver.controls(&design);
    let mut controls = solver.default_controls(&design);
    controls.gravity_enabled = gravity_enabled;
    if let Some(load) = tip_load_world {
        controls.tip_load_world = load;
    }
    apply_base_and_rolls(&mut controls, &descriptors, &design, &rolls_deg)?;
    for (index, &pp) in push_pull_mm.iter().enumerate() {
        controls
            .set(&descriptors, &format!("section.{index}.push_pull"), pp)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    }
    let state = solver
        .solve(&design, &controls)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    state_to_pydict(py, &state)
}

/// Evaluates the 3D Cosserat rod statics model once.
#[pyfunction]
#[pyo3(signature = (
    sections,
    rolls_deg,
    push_pull_mm,
    base_pose=None,
    gravity_enabled=false,
    gravity_m_s2=None,
    tip_load_world=None,
    samples_per_notch=4,
    curvature_modes=3,
    torsion_modes=2,
    planar=false,
    centroid_scale=1.0,
    max_iterations=80,
    residual_tolerance=1e-7,
    max_push_pull_fraction=0.5,
))]
#[allow(clippy::too_many_arguments)]
fn solve_cosserat<'py>(
    py: Python<'py>,
    sections: &Bound<'_, PyList>,
    rolls_deg: Vec<f64>,
    push_pull_mm: Vec<f64>,
    base_pose: Option<&Bound<'_, PyDict>>,
    gravity_enabled: bool,
    gravity_m_s2: Option<[f64; 3]>,
    tip_load_world: Option<[f64; 6]>,
    samples_per_notch: usize,
    curvature_modes: usize,
    torsion_modes: usize,
    planar: bool,
    centroid_scale: f64,
    max_iterations: usize,
    residual_tolerance: f64,
    max_push_pull_fraction: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut solver = make_cosserat_solver(
        samples_per_notch,
        curvature_modes,
        torsion_modes,
        planar,
        centroid_scale,
        max_iterations,
        residual_tolerance,
        max_push_pull_fraction,
    );
    run_cosserat(
        py,
        &mut solver,
        sections,
        rolls_deg,
        push_pull_mm,
        base_pose,
        gravity_enabled,
        gravity_m_s2,
        tip_load_world,
    )
}

/// Stateful Cosserat solver that warm-starts across optimization evaluations.
#[pyclass(name = "CosseratSession", module = "cppr_curve_optimization._core")]
pub struct CosseratSession {
    solver: CosseratSolver,
}

#[pymethods]
impl CosseratSession {
    #[new]
    #[pyo3(signature = (
        samples_per_notch=4,
        curvature_modes=3,
        torsion_modes=2,
        planar=false,
        centroid_scale=1.0,
        max_iterations=80,
        residual_tolerance=1e-7,
        max_push_pull_fraction=0.5,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        samples_per_notch: usize,
        curvature_modes: usize,
        torsion_modes: usize,
        planar: bool,
        centroid_scale: f64,
        max_iterations: usize,
        residual_tolerance: f64,
        max_push_pull_fraction: f64,
    ) -> Self {
        Self {
            solver: make_cosserat_solver(
                samples_per_notch,
                curvature_modes,
                torsion_modes,
                planar,
                centroid_scale,
                max_iterations,
                residual_tolerance,
                max_push_pull_fraction,
            ),
        }
    }

    #[pyo3(signature = (
        sections,
        rolls_deg,
        push_pull_mm,
        base_pose=None,
        gravity_enabled=false,
        gravity_m_s2=None,
        tip_load_world=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        sections: &Bound<'_, PyList>,
        rolls_deg: Vec<f64>,
        push_pull_mm: Vec<f64>,
        base_pose: Option<&Bound<'_, PyDict>>,
        gravity_enabled: bool,
        gravity_m_s2: Option<[f64; 3]>,
        tip_load_world: Option<[f64; 6]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        run_cosserat(
            py,
            &mut self.solver,
            sections,
            rolls_deg,
            push_pull_mm,
            base_pose,
            gravity_enabled,
            gravity_m_s2,
            tip_load_world,
        )
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_pcc, m)?)?;
    m.add_function(wrap_pyfunction!(solve_cosserat, m)?)?;
    m.add_function(wrap_pyfunction!(pcc_neutral_axes, m)?)?;
    m.add_class::<CosseratSession>()?;
    Ok(())
}
