# cppr_curve_optimization

Multi-section Concentric Push-Pull Robot (CPPR) design optimization for user-defined 3D curves, powered by [`cppr-core`](https://github.com/AndreCox/cppr-core) via PyO3.

## Workflow

The interactive notebook [`notebooks/cppr_curve_design.ipynb`](notebooks/cppr_curve_design.ipynb) walks step by step through designing a robot to match an arbitrary 3D target curve:

1. **Define or Load Target Curve** — Load a 3D `(x, y, z)` CSV (`examples/curves/spatial_3d_curve.csv`), interpolate user waypoints, or evaluate a parametric function.
2. **Geometric Curve Analysis** — Compute arc length, curvature $\kappa(s)$, and suggested section splits & bend-plane roll angles.
3. **Configure Tube & Fabrication Constraints** — Set outer/inner radii, wall thicknesses, material (`PLA`, `Nitinol`, `Nylon`, or distinct inner/outer materials), cut geometry (`chord` or `radial`), gravity, and notch-profile degree.
4. **Stage 1: Fast PCC Initialization** — Optimize section actuations `q`, roll angles, section pitch lengths, and uniform notch depths under the Piecewise-Constant Curvature (PCC) kinematic model.
5. **Stage 2: 3D Cosserat Rod Refinement** — Refine push/pull actuations `Δa`, roll angles, and smooth per-notch depth schedules (`g_o[i]`, `g_i[i]`) using the warm-started 3D Cosserat rod solver (`cppr-core::models::cosserat`) with `rayon` parallelism.
6. **Inspect Notch Schedule & Actuation Sweep** — Plot per-notch cut depths and verify the Cosserat deployment sweep from 0% to 100% actuation.
   Both stages keep every notch inside the material strain limit (`MaterialSpec.strain_limit`, 2 % for nitinol and PLA, matching CPPR Studio) using cppr-core's per-notch strain; pass `strain_weight=0` to turn this off. Depth fractions (`max_depth_frac`, `notch_depth_frac_*`) are fractions of a full cut-through depth for the cut type: the OD for `chord`, half the circumference for `radial` (radial depth is the window arc length on the outer surface, as in CPPR Studio).
7. **Export Final Robot Design** — Save the optimized multi-section geometry, notch depth arrays, rolls, and actuations to a CPPR Studio-compatible `.cppr.json` project file (`RobotSpec.save_json()`). A project loaded with `RobotSpec.load_json()` keeps everything set in Studio (tip features, extensions, transmissions, names, disabled segments) when saved again; only the optimized fields change.

## Setup

```bash
git clone --recurse-submodules https://github.com/AndreCox/cppr_curve_optimization.git
cd cppr_curve_optimization

# Create Python 3.11 environment and build the cppr-core PyO3 extension
uv sync --extra dev

# Run tests
uv run pytest -v

# Launch JupyterLab
uv run jupyter lab notebooks/cppr_curve_design.ipynb
```

## Architecture

- `crates/cppr-core/` — Git submodule of [`AndreCox/cppr-core`](https://github.com/AndreCox/cppr-core) containing the PCC (`models::pcc`) and 3D Cosserat (`models::cosserat`) solvers along with the optional `cppr_core` PyO3 extension module.
- `python/cppr_curve_optimization/` — Python modules for curve handling (`curves.py`), robot design specs (`design.py`), solver wrappers & metrics (`solver.py`), multi-stage TRF optimization (`optimizer.py`), and 3D plotting (`plotting.py`).
- `notebooks/cppr_curve_design.ipynb` — Step-by-step interactive design notebook.

## Research Credits & Citations

This project builds on [`cppr-core`](https://github.com/AndreCox/cppr-core) and implements the modeling formulations from:

- **Piecewise-Constant Curvature (PCC) Kinematic Model**
  K. Oliver-Butler, Z. H. Epps, and D. C. Rucker, *"Concentric agonist-antagonist robots for minimally invasive surgeries,"* *Proc. SPIE 10135, Medical Imaging 2017: Image-Guided Procedures, Robotic Interventions, and Modeling*, 1013511, 2017.
  DOI: [10.1117/12.2255549](https://doi.org/10.1117/12.2255549)

- **Planar Variable-Curvature & Notch Geometry Conventions**
  K. Oliver-Butler, J. A. Childs, A. Daniel, and D. C. Rucker, *"Concentric Push–Pull Robots: Planar Modeling and Design,"* *IEEE Transactions on Robotics*, vol. 38, no. 2, pp. 1186–1200, 2022.
  DOI: [10.1109/TRO.2021.3104249](https://doi.org/10.1109/TRO.2021.3104249)

- **3D Cosserat Rod Model**
  M. Tummers, F. Boyer, V. Lebastard, A. Offermann, J. Troccaz, B. Rosa, and M. T. Chikhaoui, *"Continuum concentric push-pull robots: A Cosserat rod model,"* *The International Journal of Robotics Research*, vol. 44, no. 2, pp. 216–246, 2025.
  DOI: [10.1177/02783649241263366](https://doi.org/10.1177/02783649241263366)
