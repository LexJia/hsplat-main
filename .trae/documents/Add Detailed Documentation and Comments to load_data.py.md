I will add detailed and standardized comments to `hsplat/load_data.py` following PEP 8 and Google Style Python Docstrings. The comments will be primarily in Chinese as requested, covering module overview, function documentation, and complex logic explanation.

### 1. Module Level Documentation

* Add a header docstring explaining the file's purpose: loading and preprocessing 3D assets (Gaussians, Meshes, Point Clouds) for holographic rendering.

* List authors (based on the existing header), creation info, and dependencies.

### 2. Function & Class Documentation

I will add docstrings to the following functions with `Args`, `Returns`, and `Raises` sections:

* **Core Loading Functions**:

  * `load_primitives`: Main entry point. Explain the "ruler" model loading for depth range and the switch logic for different asset types.

  * `load_gaussians`: Explain the pipeline: Load -> View Transform -> Cull -> Depth Remap -> Render Target.

  * `load_textured_mesh`: Explain mesh loading, alpha masking using auxiliary 2DGS, and conversion to Polygons.

  * `load_points_from_mesh` / `_sfm` / `_gaussians`: Explain the specific sampling and conversion logic for each point cloud source.

* **Helper Functions**:

  * `load_2dgs_ckpt`: Detail the preprocessing of raw Gaussian parameters (exp scales, normalize quats, SH conversion).

  * `rasterization_2dgs_wrapper`: Explain the compatibility wrapper for different `gsplat` versions.

  * `orthographic_projection_2d`: Explain the custom fallback projection/rasterization logic.

  * `add_gaussian_2d_projection`: Explain the analytic math for 2D Gaussian projection.

  * `sample_from_mesh`: Explain barycentric interpolation for texture sampling.

### 3. Inline Comments & Logic Explanation

* **Coordinate Transformations**: Clarify World-to-View transformations and rotation matrix/quaternion operations.

* **Culling Logic**: Explain the heuristic culling strategies (behind camera, too small, around 90 degrees, outside canvas).

* **Depth Remapping**: Explain how and why depth is normalized and remapped for the holographic plane.

* **Math**: Add comments explaining the analytic inverse of the covariance matrix in `add_gaussian_2d_projection` and barycentric coordinates in `sample_from_mesh`.

### 4. Code Structure & Formatting

* Ensure imports are organized.

* Use `"""Docstring"""` for all functions.

* Keep existing logic unchanged but better explained.

