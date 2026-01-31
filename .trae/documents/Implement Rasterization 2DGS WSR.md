# Implement `rasterization_2dgs_wsr` based on Pseudocode

## 1. Create a New File for the Implementation
- Create `hsplat/rasterize_wsr.py`.
- This file will contain the Python/PyTorch implementation of the `rasterization_2dgs_wsr` function, translating the provided pseudocode into executable PyTorch code.

## 2. Implementation Details
- **Function Signature**: Match the signature used in `load_data.py`:
  ```python
  def rasterization_2dgs_wsr(means, quats, scales, opacities, sh, viewmats, Ks, width, height,
                             sh_degree=0, render_mode="RGB", near_plane=0.2, far_plane=200, cfg=None):
  ```
- **Helper Functions**: Implement necessary helpers derived from the pseudocode:
  - `build_local_disk_to_world`: Construct transformation matrices.
  - `project_disk_center_and_bbox`: Calculate screen-space bounding boxes for tile binning.
  - `solve_uv_from_planes`: Solve the ray-disk intersection.
  - `wsr_weight`: Implement the weighting function (focus on "EXP" mode or a simplified "DIR" mode as a default for Fast GWS).
- **Main Rasterization Loop**:
  - Since writing a custom CUDA kernel is out of scope for a pure Python fix, I will implement a **vectorized PyTorch version** (instead of the nested loops in the pseudocode) to ensure reasonable performance on GPU.
  - **Simplification**: To avoid extreme complexity, I will implement a simplified "Weighted Sum" logic that aligns with the paper's "Fast GWS" description (linear superposition without depth sorting), effectively replicating the "DIR" mode (w=1) or a simple distance weighting.

## 3. Integration with `load_data.py`
- Modify `hsplat/load_data.py` to import this new function.
- Update the `try-except` block to use this local implementation instead of failing to import from `gsplat`.

## 4. Verification
- Verify that `load_data.py` can successfully call this function without errors.
- Confirm that the output `rendered_gt` has the correct shape and is no longer using the fallback "Exact GWS" (alpha blending) logic.

## Technical Notes
- The pseudocode describes a tile-based rasterizer. Implementing a full tile-based rasterizer in pure Python/PyTorch is slow.
- **Optimization**: I will implement a global (or simplified) projection approach that computes the weighted sum efficiently using PyTorch's scatter/gather or simple matrix operations if possible, or accept that the Python implementation will be slow (similar to `orthographic_projection_2d`) but **mathematically correct** according to the WSR definition (Order-Independent).
- Given the user's intent is likely to get the *correct* GT for Fast GWS (even if generation is slow), correctness takes precedence over speed here.
