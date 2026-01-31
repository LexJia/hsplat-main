I will implement the CUDA version of `rasterization_2dgs_wsr` following the provided industrial-grade checklist.

### Plan
1.  **Create `hsplat/cuda/csrc/rasterization_2dgs_wsr.cu`**:
    *   Implement the CUDA kernels and host function strictly following Phases 0-5 of the checklist.
    *   **Phase 0**: Define data types (float32 accumulators) and constants.
    *   **Phase 1**: Manage memory allocation, specifically the tile buffers and `geom_params`.
    *   **Phase 2**: `preprocess_kernel` to compute 2D covariance, radii (using `log_threshold` derived boundary), and SH colors.
    *   **Phase 3**: Binning pass with `count_kernel`, `cub::DeviceScan`, and `sort_assign_kernel`.
    *   **Phase 4**: `rasterization_kernel` using Shared Memory cooperative loading and block-wise processing.
    *   **Phase 5**: `normalization_kernel` to compute final colors, alpha, and expected depth.
    *   Implement the C++ host function `rasterization_2dgs_wsr_tensor` to loop over cameras and launch kernels.

2.  **Update `hsplat/cuda/csrc/bindings.h`**:
    *   Add the function declaration for `rasterization_2dgs_wsr_tensor`.

3.  **Update `hsplat/cuda/csrc/ext.cpp`**:
    *   Register the new function `rasterization_2dgs_wsr` in the Pybind11 module.

4.  **Update `hsplat/cuda/_wrapper.py`**:
    *   Modify the Python wrapper to call `_C.rasterization_2dgs_wsr` when available, passing the correct tensors.

### Checklist Adherence
*   **Precision**: Accumulators in `float32`.
*   **Loop**: Host-side loop over cameras.
*   **WSR**: Implement ED and Alpha definitions as specified.
*   **Memory**: Allocate/reset `tile_counts`, `tile_write_ptr`, `final_accum` per frame.
*   **Geometry**: Calculate BBox based on `log_threshold`.
*   **Binning**: Use atomicAdd for slot reservation.
*   **Rasterization**: Shared memory batch loading.
