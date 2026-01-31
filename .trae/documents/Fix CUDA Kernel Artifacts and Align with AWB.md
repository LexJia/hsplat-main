Based on the user's detailed analysis and the provided file content, I will proceed with the following fixes to align the `naive_fast` CUDA path with the AWB/slow behavior:

1.  **Modify `hsplat/cuda/csrc/cgh_gaussians_naive.cu`**:
    *   **Disable Nyquist Clipping**: Comment out the hard clipping logic `if (abs(fx_l_offset_val) > nyquist_limit ...)` as this is the primary cause of the "black amplitude" issue. The check uses local shifted frequencies which do not directly map to the global SLM plane Nyquist limit.
    *   **Fix Evanescent Wave Handling**: Change the evanescent wave check from `fmaxf` to `continue` (skip). Specifically, check `val_sq <= 0.0f` and skip the calculation if true. This prevents "injecting fake waves" and reduces ringing artifacts.
    *   **Use `fabsf`**: Replace `abs()` with `fabsf()` for float arguments to ensure correct function overloading in CUDA.

2.  **Modify `hsplat/algorithms.py`**:
    *   **Add Circular Aperture Filter**: In `fully_analytic_cgh_gaussians_fast`, before the final IFFT, apply a circular aperture filter (low-pass filter) to the accumulated `G` (or `G_real`/`G_imag`). This replaces the hard per-pixel clipping with a proper band-limiting filter, consistent with the `ASM_parallel` implementation used in AWB.

I will **not** modify `phase_matching` logic in the CUDA kernel at this stage, as the user prioritized the first two fixes (Nyquist clipping and evanescent waves) as "hammer" fixes for the black amplitude and ringing issues.

This plan addresses the user's "hammer" fixes ① and ② directly.
