# Phase Hologram Optimization Plan

Based on your expert diagnosis and my code analysis, I have identified the following action plan. You are likely correct that the "Fast Rasterization" (Algorithm 4) implementation corresponds to `rasterization_2dgs_wsr.cu` (Wavefront Splatting Rasterization), which currently seems to be used for RGB ground truth but has the "Vertical Tearing" issue you observed.

## 1. Vertical Streaks Diagnosis & Fix (Highest Priority)
**Analysis:** 
- I analyzed `hsplat/cuda/csrc/rasterization_2dgs_wsr.cu`. It uses `atomicAdd` in `count_kernel` and `sort_assign_kernel` for tile binning. 
- The `rasterization_kernel` accumulates per-pixel without atomics, which is generally safe, but the binning phase (`tile_instance_list`) relies on correct atomic indexing.
- **Your Insight:** You mentioned a specific index calculation error or race condition in the vertical block processing.
- **Action:** 
  - I will gratefully accept your help to locate the specific index error in the CUDA snippet. Please provide the details or point me to the specific lines.
  - Once identified, I will apply the fix to `rasterization_2dgs_wsr.cu`.

## 2. Implement Random Phase (Diffuser)
**Analysis:**
- The current `cgh_gaussians_naive.cu` (used by `naive_fast`) **does not** implement random phase injection, leading to the "Visible Object Amplitude" and strong zero-order light you described.
- `alpha_wave_blending` (Python) supports it, but the fast CUDA path does not.
- **Action:**
  - I will modify `hsplat/cuda/csrc/cgh_gaussians_naive.cu` to accept a `random_sigma` parameter.
  - I will add a CUDA device function to generate or apply a pre-computed random phase `exp(1j * phi)` to each Gaussian's contribution.
  - I will update the Python wrapper `_wrapper.py` and `algorithms.py` to pass this parameter.

## 3. Aliasing & Sampling Correction
**Analysis:**
- The `pixel_pitch` of 8um with the current focal length/FOV causes aliasing in the Fresnel lens term (edges).
- **Action:**
  - I will verify the `pixel_pitch` setting in `hsplat/main.py`.
  - I will recommend (or set, if you approve) a check to limit the FOV or increase the focal length based on the Nyquist limit: $R_{max} < \frac{\lambda f}{2 \Delta p}$.

## 4. Amplitude-Phase Encoding
**Analysis:**
- The current output takes `angle(wavefront)` directly.
- **Action:**
  - I will check the `save_results` function in `main.py` and ensure we can support Double Phase or GS iteration if needed, though this is a secondary algorithmic choice.

**Next Step:** Please proceed with your offer to point out the specific CUDA index error in the vertical streak issue. I am ready to fix it.