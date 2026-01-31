import torch
from torch import Tensor
#_wrapper.py : 包装器 。提供了用户友好的 Python 函数接口，处理参数预处理、类型检查、配置解析， 
# 并调用底层的 _C 模块
from ._backend import _C

# simple CUDA test function
def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.add(a, b)

### BEGIN FAST CGH FUNCTIONS

def cgh_gaussians_naive(
    fx             : torch.Tensor,
    fy             : torch.Tensor,
    fz             : torch.Tensor,
    wvl            : float,
    R              : torch.Tensor,
    A_inv_T        : torch.Tensor,
    A_det          : torch.Tensor,
    c              : torch.Tensor,
    du             : torch.Tensor,
    local_AS_shift : torch.Tensor,
    opacity        : torch.Tensor,
    color          : torch.Tensor,
    random_phases  : torch.Tensor,
    nyquist_limit  : float
) -> torch.Tensor:
    """
    - 作用 : 这里不做计算，只是将 Python 的 torch.Tensor 对象传递给底层的 _C 模块。
    - _C 来源 : 通过 _backend.py 动态加载 JIT 编译的 .so (Linux) 或 .pyd (Windows) 库。
    """
    return _C.cgh_gaussians_naive(
        fx, 
        fy, 
        fz, 
        wvl, 
        R, 
        A_inv_T, 
        A_det, 
        c, 
        du, 
        local_AS_shift,
        opacity,
        color,
        random_phases,
        nyquist_limit
    )

import math
import torch
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

# =========================================================================
#  2DGS WSR Python Fallback v8 (Radius Bucketing & Optimized)
#  - Radius Bucketing: Prevents large gaussian outliers from slowing down chunks
#  - Vectorized Offset Blocks: High throughput for splatting
#  - Robust Numerics: Scale/Det clamping, Power check
#  - Minimized Sync: Boolean masking instead of repeated nonzeros
# =========================================================================

# --- Global Cache for SH Constants ---
# Key: (device, dtype) -> (C2, C3)
_SH_CACHE = {}

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199

def _get_sh_constants(device: torch.device, dtype: torch.dtype):
    """Retrieve or create cached SH constants to avoid re-allocation."""
    key = (device, dtype)
    if key not in _SH_CACHE:
        C2 = torch.tensor([1.09254843, -1.09254843, 0.31539157, -1.09254843, 0.54627422], device=device, dtype=dtype)
        C3 = torch.tensor([-0.59004359, 2.89061144, -0.4570458, 0.37317633, -0.4570458, 1.44530572, -0.59004359], device=device, dtype=dtype)
        _SH_CACHE[key] = (C2, C3)
    return _SH_CACHE[key]

def _eval_sh_wsr_fallback(degree: int, sh: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """
    Evaluate Spherical Harmonics up to degree 3.
    """
    # Auto-adjust degree based on channel availability
    min_channels = (degree + 1) ** 2
    if sh.shape[1] < min_channels:
        effective_degree = int(math.isqrt(sh.shape[1])) - 1
        effective_degree = max(effective_degree, 0)
    else:
        effective_degree = min(degree, 3)

    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    
    # Level 0
    out = (SH_C0 * sh[:, 0])

    # Level 1
    if effective_degree >= 1:
        out = out + (-SH_C1 * y).unsqueeze(-1) * sh[:, 1] \
                  + ( SH_C1 * z).unsqueeze(-1) * sh[:, 2] \
                  + (-SH_C1 * x).unsqueeze(-1) * sh[:, 3]
    
    # Level 2 & 3
    if effective_degree >= 2:
        C2, C3 = _get_sh_constants(sh.device, sh.dtype)
        
        xx, yy, zz = x*x, y*y, z*z
        xy, yz, xz = x*y, y*z, x*z
        out = out + (C2[0] * xy).unsqueeze(-1) * sh[:, 4] \
                  + (C2[1] * yz).unsqueeze(-1) * sh[:, 5] \
                  + (C2[2] * (3.0 * zz - 1.0)).unsqueeze(-1) * sh[:, 6] \
                  + (C2[3] * xz).unsqueeze(-1) * sh[:, 7] \
                  + (C2[4] * (xx - yy)).unsqueeze(-1) * sh[:, 8]

        if effective_degree >= 3:
            out = out + (C3[0] * y * (3*xx - yy)).unsqueeze(-1) * sh[:, 9] \
                      + (C3[1] * x * y * z).unsqueeze(-1) * sh[:, 10] \
                      + (C3[2] * y * (5*zz - 1)).unsqueeze(-1) * sh[:, 11] \
                      + (C3[3] * z * (5*zz - 3)).unsqueeze(-1) * sh[:, 12] \
                      + (C3[4] * x * (5*zz - 1)).unsqueeze(-1) * sh[:, 13] \
                      + (C3[5] * z * (xx - yy)).unsqueeze(-1) * sh[:, 14] \
                      + (C3[6] * x * (xx - 3*yy)).unsqueeze(-1) * sh[:, 15]
    return out

def _quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Vectorized quaternion to rotation matrix."""
    quat = F.normalize(quat, dim=-1)
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    
    rot = torch.stack([
        1 - 2*(yy + zz),     2*(xy - wz),     2*(xz + wy),
            2*(xy + wz), 1 - 2*(xx + zz),     2*(yz - wx),
            2*(xz - wy),     2*(yz + wx), 1 - 2*(xx + yy)
    ], dim=-1).reshape(-1, 3, 3)
    return rot

# def rasterization_2dgs_wsr_python(
#     means: torch.Tensor,
#     quats: torch.Tensor,
#     scales: torch.Tensor,
#     opacities: torch.Tensor,
#     sh: torch.Tensor,
#     viewmats: torch.Tensor,
#     Ks: torch.Tensor,
#     width: int,
#     height: int,
#     sh_degree: int = 0,
#     render_mode: str = "RGB",
#     near_plane: float = 0.2,
#     far_plane: float = 200.0,
#     cfg: Optional[object] = None,
#     tile_size: int = 16,
#     wsr_mode: str = "DIR",
#     sigma: float = 1.0,
#     beta: float = 1.0,
#     r_lp: float = 3.0,
#     eps: float = 1e-8
# ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
#     """
#     Python fallback for 2DGS WSR (v8 Final).
#     Includes Radius Bucketing, Robust Numerics, and Vectorized Splatting.
#     """
#     device = means.device
#     dtype = means.dtype
#     N = means.shape[0]
#     C = viewmats.shape[0]

#     # --- 1. Parameters Setup ---
#     if scales.shape[1] == 3: scales_uv = scales[:, :2]
#     else: scales_uv = scales

#     if cfg is not None:
#         wsr_mode = getattr(cfg, "wsr_mode", wsr_mode)
#         sigma = float(getattr(cfg, "wsr_sigma", sigma))
#         beta = float(getattr(cfg, "wsr_beta", beta))
#         r_lp = float(getattr(cfg, "wsr_r_lp", r_lp))
#         wB = float(getattr(cfg, "wsr_wB", 0.0))
#         cB_val = getattr(cfg, "wsr_cB", None)
#         chunk_size = int(getattr(cfg, "wsr_chunk_size", 40000))
#         force_opacity_type = getattr(cfg, "opacity_type", None)
#     else:
#         wB = 0.0
#         cB_val = None
#         chunk_size = 40000
#         force_opacity_type = None

#     if cB_val is None: cB = torch.zeros(3, device=device, dtype=dtype)
#     else: cB = torch.as_tensor(cB_val, device=device, dtype=dtype).view(3)
    
#     # Constants
#     r_lp_sq = r_lp * r_lp
#     log_threshold = math.log(0.05) 
    
#     # Outputs
#     render_colors = torch.zeros((C, height, width, 3), device=device, dtype=dtype)
#     render_alpha = torch.zeros((C, height, width, 1), device=device, dtype=dtype)
    
#     need_D = render_mode == "D" or ("+D" in render_mode)
#     need_ED = render_mode == "ED" or ("+ED" in render_mode)
#     calc_depth = need_D or need_ED

#     render_depth_map = torch.zeros((C, height, width, 1), device=device, dtype=dtype) if need_D else None
#     render_ed_map = torch.zeros((C, height, width, 1), device=device, dtype=dtype) if need_ED else None
    
#     meta = {"alpha": render_alpha}
#     if need_D: meta["D"] = render_depth_map
#     if need_ED: meta["ED"] = render_ed_map

#     # Cache for grid offsets: Key = (radius, device)
#     offset_cache = {}
    
#     # Optimization: Process gaussians in radius buckets to avoid outliers slowing down small ones
#     RADIUS_BUCKETS = [3, 6, 10, 15, 20]
#     OFFSET_BLOCK_SIZE = 64

#     # --- 2. Precompute 3D Covariances ---
#     rot_mats = _quat_to_rotmat(quats) # [N, 3, 3]
#     r1 = rot_mats[:, :, 0]
#     r2 = rot_mats[:, :, 1]
    
#     # Robust Scales: abs() and clamp to avoid negative/zero issues
#     sx = scales_uv[:, 0].abs().clamp(min=1e-8)
#     sy = scales_uv[:, 1].abs().clamp(min=1e-8)
    
#     v1 = r1 * sx.unsqueeze(-1)
#     v2 = r2 * sy.unsqueeze(-1)
    
#     Sigma_3D_all = torch.bmm(v1.unsqueeze(2), v1.unsqueeze(1)) + \
#                    torch.bmm(v2.unsqueeze(2), v2.unsqueeze(1))

#     # --- 3. Per-Camera Rendering ---
#     for c in range(C):
#         viewmat = viewmats[c]
#         K = Ks[c]
#         fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

#         R_view = viewmat[:3, :3]
#         t_view = viewmat[:3, 3]
#         cam_center_w = -(R_view.T @ t_view)

#         means_c = (means @ R_view.T) + t_view
#         z_vals = means_c[:, 2]

#         # Frustum Culling
#         mask = (z_vals > near_plane) & (z_vals < far_plane)
#         valid_ids = mask.nonzero(as_tuple=False).flatten()
#         if valid_ids.numel() == 0: continue

#         # Smart Opacity Check (Once per camera)
#         if force_opacity_type == "prob":
#             is_prob_range = True
#         elif force_opacity_type == "logit":
#             is_prob_range = False
#         else:
#             curr_opacities = opacities[valid_ids]
#             mn = curr_opacities.amin().item()
#             mx = curr_opacities.amax().item()
#             is_prob_range = (mn >= 0.0) and (mx <= 1.0)

#         # Accumulators
#         flat_num = torch.zeros((height * width, 3), device=device, dtype=dtype)
#         flat_den = torch.zeros((height * width, 1), device=device, dtype=dtype)
#         flat_depth = torch.zeros((height * width, 1), device=device, dtype=dtype) if calc_depth else None

#         # --- 4. Chunk Processing ---
#         for s in range(0, valid_ids.numel(), chunk_size):
#             chunk_indices = valid_ids[s : s + chunk_size]
            
#             # --- (A) Project Everything in Chunk First ---
#             # This allows us to calculate radii for everything and then bucket
            
#             # Cov Projection
#             sig_3d_chunk = Sigma_3D_all[chunk_indices]
#             M_chunk = chunk_indices.shape[0]
            
#             R_v_exp = R_view.unsqueeze(0).expand(M_chunk, -1, -1)
#             Sigma_cam = torch.bmm(torch.bmm(R_v_exp, sig_3d_chunk), R_v_exp.transpose(1, 2))

#             z_c = means_c[chunk_indices, 2]
#             x_c = means_c[chunk_indices, 0]
#             y_c = means_c[chunk_indices, 1]
#             inv_z = 1.0 / (z_c + 1e-6)
#             inv_z2 = inv_z * inv_z

#             u = fx * x_c * inv_z + cx
#             v = fy * y_c * inv_z + cy

#             # Screen Culling (Margin 32)
#             in_screen_mask = (u >= -32) & (u < width + 32) & (v >= -32) & (v < height + 32)
            
#             valid_in_chunk_idx = in_screen_mask.nonzero(as_tuple=False).flatten()
#             if valid_in_chunk_idx.numel() == 0: continue
            
#             # Filter Chunk Data
#             active_ids = chunk_indices[valid_in_chunk_idx] # Original Gaussian IDs
#             Sigma_cam = Sigma_cam[valid_in_chunk_idx]
#             z_c = z_c[valid_in_chunk_idx]
#             inv_z = inv_z[valid_in_chunk_idx]
#             inv_z2 = inv_z2[valid_in_chunk_idx]
#             x_c = x_c[valid_in_chunk_idx]
#             y_c = y_c[valid_in_chunk_idx]
#             u = u[valid_in_chunk_idx]
#             v = v[valid_in_chunk_idx]
            
#             # Jacobian & Cov2D
#             J_00, J_11 = fx * inv_z, fy * inv_z
#             J_02, J_12 = -fx * x_c * inv_z2, -fy * y_c * inv_z2

#             cov_xx, cov_xy, cov_xz = Sigma_cam[:,0,0], Sigma_cam[:,0,1], Sigma_cam[:,0,2]
#             cov_yy, cov_yz, cov_zz = Sigma_cam[:,1,1], Sigma_cam[:,1,2], Sigma_cam[:,2,2]

#             cov2d_00 = (J_00*cov_xx + J_02*cov_xz)*J_00 + (J_00*cov_xz + J_02*cov_zz)*J_02
#             cov2d_01 = (J_00*cov_xy + J_02*cov_yz)*J_11 + (J_00*cov_xz + J_02*cov_zz)*J_12
#             cov2d_11 = (J_11*cov_yy + J_12*cov_yz)*J_11 + (J_11*cov_yz + J_12*cov_zz)*J_12

#             # Low-Pass
#             cov2d_00 += r_lp_sq
#             cov2d_11 += r_lp_sq

#             # Calculate Radius for ALL active points
#             trace = cov2d_00 + cov2d_11
#             det_cov = cov2d_00 * cov2d_11 - cov2d_01 * cov2d_01
            
#             # Robust Sqrt
#             term = torch.sqrt(torch.clamp(trace*trace - 4*det_cov, min=0.0))
#             lambda_max = (trace + term) / 2.0
            
#             # Per-Gaussian Radius
#             radii = torch.ceil(3.0 * torch.sqrt(lambda_max))
#             radii = torch.clamp(radii, min=math.ceil(r_lp), max=20).int()

#             # Conic Inverse
#             det_cov = det_cov.clamp(min=1e-12) # Robust clamp
#             inv_det = 1.0 / det_cov
#             conic_a = cov2d_11 * inv_det
#             conic_b = -cov2d_01 * inv_det
#             conic_c = cov2d_00 * inv_det

#             # Opacity & Color (Pre-calculate for chunk)
#             raw_opa = opacities[active_ids]
#             alpha = raw_opa if is_prob_range else torch.sigmoid(raw_opa)
#             alpha = alpha.clamp(0.0, 1.0)

#             if wsr_mode == "EXP":
#                 w_d = torch.exp(-sigma * (z_c ** beta))
#             elif wsr_mode == "LC":
#                 w_d = torch.clamp(1.0 - sigma * z_c, min=0.0)
#             else:
#                 w_d = torch.ones_like(z_c)
#             base_w = alpha * w_d
            
#             if sh.shape[1] == 1 or sh_degree == 0:
#                 col = sh[active_ids, 0, :] * SH_C0 + 0.5
#             else:
#                 view_dirs = F.normalize(means[active_ids] - cam_center_w.unsqueeze(0), dim=-1)
#                 col = _eval_sh_wsr_fallback(sh_degree, sh[active_ids], view_dirs)
#                 col = col + 0.5
#             col = torch.clamp(col, min=0.0)

#             # Int32 Centers
#             u0 = torch.floor(u).to(torch.int32)
#             v0 = torch.floor(v).to(torch.int32)

#             # --- (B) Bucketed Processing ---
#             prev_r_limit = 0
#             for r_limit in RADIUS_BUCKETS:
#                 # Select gaussians in this radius range
#                 # If r_limit is 20 (last bucket), include everything <= 20 (already clamped)
#                 bucket_mask = (radii <= r_limit) & (radii > prev_r_limit)
                
#                 # Check if bucket is empty (Fast sync-free check via shape)
#                 bucket_indices = bucket_mask.nonzero(as_tuple=False).flatten()
#                 if bucket_indices.numel() == 0:
#                     prev_r_limit = r_limit
#                     continue
                
#                 # Subset Bucket Data
#                 b_u0 = u0[bucket_indices]
#                 b_v0 = v0[bucket_indices]
#                 b_u = u[bucket_indices]
#                 b_v = v[bucket_indices]
#                 b_ca = conic_a[bucket_indices]
#                 b_cb = conic_b[bucket_indices]
#                 b_cc = conic_c[bucket_indices]
#                 b_base_w = base_w[bucket_indices]
#                 b_col = col[bucket_indices]
#                 b_z = z_c[bucket_indices] if calc_depth else None
                
#                 # Get Cached Offsets for this Radius
#                 cache_key = (r_limit, device)
#                 if cache_key not in offset_cache:
#                     dy_range = torch.arange(-r_limit, r_limit + 1, device=device, dtype=torch.int32)
#                     dx_range = torch.arange(-r_limit, r_limit + 1, device=device, dtype=torch.int32)
#                     grid_y, grid_x = torch.meshgrid(dy_range, dx_range, indexing='ij')
#                     offset_cache[cache_key] = (grid_x.flatten(), grid_y.flatten())
                
#                 offsets_x, offsets_y = offset_cache[cache_key]
#                 total_offsets = offsets_x.shape[0]

#                 # Splatting Loop (Vectorized Blocks)
#                 for start_k in range(0, total_offsets, OFFSET_BLOCK_SIZE):
#                     end_k = min(start_k + OFFSET_BLOCK_SIZE, total_offsets)
#                     ox_batch = offsets_x[start_k:end_k]
#                     oy_batch = offsets_y[start_k:end_k]

#                     # Broadcast [M, 1] + [1, B]
#                     ui_batch = b_u0.unsqueeze(1) + ox_batch.unsqueeze(0)
#                     vi_batch = b_v0.unsqueeze(1) + oy_batch.unsqueeze(0)
                    
#                     in_bound_mask = (ui_batch >= 0) & (ui_batch < width) & \
#                                     (vi_batch >= 0) & (vi_batch < height)
                    
#                     active_indices = in_bound_mask.nonzero(as_tuple=False)
#                     if active_indices.shape[0] == 0: continue

#                     g_idx = active_indices[:, 0]
#                     o_idx = active_indices[:, 1]
                    
#                     ui_a = ui_batch[g_idx, o_idx]
#                     vi_a = vi_batch[g_idx, o_idx]
                    
#                     du = (ui_a.to(dtype) + 0.5) - b_u[g_idx]
#                     dv = (vi_a.to(dtype) + 0.5) - b_v[g_idx]
                    
#                     ca, cb, cc = b_ca[g_idx], b_cb[g_idx], b_cc[g_idx]
                    
#                     power = -0.5 * (ca * du * du + 2.0 * cb * du * dv + cc * dv * dv)
#                     power = torch.minimum(power, torch.zeros_like(power)) # Clamp
                    
#                     keep_mask = power > log_threshold
                    
#                     # Use Boolean Masking (No Second Nonzero)
#                     g_val = torch.exp(power[keep_mask])
#                     valid_g_idx = g_idx[keep_mask] # Map to bucket local index
                    
#                     # Indices for accumulation
#                     # Need to filter ui_a/vi_a with keep_mask
#                     final_ui = ui_a[keep_mask]
#                     final_vi = vi_a[keep_mask]
                    
#                     pix_idx = (final_vi.long() * width + final_ui.long())
#                     weight = b_base_w[valid_g_idx] * g_val
                    
#                     w_col = b_col[valid_g_idx] * weight.unsqueeze(-1)
#                     flat_num.index_add_(0, pix_idx, w_col)
#                     flat_den.index_add_(0, pix_idx, weight.unsqueeze(-1))
                    
#                     if flat_depth is not None:
#                         w_depth = b_z[valid_g_idx].unsqueeze(-1) * weight.unsqueeze(-1)
#                         flat_depth.index_add_(0, pix_idx, w_depth)

#                 prev_r_limit = r_limit

#         # --- 5. Finalize Camera ---
#         denom = flat_den + wB + eps
#         out_flat = (flat_num + wB * cB.view(1, 3)) / denom
#         alpha_flat = flat_den / denom

#         render_colors[c] = out_flat.view(height, width, 3)
#         render_alpha[c] = alpha_flat.view(height, width, 1)
        
#         if flat_depth is not None:
#             # Shared Expected Depth Map
#             ed_map = (flat_depth / (flat_den + eps)).view(height, width, 1)
#             if need_D: render_depth_map[c] = ed_map
#             if need_ED: render_ed_map[c] = ed_map

#     return render_colors, meta

# def rasterization_2dgs_wsr(
#     means: torch.Tensor,
#     quats: torch.Tensor,
#     scales: torch.Tensor,
#     opacities: torch.Tensor,
#     sh: torch.Tensor,
#     viewmats: torch.Tensor,
#     Ks: torch.Tensor,
#     width: int,
#     height: int,
#     sh_degree: int = 0,
#     render_mode: str = "RGB",
#     near_plane: float = 0.2,
#     far_plane: float = 200.0,
#     cfg: Optional[object] = None,
#     tile_size: int = 16,
#     wsr_mode: str = "DIR",
#     sigma: float = 1.0,
#     beta: float = 1.0,
#     r_lp: float = 3.0,
#     eps: float = 1e-8
# ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    
#     # Try to load CUDA
#     if not hasattr(_C, "rasterization_2dgs_wsr"):
#         print("Warning: CUDA rasterization_2dgs_wsr not found. Using Python fallback.")
#         return rasterization_2dgs_wsr_python(
#             means, quats, scales, opacities, sh, viewmats, Ks, width, height,
#             sh_degree, render_mode, near_plane, far_plane, cfg, tile_size,
#             wsr_mode, sigma, beta, r_lp, eps
#         )

#     # 1. Parse Config
#     if cfg is not None:
#         wsr_mode = getattr(cfg, "wsr_mode", wsr_mode)
#         sigma = float(getattr(cfg, "wsr_sigma", sigma))
#         beta = float(getattr(cfg, "wsr_beta", beta))
#         r_lp = float(getattr(cfg, "wsr_r_lp", r_lp))
#         wB = float(getattr(cfg, "wsr_wB", 0.0))
#         cB_val = getattr(cfg, "wsr_cB", None)
#         force_opacity_type = getattr(cfg, "opacity_type", None)
#     else:
#         wB = 0.0
#         cB_val = None
#         force_opacity_type = None

#     if cB_val is None: 
#         cB = torch.zeros(3, device=means.device, dtype=means.dtype)
#     else: 
#         cB = torch.as_tensor(cB_val, device=means.device, dtype=means.dtype).view(3)

#     # 2. Mode Mapping
#     wsr_mode_map = {"DIR": 0, "EXP": 1, "LC": 2}
#     wsr_mode_int = wsr_mode_map.get(wsr_mode, 0)

#     # 3. Opacity Type Logic
#     opacity_type_int = 0 # Default sigmoid
#     if force_opacity_type == "prob":
#         opacity_type_int = 1
#     elif force_opacity_type == "logit":
#         opacity_type_int = 0
#     else:
#         # Auto-detect from range
#         if opacities.numel() > 0:
#             mn = opacities.min().item()
#             mx = opacities.max().item()
#             if mn >= 0.0 and mx <= 1.0:
#                 opacity_type_int = 1
#             else:
#                 opacity_type_int = 0
#         else:
#             opacity_type_int = 0

#     log_threshold = math.log(0.05)

#     # 4. Prepare Inputs
#     if scales.shape[1] == 3:
#         scales_uv = scales[:, :2].contiguous()
#     else:
#         scales_uv = scales.contiguous()
    
#     means = means.contiguous()
#     quats = quats.contiguous()
#     opacities = opacities.contiguous()
#     sh = sh.contiguous()
#     viewmats = viewmats.contiguous()
#     Ks = Ks.contiguous()

#     # 5. Call CUDA
#     render_colors, render_alphas, render_depths = _C.rasterization_2dgs_wsr(
#         means, quats, scales_uv, opacities, sh, viewmats, Ks,
#         width, height, sh_degree, near_plane, far_plane,
#         log_threshold, sigma, beta, r_lp, wsr_mode_int, opacity_type_int,
#         wB, cB
#     )

#     # 6. Meta
#     meta = {"alpha": render_alphas}
    
#     need_D = render_mode == "D" or ("+D" in render_mode)
#     need_ED = render_mode == "ED" or ("+ED" in render_mode)
    
#     if need_D: meta["D"] = render_depths
#     if need_ED: meta["ED"] = render_depths

#     return render_colors, meta