#if 0
#include "bindings.h"
#include <cub/cub.cuh>
#include <cuda_runtime.h>

namespace hsplat {

// =========================================================================================
// Constants & Types
// =========================================================================================

constexpr int TILE_SIZE = 16;
constexpr int BLOCK_X = 16;
constexpr int BLOCK_Y = 16;
constexpr int WARP_SIZE = 32;

// Shared memory batch size for rasterization
constexpr int SHMEM_BATCH_SIZE = 32; 

// Industrial-grade checklist: Accumulators must be float32
struct Accumulator {
    float3 rgb;
    float den;
    float depth_num;
};

// Compact storage for geometric parameters needed during rasterization
struct GaussianData {
    float2 uv;      // Screen coordinates
    float3 conic;   // Conic parameters (a, b, c)
    float3 color;   // RGB color
    float opacity;  // base_w
    float depth;    // z-depth
};

// =========================================================================================
// Math Helpers
// =========================================================================================

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float3 transform_point_4x3(const float3& p, const float* viewmat) {
    // viewmat is 4x4 row-major, but we only use 4x3 part (R | t) assuming last row is [0,0,0,1]
    // Actually PyTorch tensors are contiguous, standard is row-major.
    // viewmat: [4, 4]
    float3 res;
    res.x = viewmat[0] * p.x + viewmat[1] * p.y + viewmat[2] * p.z + viewmat[3];
    res.y = viewmat[4] * p.x + viewmat[5] * p.y + viewmat[6] * p.z + viewmat[7];
    res.z = viewmat[8] * p.x + viewmat[9] * p.y + viewmat[10] * p.z + viewmat[11];
    return res;
}

__device__ __forceinline__ float3 mat3_vec3_mul(const float* R, const float3& v) {
    return {
        R[0] * v.x + R[1] * v.y + R[2] * v.z,
        R[3] * v.x + R[4] * v.y + R[5] * v.z,
        R[6] * v.x + R[7] * v.y + R[8] * v.z
    };
}

// SH Evaluation (Degree 0-3)
__device__ float3 eval_sh(int degree, const float* sh, const float3& dir) {
    // SH Constants
    constexpr float SH_C0 = 0.28209479177387814f;
    constexpr float SH_C1 = 0.4886025119029199f;
    constexpr float SH_C2[] = {1.09254843f, -1.09254843f, 0.31539157f, -1.09254843f, 0.54627422f};
    constexpr float SH_C3[] = {-0.59004359f, 2.89061144f, -0.4570458f, 0.37317633f, -0.4570458f, 1.44530572f, -0.59004359f};

    float3 result = {sh[0] * SH_C0, sh[1] * SH_C0, sh[2] * SH_C0};

    if (degree > 0) {
        float x = dir.x, y = dir.y, z = dir.z;
        // Level 1
        float d1[3] = {-SH_C1 * y, SH_C1 * z, -SH_C1 * x};
        for (int i = 0; i < 3; ++i) {
            result.x += d1[i] * sh[(i + 1) * 3 + 0];
            result.y += d1[i] * sh[(i + 1) * 3 + 1];
            result.z += d1[i] * sh[(i + 1) * 3 + 2];
        }

        if (degree > 1) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            // Level 2
            float d2[5] = {SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (3.0f * zz - 1.0f), SH_C2[3] * xz, SH_C2[4] * (xx - yy)};
            for (int i = 0; i < 5; ++i) {
                result.x += d2[i] * sh[(i + 4) * 3 + 0];
                result.y += d2[i] * sh[(i + 4) * 3 + 1];
                result.z += d2[i] * sh[(i + 4) * 3 + 2];
            }

            if (degree > 2) {
                // Level 3
                float d3[7] = {
                    SH_C3[0] * y * (3 * xx - yy),
                    SH_C3[1] * x * y * z,
                    SH_C3[2] * y * (5 * zz - 1),
                    SH_C3[3] * z * (5 * zz - 3),
                    SH_C3[4] * x * (5 * zz - 1),
                    SH_C3[5] * z * (xx - yy),
                    SH_C3[6] * x * (xx - 3 * yy)
                };
                for (int i = 0; i < 7; ++i) {
                    result.x += d3[i] * sh[(i + 9) * 3 + 0];
                    result.y += d3[i] * sh[(i + 9) * 3 + 1];
                    result.z += d3[i] * sh[(i + 9) * 3 + 2];
                }
            }
        }
    }
    return {result.x + 0.5f, result.y + 0.5f, result.z + 0.5f};
}

// =========================================================================================
// Phase 2: Geometry Preprocess Kernel
// =========================================================================================

__global__ void preprocess_kernel(
    const int N,
    const float* __restrict__ means,      // [N, 3]
    const float* __restrict__ quats,      // [N, 4]
    const float* __restrict__ scales,     // [N, 2] or [N, 3]
    const float* __restrict__ opacities,  // [N]
    const float* __restrict__ sh,         // [N, K, 3]
    const float* __restrict__ viewmat,    // [4, 4]
    const float* __restrict__ K,          // [3, 3]
    const int width,
    const int height,
    const int sh_degree,
    const int sh_channels,
    const float near_plane,
    const float far_plane,
    const float log_threshold,
    const float wsr_sigma,
    const float wsr_beta,
    const float wsr_r_lp,
    const int wsr_mode, // 0: DIR, 1: EXP, 2: LC
    const int opacity_type, // 0: sigmoid, 1: prob, 2: logit
    GaussianData* __restrict__ geom_params,
    int* __restrict__ tile_radii, // To store radius for binning check
    int4* __restrict__ tile_rects // min_x, max_x, min_y, max_y (in tiles)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // 1. Transform Point
    float3 p_world = {means[idx * 3 + 0], means[idx * 3 + 1], means[idx * 3 + 2]};
    // View matrix: R is top-left 3x3, t is top-right column. 
    // PyTorch viewmats are usually world-to-camera.
    // Assume standard 4x4 row-major layout
    float3 p_cam = transform_point_4x3(p_world, viewmat);
    
    // Frustum Culling (Z)
    if (p_cam.z < near_plane || p_cam.z > far_plane) {
        tile_radii[idx] = 0;
        return;
    }

    // 2. Project 3D Covariance
    // Quat to Rot
    float4 q = {quats[idx * 4 + 0], quats[idx * 4 + 1], quats[idx * 4 + 2], quats[idx * 4 + 3]};
    float r = rsqrtf(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
    q.x *= r; q.y *= r; q.z *= r; q.w *= r;

    // R matrix columns
    float3 r1 = {1 - 2*(q.y*q.y + q.z*q.z), 2*(q.x*q.y + q.w*q.z), 2*(q.x*q.z - q.w*q.y)};
    float3 r2 = {2*(q.x*q.y - q.w*q.z), 1 - 2*(q.x*q.x + q.z*q.z), 2*(q.y*q.z + q.w*q.x)};
    // float3 r3 = ... (not needed for 2DGS scales)
    
    // Scales
    float sx = scales[idx * 2 + 0]; // Assume 2D scales for 2DGS
    float sy = scales[idx * 2 + 1];
    
    // 3D Covariance Vectors
    float3 v1 = {r1.x * sx, r1.y * sx, r1.z * sx};
    float3 v2 = {r2.x * sy, r2.y * sy, r2.z * sy};

    // Sigma_3D = v1*v1^T + v2*v2^T
    // We need Sigma_cam = R_view * Sigma_3D * R_view^T
    // Let t1 = R_view * v1, t2 = R_view * v2
    // Sigma_cam = t1*t1^T + t2*t2^T
    
    float R_view[9] = {
        viewmat[0], viewmat[1], viewmat[2],
        viewmat[4], viewmat[5], viewmat[6],
        viewmat[8], viewmat[9], viewmat[10]
    };

    float3 t1 = mat3_vec3_mul(R_view, v1);
    float3 t2 = mat3_vec3_mul(R_view, v2);

    float cov3d[6] = {
        t1.x*t1.x + t2.x*t2.x, // xx
        t1.x*t1.y + t2.x*t2.y, // xy
        t1.x*t1.z + t2.x*t2.z, // xz
        t1.y*t1.y + t2.y*t2.y, // yy
        t1.y*t1.z + t2.y*t2.z, // yz
        t1.z*t1.z + t2.z*t2.z  // zz
    };

    // Jacobian
    float fx = K[0], fy = K[4], cx = K[2], cy = K[5];
    float inv_z = 1.0f / (p_cam.z + 1e-6f);
    float inv_z2 = inv_z * inv_z;
    
    float J00 = fx * inv_z;
    float J02 = -fx * p_cam.x * inv_z2;
    float J11 = fy * inv_z;
    float J12 = -fy * p_cam.y * inv_z2;

    // Cov2D
    // cov2d_00 = (J00*cov_xx + J02*cov_xz)*J00 + (J00*cov_xz + J02*cov_zz)*J02
    float cov2d_00 = (J00*cov3d[0] + J02*cov3d[2])*J00 + (J00*cov3d[2] + J02*cov3d[5])*J02;
    float cov2d_01 = (J00*cov3d[1] + J02*cov3d[4])*J11 + (J00*cov3d[2] + J02*cov3d[5])*J12;
    float cov2d_11 = (J11*cov3d[3] + J12*cov3d[4])*J11 + (J11*cov3d[4] + J12*cov3d[5])*J12;

    // Low Pass Filter
    float r_lp_sq = wsr_r_lp * wsr_r_lp;
    cov2d_00 += r_lp_sq;
    cov2d_11 += r_lp_sq;

    // 3. Conic & Radius
    float det = cov2d_00 * cov2d_11 - cov2d_01 * cov2d_01;
    if (det <= 1e-12f) {
        tile_radii[idx] = 0;
        return;
    }
    
    float inv_det = 1.0f / det;
    float3 conic = {cov2d_11 * inv_det, -cov2d_01 * inv_det, cov2d_00 * inv_det};
    
    float trace = cov2d_00 + cov2d_11;
    float term = sqrtf(fmaxf(trace*trace - 4.0f*det, 0.0f));
    float lambda_max = (trace + term) * 0.5f;
    
    // Radius calculation based on log_threshold
    // power = -0.5 * d^2 / lambda_max > log_threshold
    // d^2 < -2 * log_threshold * lambda_max
    // d < sqrt(-2 * log_threshold) * sqrt(lambda_max)
    float radius_mult = sqrtf(fmaxf(-2.0f * log_threshold, 0.0f));
    float radius = ceilf(radius_mult * sqrtf(lambda_max));
    int i_radius = (int)radius;

    // Screen Coords
    float u = fx * p_cam.x * inv_z + cx;
    float v = fy * p_cam.y * inv_z + cy;

    // Screen Culling (Simple Margin)
    if (u + radius < 0 || u - radius >= width || v + radius < 0 || v - radius >= height) {
        tile_radii[idx] = 0;
        return;
    }

    // 4. Color & Opacity
    float3 color_val;
    if (sh_degree > 0 && sh_channels >= 3) {
        // View dir in world space
        float3 cam_center = {
            -(viewmat[0]*viewmat[3] + viewmat[4]*viewmat[7] + viewmat[8]*viewmat[11]),
            -(viewmat[1]*viewmat[3] + viewmat[5]*viewmat[7] + viewmat[9]*viewmat[11]),
            -(viewmat[2]*viewmat[3] + viewmat[6]*viewmat[7] + viewmat[10]*viewmat[11])
        };
        float3 dir = {p_world.x - cam_center.x, p_world.y - cam_center.y, p_world.z - cam_center.z};
        float len = sqrtf(dir.x*dir.x + dir.y*dir.y + dir.z*dir.z);
        dir.x /= len; dir.y /= len; dir.z /= len;
        
        color_val = eval_sh(sh_degree, sh + idx * sh_channels * 3, dir);
    } else {
        color_val = {sh[idx*sh_channels*3 + 0]*0.2820948f + 0.5f, 
                     sh[idx*sh_channels*3 + 1]*0.2820948f + 0.5f, 
                     sh[idx*sh_channels*3 + 2]*0.2820948f + 0.5f};
    }
    color_val.x = fmaxf(color_val.x, 0.0f);
    color_val.y = fmaxf(color_val.y, 0.0f);
    color_val.z = fmaxf(color_val.z, 0.0f);

    float alpha = opacities[idx];
    if (opacity_type == 0) alpha = sigmoid(alpha); // sigmoid
    // 1 is prob (pass through)
    // 2 is logit (same as 0?) No, usually sigmoid. 
    // Python code: "is_prob_range = True/False".
    
    float w_d = 1.0f;
    if (wsr_mode == 1) { // EXP
        w_d = expf(-wsr_sigma * powf(p_cam.z, wsr_beta));
    } else if (wsr_mode == 2) { // LC
        w_d = fmaxf(1.0f - wsr_sigma * p_cam.z, 0.0f);
    }
    float base_w = alpha * w_d;

    // 5. Write Output
    geom_params[idx] = {
        {u, v},
        conic,
        color_val,
        base_w,
        p_cam.z
    };
    tile_radii[idx] = i_radius;

    // Compute Tile Range
    int min_x = max(0, (int)((u - radius) / TILE_SIZE));
    int max_x = min((width + TILE_SIZE - 1) / TILE_SIZE - 1, (int)((u + radius) / TILE_SIZE));
    int min_y = max(0, (int)((v - radius) / TILE_SIZE));
    int max_y = min((height + TILE_SIZE - 1) / TILE_SIZE - 1, (int)((v + radius) / TILE_SIZE));

    tile_rects[idx] = {min_x, max_x, min_y, max_y};
}

// =========================================================================================
// Phase 3: Binning Kernels
// =========================================================================================

__global__ void count_kernel(
    const int N,
    const int* __restrict__ tile_radii,
    const int4* __restrict__ tile_rects,
    int* __restrict__ tile_counts,
    const int tiles_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (tile_radii[idx] <= 0) return;

    int4 rect = tile_rects[idx];
    for (int y = rect.z; y <= rect.w; ++y) {
        for (int x = rect.x; x <= rect.y; ++x) {
            int tile_id = y * tiles_w + x;
            atomicAdd(&tile_counts[tile_id], 1);
        }
    }
}

__global__ void sort_assign_kernel(
    const int N,
    const int* __restrict__ tile_radii,
    const int4* __restrict__ tile_rects,
    const int* __restrict__ tile_offsets,
    int* __restrict__ tile_write_ptr,
    int* __restrict__ tile_instance_list,
    const int tiles_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    if (tile_radii[idx] <= 0) return;

    int4 rect = tile_rects[idx];
    for (int y = rect.z; y <= rect.w; ++y) {
        for (int x = rect.x; x <= rect.y; ++x) {
            int tile_id = y * tiles_w + x;
            int offset = tile_offsets[tile_id];
            int slot = atomicAdd(&tile_write_ptr[tile_id], 1);
            tile_instance_list[offset + slot] = idx;
        }
    }
}

// =========================================================================================
// Phase 4: Rasterization Kernel
// =========================================================================================

__global__ void rasterization_kernel(
    const int tiles_w,
    const int tiles_h,
    const int width,
    const int height,
    const int* __restrict__ tile_offsets,
    const int* __restrict__ tile_instance_list,
    const GaussianData* __restrict__ geom_params,
    const float log_threshold,
    float* __restrict__ accum_rgb,   // [H*W*3] or [H*W] x3? Let's use interleaved for RGB but separated for den/depth?
                                     // Actually SoA is best: R[N], G[N], B[N], Den[N], Depth[N].
                                     // But typical is RGB interleaved. Let's stick to RGB interleaved for color, but separate arrays for others.
                                     // Wait, SoA for RGB is R, G, B planes.
                                     // Let's use: float* acc_r, float* acc_g, float* acc_b, float* acc_den, float* acc_depth.
    float* __restrict__ accum_den,
    float* __restrict__ accum_depth
) {
    // 1. Init
    int tile_x = blockIdx.x;
    int tile_y = blockIdx.y;
    
    // Pixel coordinates
    int px = tile_x * TILE_SIZE + threadIdx.x;
    int py = tile_y * TILE_SIZE + threadIdx.y;
    int pix_idx = py * width + px;
    bool inside = (px < width && py < height);

    int tile_id = tile_y * tiles_w + tile_x;
    int range_start = tile_offsets[tile_id];
    int range_end = tile_offsets[tile_id + 1]; // Use offsets array size + 1
    int count = range_end - range_start;

    // Accumulators
    float3 acc_color = {0.0f, 0.0f, 0.0f};
    float acc_d = 0.0f;
    float acc_dep = 0.0f;

    // Shared Memory
    __shared__ GaussianData batch_data[SHMEM_BATCH_SIZE];

    // 2. Loop over batches
    for (int i = 0; i < count; i += SHMEM_BATCH_SIZE) {
        int batch_count = min(SHMEM_BATCH_SIZE, count - i);
        
        // Cooperative Load
        int tid = threadIdx.y * TILE_SIZE + threadIdx.x; // 0..255
        if (tid < batch_count) {
            int g_idx = tile_instance_list[range_start + i + tid];
            batch_data[tid] = geom_params[g_idx];
        }
        __syncthreads();

        // Process Batch
        if (inside) {
            for (int j = 0; j < batch_count; ++j) {
                const GaussianData& g = batch_data[j];
                
                float du = px - g.uv.x + 0.5f;
                float dv = py - g.uv.y + 0.5f;
                
                float power = -0.5f * (g.conic.x * du * du + 2.0f * g.conic.y * du * dv + g.conic.z * dv * dv);
                power = fminf(power, 0.0f);
                
                if (power > log_threshold) {
                    float weight = __expf(power);
                    float w = g.opacity * weight;
                    
                    acc_color.x += g.color.x * w;
                    acc_color.y += g.color.y * w;
                    acc_color.z += g.color.z * w;
                    acc_d += w;
                    acc_dep += g.depth * w;
                }
            }
        }
        __syncthreads();
    }

    // 3. Write Output (SoA)
    if (inside) {
        // RGB interleaved or planar?
        // Let's use interleaved RGB for compatibility with normalization, 
        // BUT separate Den/Depth to avoid padding issues.
        // Actually, let's use explicit indices.
        accum_rgb[pix_idx * 3 + 0] = acc_color.x;
        accum_rgb[pix_idx * 3 + 1] = acc_color.y;
        accum_rgb[pix_idx * 3 + 2] = acc_color.z;
        accum_den[pix_idx] = acc_d;
        accum_depth[pix_idx] = acc_dep;
    }
}

// =========================================================================================
// Phase 5: Normalization Kernel
// =========================================================================================

__global__ void normalization_kernel(
    const int width,
    const int height,
    const float* __restrict__ accum_rgb,
    const float* __restrict__ accum_den,
    const float* __restrict__ accum_depth,
    const float wB,
    const float3 cB,
    const float eps,
    float* __restrict__ out_colors, // [H, W, 3]
    float* __restrict__ out_alphas, // [H, W, 1]
    float* __restrict__ out_depths  // [H, W, 1]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    float den = accum_den[idx];
    float depth_num = accum_depth[idx];
    float3 rgb = {accum_rgb[idx * 3 + 0], accum_rgb[idx * 3 + 1], accum_rgb[idx * 3 + 2]};
    
    float denom = den + wB + eps;
    float inv_denom = 1.0f / denom;
    
    float3 final_color;
    final_color.x = (rgb.x + wB * cB.x) * inv_denom;
    final_color.y = (rgb.y + wB * cB.y) * inv_denom;
    final_color.z = (rgb.z + wB * cB.z) * inv_denom;
    
    float final_alpha = den * inv_denom;
    float final_ed = depth_num / (den + eps); 

    out_colors[idx * 3 + 0] = final_color.x;
    out_colors[idx * 3 + 1] = final_color.y;
    out_colors[idx * 3 + 2] = final_color.z;
    
    out_alphas[idx] = final_alpha;
    if (out_depths) out_depths[idx] = final_ed;
}

// =========================================================================================
// Host Function
// =========================================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> rasterization_2dgs_wsr_tensor(
    const torch::Tensor& means,
    const torch::Tensor& quats,
    const torch::Tensor& scales,
    const torch::Tensor& opacities,
    const torch::Tensor& sh,
    const torch::Tensor& viewmats,
    const torch::Tensor& Ks,
    const int width,
    const int height,
    const int sh_degree,
    const float near_plane,
    const float far_plane,
    const float log_threshold, // passed from python (derived from 0.05 or similar)
    const float wsr_sigma,
    const float wsr_beta,
    const float wsr_r_lp,
    const int wsr_mode,
    const int opacity_type,
    const float wB,
    const torch::Tensor& cB_tensor
) {
    HSPLAT_CHECK_INPUT(means);
    HSPLAT_CHECK_INPUT(quats);
    HSPLAT_CHECK_INPUT(scales);
    HSPLAT_CHECK_INPUT(opacities);
    HSPLAT_CHECK_INPUT(sh);
    HSPLAT_CHECK_INPUT(viewmats);
    HSPLAT_CHECK_INPUT(Ks);

    int N = means.size(0);
    int C = viewmats.size(0);
    int K_sh = sh.size(1);
    
    auto device = means.device();
    auto float_opts = means.options().dtype(torch::kFloat32);
    auto int_opts = means.options().dtype(torch::kInt32);

    // Outputs
    auto out_colors = torch::zeros({C, height, width, 3}, float_opts);
    auto out_alphas = torch::zeros({C, height, width, 1}, float_opts);
    auto out_depths = torch::zeros({C, height, width, 1}, float_opts);

    // Pre-allocate Per-Frame Buffers
    // geom_params: [N]
    auto geom_params = torch::empty({(long long)(N * sizeof(GaussianData) / sizeof(float))}, float_opts); // Raw buffer
    auto tile_radii = torch::empty({N}, int_opts);
    auto tile_rects = torch::empty({N, 4}, int_opts);
    
    int tiles_w = (width + TILE_SIZE - 1) / TILE_SIZE;
    int tiles_h = (height + TILE_SIZE - 1) / TILE_SIZE;
    int num_tiles = tiles_w * tiles_h;

    // Tile Buffers
    auto tile_counts = torch::empty({num_tiles + 1}, int_opts);
    auto tile_offsets = torch::empty({num_tiles + 1}, int_opts);
    auto tile_write_ptr = torch::empty({num_tiles}, int_opts);
    
    // Accumulator Buffer (One per camera is enough since we loop)
    // Replaced struct with SoA
    auto accum_rgb = torch::empty({(long long)(height * width * 3)}, float_opts);
    auto accum_den = torch::empty({(long long)(height * width)}, float_opts);
    auto accum_depth = torch::empty({(long long)(height * width)}, float_opts);

    // CUB Temp Storage
    void* d_temp_storage = nullptr;
    size_t temp_storage_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, temp_storage_bytes, (int*)nullptr, (int*)nullptr, num_tiles + 1);
    auto temp_storage = torch::empty({(long long)temp_storage_bytes}, torch::dtype(torch::kUInt8).device(device));
    d_temp_storage = temp_storage.data_ptr();

    float3 cB_val = {0.0f, 0.0f, 0.0f};
    if (cB_tensor.numel() == 3) {
        float* d_cB = cB_tensor.data_ptr<float>(); // Assume on device? Or Host?
        // Copy to host
        // Actually usually passed as tensor on device.
        // Let's assume tensor is on device, copy to host to pass to kernel, or read on device.
        // Easier to pass by value if on CPU, or copy.
        // Let's assume it's on device, copy to local.
        torch::Tensor cB_cpu = cB_tensor.to(torch::kCPU);
        float* p = cB_cpu.data_ptr<float>();
        cB_val = {p[0], p[1], p[2]};
    }

    // Loop Cameras
    for (int c = 0; c < C; ++c) {
        // Reset Buffers
        tile_counts.zero_();
        tile_write_ptr.zero_();
        
        // Zero accumulators
        accum_rgb.zero_();
        accum_den.zero_();
        accum_depth.zero_();

        // 1. Preprocess
        preprocess_kernel<<<(N + 255) / 256, 256>>>(
            N,
            means.data_ptr<float>(),
            quats.data_ptr<float>(),
            scales.data_ptr<float>(),
            opacities.data_ptr<float>(),
            sh.data_ptr<float>(),
            viewmats[c].data_ptr<float>(),
            Ks[c].data_ptr<float>(),
            width, height,
            sh_degree, K_sh,
            near_plane, far_plane,
            log_threshold,
            wsr_sigma, wsr_beta, wsr_r_lp, wsr_mode, opacity_type,
            (GaussianData*)geom_params.data_ptr<float>(),
            tile_radii.data_ptr<int>(),
            (int4*)tile_rects.data_ptr<int>()
        );

        // 2. Binning - Count
        count_kernel<<<(N + 255) / 256, 256>>>(
            N,
            tile_radii.data_ptr<int>(),
            (int4*)tile_rects.data_ptr<int>(),
            tile_counts.data_ptr<int>(),
            tiles_w
        );

        // 3. Binning - Scan
        cub::DeviceScan::ExclusiveSum(d_temp_storage, temp_storage_bytes, 
                                      tile_counts.data_ptr<int>(), 
                                      tile_offsets.data_ptr<int>(), 
                                      num_tiles + 1);
        
        // Get Total Instances
        int total_instances = 0;
        // Copy last element of offsets (total sum) to CPU
        // cudaMemcpy(&total_instances, tile_offsets.data_ptr<int>() + num_tiles, sizeof(int), cudaMemcpyDeviceToHost);
        // Using torch copy
        total_instances = tile_offsets[num_tiles].item<int>();
        
        // Allocate instance list
        auto tile_instance_list = torch::empty({total_instances}, int_opts);

        // 4. Binning - Sort/Assign
        sort_assign_kernel<<<(N + 255) / 256, 256>>>(
            N,
            tile_radii.data_ptr<int>(),
            (int4*)tile_rects.data_ptr<int>(),
            tile_offsets.data_ptr<int>(),
            tile_write_ptr.data_ptr<int>(),
            tile_instance_list.data_ptr<int>(),
            tiles_w
        );

        // 5. Rasterize
        dim3 dimGrid(tiles_w, tiles_h);
        dim3 dimBlock(TILE_SIZE, TILE_SIZE);
        rasterization_kernel<<<dimGrid, dimBlock>>>(
            tiles_w, tiles_h, width, height,
            tile_offsets.data_ptr<int>(),
            tile_instance_list.data_ptr<int>(),
            (GaussianData*)geom_params.data_ptr<float>(),
            log_threshold,
            accum_rgb.data_ptr<float>(),
            accum_den.data_ptr<float>(),
            accum_depth.data_ptr<float>()
        );

        // 6. Normalize
        normalization_kernel<<<(width * height + 255) / 256, 256>>>(
            width, height,
            accum_rgb.data_ptr<float>(),
            accum_den.data_ptr<float>(),
            accum_depth.data_ptr<float>(),
            wB, cB_val, 1e-8f,
            out_colors[c].data_ptr<float>(),
            out_alphas[c].data_ptr<float>(),
            out_depths[c].data_ptr<float>()
        );
    }

    return std::make_tuple(out_colors, out_alphas, out_depths);
}

} // namespace hsplat
#endif
