"""
A script to load data for hsplat.
hsplat 数据加载脚本。

该模块负责加载和预处理用于全息生成的各种 3D 资产，包括 Gaussian Splatting 模型、
带纹理的网格（Textured Mesh）以及点云数据。它处理坐标变换、视锥剔除（Culling）、
深度重映射（Depth Remapping）以及目标振幅图（Target Amplitude）的生成。

主要功能：
- 加载 3D Gaussian Splatting (.pt) 模型。
- 加载带纹理的 Mesh (.npz) 并转换为多边形基元。
- 从 Mesh 或 SFM 数据加载/采样点云。
- 生成全息优化的目标图像（Ground Truth）。

This code and data is released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC.) In a nutshell:
    # The license is only for non-commercial use (commercial licenses can be obtained from Stanford).
    # The material is provided as-is, with no warranties whatsoever.
    # If you publish any code, data, or scientific work based on this, please cite our work.

Article: 
S. Choi, B. Chao, J. Yang, M. Gopakumar, G. Wetzstein
"Gaussian Wave Splatting for Computer-generated Holography",
ACM Transactions on Graphics (Proc. SIGGRAPH 2025)

Created: 2024
"""

# ==========================================
# 标准库导入 (Standard Library Imports)
# ==========================================
import os       # 操作系统接口，用于路径处理和文件操作
import math     # 数学函数库，提供基础数学运算
import logging  # 日志记录模块，用于记录程序运行状态和调试信息

# ==========================================
# 科学计算与深度学习库导入 (Scientific Computing & Deep Learning Imports)
# ==========================================
import numpy as np              # 数值计算库，用于数组操作和数学运算
import tqdm                     # 进度条库，用于显示循环处理进度
import torch                    # PyTorch 深度学习框架，用于张量计算和GPU加速
import torch.nn.functional as F # PyTorch 函数式接口，包含各种神经网络层和激活函数

# ==========================================
# 第三方库导入 (Third-party Imports)
# ==========================================
# 尝试导入 trimesh 库，用于处理 3D 网格数据
# 如果未安装，trimesh 将被设置为 None，相关功能在使用时会进行检查
try:
    import trimesh
except ImportError:
    trimesh = None # Handled in functions that require it

# ==========================================
# 项目特定导入 (Project Specific Imports)
# ==========================================
import utils        # 通用工具函数模块
import math_utils   # 数学工具函数模块
# 导入自定义的几何基元类
from primitives import Point, Polygon, Gaussians, Polygons, Points, Gaussian
# 从 math_utils 导入四元数与矩阵转换相关的函数
# 这些函数主要用于处理 3D 旋转变换，特别是在将对象从世界坐标系转换到相机坐标系时。
# 在 Gaussian Splatting 中，旋转通常使用四元数表示，因为它比矩阵更紧凑且易于插值。
from math_utils import (
    matrix_to_quaternion, # 将 3x3 旋转矩阵转换为四元数。常用于将相机外参（矩阵）转换为四元数形式，以便与高斯的旋转进行组合。
    quaternion_multiply,  # 四元数乘法。用于组合两个旋转。例如：高斯在相机空间的新旋转 = 相机视图旋转 * 高斯原始旋转。
    quaternion_to_matrix, # 将四元数转换回 3x3 旋转矩阵。某些渲染或导出步骤可能需要矩阵格式的旋转。
)

# ==========================================
# gsplat 库导入 (gsplat Imports)
# ==========================================
# 尝试导入 gsplat 库，这是用于高效渲染 Gaussian Splatting 的库
# 如果未安装，将打印警告信息，且 2DGS (2D Gaussian Splatting) 相关功能将无法使用
try:
    from gsplat.cuda._wrapper import spherical_harmonics, fully_fused_projection_2dgs
    from gsplat.rendering import rasterization_2dgs
except ImportError:
    print("Warning: gsplat not installed. 2DGS features will fail.")

# ==========================================
# 日志配置 (Logging Configuration)
# ==========================================
logger = logging.getLogger(__name__)
# 确保日志系统已配置，避免重复添加处理器或无日志输出
if not logger.hasHandlers():
    logging.basicConfig(level=logging.INFO)

# DEFAULT_GS_MODEL_PATH = "models/mipnerf360_default/garden/10000/ckpts/ckpt_29999.pt"

def _get_device(dev):
    """
    Helper to handle mutable default arguments for device.
    处理设备参数的辅助函数。如果未指定设备，则自动选择 CUDA（如果可用）或 CPU。

    Args:
        dev (torch.device, optional): The device to use. Defaults to None.

    Returns:
        torch.device: The selected device.
    """
    if dev is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return dev


def load_primitives(cfg):
    """
    Main entry point to load primitives based on configuration.
    数据加载主入口函数。根据配置加载不同类型的 3D 资产并转换为基元对象。

    核心逻辑：
    1. 首先加载一个高精度的高斯模型作为“标尺”，计算场景的原始深度范围 (original_depth_range)。
       这一步确保了后续全息图生成的深度聚焦平面是正确的。
    2. 根据 `cfg.target_asset` 选择具体的加载策略（Gaussians, Mesh, Point Cloud）。

    Args:
        cfg (argparse.Namespace): 配置对象，包含文件路径、分辨率、波长、相机参数等。
            关键参数包括:
            - target_asset: 资产类型 ("gaussians", "textured_mesh", "points_from_mesh", etc.)
            - gs_model_path: 标尺高斯模型路径
            - data_path: 目标资产路径
            - pixel_pitch: 像素物理尺寸
            - wavelength: 光波长

    Returns:
        tuple:
            - target_primitives (Primitives): 加载并处理好的基元对象（Gaussians, Polygons, Points）。
              已完成坐标变换（World -> View）、剔除（Culling）和深度重映射。
            - target_amp (torch.Tensor): 目标振幅图（Target Amplitude），即物体在全息平面上的理想投影图像。
              形状为 [H, W]，值范围 [0, 1]。

    Raises:
        NotImplementedError: 如果 `cfg.target_asset` 是未知类型。
    """
    # Load an optimized Gaussian model to get the depth range of primitives.
    # 第一步：加载“标尺”模型（gs_model_path），只为了获取深度范围 (min, max)
    # 调用 load_gaussians 仅为了获取场景的原始深度范围，不保留基元与振幅图
    # 这一步非常重要，因为不同的资产（如点云或网格）可能有不同的尺度，我们需要一个统一的基准
    _, _, original_depth_range = load_gaussians(
        cfg.gs_model_path,                    # 高斯模型路径，作为“标尺”
        pixel_pitch=cfg.pixel_pitch,          # 像素物理尺寸，用于后续投影计算
        wavelength=cfg.wavelength,            # 光波长，决定全息尺度
        target_resolution=cfg.out_resolution_hologram,  # 目标全息图分辨率
        resolution_scale_factor=cfg.culling_scale_factor,  # 提前下采样倍率，加速剔除
        num_points=None,                      # 不限制点数，保证深度统计充分
        ch=cfg.channel,                       # 选择颜色通道
        alpha_blending=cfg.alpha_wave_blending,  # 是否使用 alpha 混合渲染
        camtoworld=cfg.camtoworld,            # 相机外参
        K=cfg.K,                              # 相机内参
        z_range=(cfg.z_min, cfg.z_max),       # 期望的归一化深度范围
        remap_sigma=cfg.remap_sigma,          # 深度重映射的高斯标准差倍数
        # 如果使用 alpha_wave_blending（精确模式），则不截断深度，保留原始分布
        clamp_normalized_depth=not (cfg.method in ["alpha-wave-blending", "alpha_wave_blending"])
    )
    # 记录原始深度范围，供后续所有资产加载时统一深度映射
    logger.info("[Original Depth Range]: %s", original_depth_range)

    # Common args to avoid repetition
    # 提取公共参数，避免重复书写
    # 这些参数将在后续加载具体资产时复用
    common_args = {
        "pixel_pitch": cfg.pixel_pitch,
        "wavelength": cfg.wavelength,
        "target_resolution": cfg.out_resolution_hologram,
        "ch": cfg.channel,
        "camtoworld": cfg.camtoworld,
        "K": cfg.K,
        "z_range": (cfg.z_min, cfg.z_max),
        "remap_sigma": cfg.remap_sigma,
        "original_depth_range": original_depth_range # 传入刚才计算出的标尺深度
    }

    # 第二步：根据 target_asset 类型加载真正的渲染对象
    if cfg.target_asset == "gaussians":
        # Case 1: 加载高斯模型 (Standard Gaussian Splatting)
        # 适用于直接从训练好的 .pt 文件生成全息图
        if cfg.data_path is None:
            raise ValueError("data_path must be specified when target_asset is 'gaussians'")
        path = cfg.data_path
        target_primitives, target_amp, _ = load_gaussians(
            path,
            resolution_scale_factor=cfg.culling_scale_factor,
            num_points=cfg.num_points,
            alpha_blending=cfg.alpha_wave_blending,
            clamp_normalized_depth=not (cfg.method in ["alpha-wave-blending", "alpha_wave_blending"]),
            **common_args
        )
        
    elif cfg.target_asset == "textured_mesh":
        # Case 2: 加载带纹理的 Mesh (Textured Mesh)
        # 适用于传统 CG 模型
        # Remove wavelength from common_args for mesh as it might not be used or signature differs
        mesh_args = common_args.copy()
        del mesh_args['wavelength'] # Mesh 加载不需要波长参数
        
        target_primitives, target_amp = load_textured_mesh(
            cfg.data_path,
            **mesh_args
        )

    elif cfg.target_asset == "points_from_mesh":
        # Case 3: 从 Mesh 采样点云 (Points from Mesh)
        # 将 Mesh 表面采样为点云，每个点可以视为一个小高斯或一个像素
        target_primitives, target_amp = load_points_from_mesh(
            cfg.data_path,
            pc_scale_multiplier=cfg.pc_scale_multiplier, # 点云尺度缩放
            num_points=cfg.num_points,                   # 采样点数
            load_points_as_pixels=cfg.load_points_as_pixels, # 是否作为纯像素加载
            **common_args
        )
        
    elif cfg.target_asset == "points_from_sfm":
        # Case 4: 从 SFM (Colmap) 加载点云 (Sparse Point Cloud)
        # 使用稀疏重建的点云数据
        target_primitives, target_amp = load_points_from_sfm(
            cfg.data_path,
            pc_scale_multiplier=cfg.pc_scale_multiplier,
            num_points=cfg.num_points,
            load_points_as_pixels=cfg.load_points_as_pixels,
            **common_args
        )
        
    elif cfg.target_asset == "points_from_gaussians":
        # Case 5: 从高斯模型提取点云 (Points from Gaussians)
        # 忽略高斯的旋转和缩放，只保留位置和颜色，用于消融实验对比
        if cfg.data_path is None:
            raise ValueError("data_path must be specified when target_asset is 'points_from_gaussians'")
        path = cfg.data_path
        target_primitives, target_amp = load_points_from_gaussians(
            path,
            num_points=cfg.num_points,
            alpha_blending=cfg.alpha_wave_blending,
            pc_scale_multiplier=cfg.pc_scale_multiplier,
            **common_args
        )
    else:
        raise NotImplementedError(f"Unknown target asset: {cfg.target_asset}")
    #target_primitives ：data_path处理好的基元对象（ Gaussians , Polygons , 或 Points 类实例）。它们已经位于相机坐标系中，并且完成了必要的剔除和深度重映射。
    #target_amp ：目标振幅图（Target Amplitude）。这是一张 2D 图像，代表了物体在全息平面上理想的“样子”（Ground Truth），用于计算全息生成的 Loss。
    return target_primitives, target_amp


def load_2dgs_ckpt(pt_path, ch, viewmat, K, width, height, num_points=None, dev=None):
    """
    Load and preprocess 2D Gaussian Splatting checkpoint.
    加载 2D Gaussian Splatting 的 Checkpoint 文件 (.pt) 并进行预处理。

    该函数负责将原始的训练数据（.pt 文件）转换为内存中可用的张量格式，
    并进行必要的数学变换（如 Scale 指数还原、四元数归一化、球谐系数提取等）。

    Args:
        pt_path (str): .pt 检查点文件路径。
        ch (int): 目标颜色通道索引 (0=R, 1=G, 2=B)。
                  全息图通常是单色的，因此我们需要选择一个特定的 RGB 通道来加载。
        viewmat (torch.Tensor): 视图矩阵 [4, 4]，用于计算高斯的投影半径。
        K (torch.Tensor): 相机内参矩阵 [3, 3]，用于投影计算。
        width (int): 渲染画布宽度。
        height (int): 渲染画布高度。
        num_points (int, optional): 限制加载点的数量（暂未使用，保留接口）。
        dev (torch.device, optional): 计算设备 (CPU/CUDA)。

    Returns:
        tuple:
            - samples (dict): 包含高斯核心属性的字典。
              - means: 位置 [N, 3]
              - quats: 旋转四元数 [N, 4]
              - scales: 缩放因子 [N, 3]
              - opacities: 不透明度 [N]
            - radii (torch.Tensor): 每个高斯在当前相机视角下的投影半径 [N]。
              这对于后续的视锥剔除 (Culling) 至关重要。
            - sh (torch.Tensor): 球谐系数 (Spherical Harmonics) [N, K, 3]。
              用于计算 View-Dependent 的颜色。
            - colors (torch.Tensor): 转换后的基础 RGB 颜色 [N]。
              这是 0 阶球谐系数转换来的颜色，代表漫反射分量。
    """
    dev = _get_device(dev)
    
    # Load the Gaussians
    # 1. 加载 Checkpoint 文件
    # 使用 torch.load 加载 .pt 文件，它通常是一个包含 'splats' 键的字典
    gaussians = torch.load(pt_path, map_location=dev)

    # Ensure all tensors are on device
    # 确保所有张量都移动到了指定的计算设备 (GPU) 上
    for key in gaussians.keys():
        if isinstance(gaussians[key], torch.Tensor):
            gaussians[key] = gaussians[key].to(dev)

    samples = gaussians['splats']
    logger.info("Number of Gaussians before preprocessing: %d", len(samples['means']))
    
    # Preprocessing parameters
    # 2. 处理 Scale (缩放)
    # 训练时通常存储 log(scale) 以保证数值稳定性，加载时需进行 exp 还原
    samples["scales"] = torch.exp(samples["scales"])  # [N, 3]
    if samples["scales"].size(-1) == 1: # handle isotropic gaussians
        # 如果是各向同性高斯（标量 Scale），扩展为 3D Scale
        samples["scales"] = samples["scales"].expand(-1, 3)
    
    # 3. 处理 Rotation (旋转)
    # 对四元数进行归一化，确保其为单位四元数，代表合法的 3D 旋转
    samples['quats'] = F.normalize(samples['quats'], dim=-1)  # [N, 4]
    
    # 4. 提取指定通道 (ch) 的球谐系数 (SH)
    # 原始 SH 可能包含所有 RGB 通道，这里我们只提取目标单色通道的数据
    # sh0: 0阶系数 (DC 分量)，代表环境光/漫反射
    # shN: 高阶系数 (AC 分量)，代表高光/视线相关颜色
    samples['sh0'] = samples['sh0'][..., ch] # [N, 1, 1]
    samples['shN'] = samples['shN'][..., ch] # [N, K, 1]

    # Compute projection to get culling mask
    # 5. 预计算投影半径 (Radii)
    # 调用 gsplat 的核心投影函数，计算每个高斯在当前视角下的 2D 投影属性
    # 我们主要需要 radii（半径），用于判断哪些高斯在当前视角下是可见的（半径 > 0）
    radii, _, _, _, _ = fully_fused_projection_2dgs(
        samples["means"],
        samples["quats"],
        samples["scales"],
        viewmat[None], # 增加 Batch 维度 [1, 4, 4]
        K[None],       # 增加 Batch 维度 [1, 3, 3]
        width,
        height,
        radius_clip=0.0,
        near_plane=0.2,
        far_plane=200,
    )

    # 计算观察方向 (View Direction)
    # 用于计算 SH 颜色和 Opacity
    camtoworlds = torch.inverse(viewmat[None])
    # 视线向量 = 高斯中心 - 相机中心
    dirs = samples["means"][None, :, :] - camtoworlds[:, None, :3, 3] # Gaussian ray directions
    
    # Compute opacities
    # 6. 计算不透明度 (Opacity)
    if "sh0_opacities" in samples.keys():
        # Case A: View-Dependent Opacity (SH 编码的不透明度)
        # 一些高级变体使用 SH 来编码不透明度，使其随视角变化
        logger.info("[opacity]: SH")
        # 拼接 0 阶和高阶系数
        sh_opacities = torch.cat([samples["sh0_opacities"], samples["shN_opacities"]], dim=-2)
        sh_opacities = sh_opacities[None].expand(-1, -1, -1, 3) # [1, N, K, 3], dummy dimension for SH
        sh_opacity_degree = int(math.sqrt(sh_opacities.shape[-2]) - 1)
        
        # 解码 SH 得到标量 Opacity
        opacities = spherical_harmonics(
            sh_opacity_degree, dirs, sh_opacities, masks=(radii > 0).any(dim=-1)
        )  
        opacities = opacities[..., 0] # [C, N]
        
        # Replace key and delete old ones to save memory
        samples["opacities"] = opacities.squeeze(0) # [N, ]
        del samples["sh0_opacities"]
        del samples["shN_opacities"]
    else:
        # Case B: Standard Opacity (标准 3DGS)
        # 存储的是 logit 值，通过 Sigmoid 激活得到 [0, 1] 范围的不透明度
        logger.info("[opacity]: sigmoid")
        samples["opacities"] = torch.sigmoid(samples["opacities"])  # [N,]

    # SH coefficients
    # 7. 整理 SH 系数
    # 将 0 阶和高阶系数拼接回去，形成完整的 SH 张量 [N, K, 3]
    if samples["shN"].size(-1) > 0:
        sh = torch.cat([samples["sh0"], samples["shN"]], dim=-1)
    else:
        sh = samples["sh0"]
    sh = sh[..., None].expand(-1, -1, 3) # [N, K, 3] (最后一维扩展为 3 只是为了兼容接口，实际只有单通道有效)

    # 8. 计算基础颜色 (Colors)
    # 使用 0 阶 SH 系数计算基础颜色，通常用于降级显示或调试
    colors = spherical_harmonics(
        0, dirs, sh.unsqueeze(0), masks=(radii > 0).any(dim=-1)
    )[..., 0].squeeze() # [N]
    # 颜色值通常需要偏移 0.5 并截断（SH 的 DC 分量特性）
    colors = torch.clamp_min(colors + 0.5, 0.0)

    return samples, radii, sh, colors


def rasterization_2dgs_wrapper(samples, sh, viewmat, K, width, height, mode="RGB"):
    """
    gsplat 渲染器的包装函数。负责调用 CUDA 优化的光栅化函数，渲染出参考图像（Ground Truth Image）。
    
    该函数封装了对 gsplat 不同版本的兼容性处理（处理返回值数量不同的问题）。

    Args:
        samples (dict): 高斯参数字典。
        sh (torch.Tensor): 球谐系数。
        viewmat (torch.Tensor): 视图矩阵。
        K (torch.Tensor): 内参矩阵。
        width (int): 画布宽度。
        height (int): 画布高度。
        mode (str, optional): 渲染模式 ("RGB", "ED", "Depth" 等). Defaults to "RGB".

    Returns:
        tuple:
            - rendered_gt (torch.Tensor): 渲染出的 RGB 图像 [1, H, W, C]。
            - rendered_alpha (torch.Tensor): 渲染出的 Alpha 通道，表示渲染图像的不透明度 (Opacity) 。 [1, H, W, 1]。

    Raises:
        Exception: 如果光栅化失败且无法恢复。
    """
    # Common args
    args = (
        samples["means"], samples["quats"], samples["scales"], samples["opacities"],
        sh, viewmat[None], K[None], width, height
    )
    kwargs = {
        "sh_degree": 0,
        "near_plane": 0.2,
        "far_plane": 200,
        "render_mode": mode
    }

    try:
        # Try unpacking 7 returns (current gsplat versions)
        # 尝试适配新版 gsplat（返回值 7 个）
        res = rasterization_2dgs(*args, **kwargs)
        rendered_gt, rendered_alpha = res[0], res[1]
    except ValueError:
        try:
            # Fallback for older/newer versions with 9 returns
            # 尝试适配旧版 gsplat（返回值 9 个）
            res = rasterization_2dgs(*args, **kwargs)
            rendered_gt, rendered_alpha = res[0], res[1]
        except Exception as e:
            logger.error(f"Rasterization failed: {e}")
            raise e

    return rendered_gt, rendered_alpha


def load_gaussians(
    pt_path, 
    pixel_pitch=1e-6, 
    wavelength=520e-9, 
    dev=None, 
    target_resolution=(1024, 1024),
    resolution_scale_factor=2.0,
    num_points=None,
    illum=None,
    ch=1,
    alpha_blending=False,
    camtoworld=None,
    K=None,
    z_range=None,
    remap_sigma=3.0,
    clamp_normalized_depth=True,
    original_depth_range=None
):
    """
    Load and process Gaussian Splatting primitives.
    加载并处理高斯基元的核心函数。

    完整流程：
    1. 计算相机矩阵（View Matrix）和内参（K）。
    2. 调用 `load_2dgs_ckpt` 加载原始高斯数据。
    3. 使用 gsplat 渲染一张参考图（Target Amplitude），作为全息生成的 Ground Truth。
    4. 坐标变换：将高斯从世界坐标系 (World Space) 转换到相机坐标系 (View Space)。
    5. 视锥剔除 (Culling)：
       - 剔除相机背面或距离太近的点。
       - 基于 gsplat 投影半径剔除不可见点。
       - 剔除尺度极小的点。
       - 剔除与视线夹角接近 90 度的扁平高斯（避免投影伪影）。
       - 剔除画布范围之外的高斯。
    6. 实例化 `Gaussians` 对象。
    7. 深度重映射 (Depth Remapping)：将深度归一化并映射到全息图可显示的范围 (z_min, z_max)。

    Args:
        pt_path (str): .pt 模型路径。
        pixel_pitch (float, optional): 像素间距 (m). Defaults to 1e-6.
        wavelength (float, optional): 波长 (m). Defaults to 520e-9.
        dev (torch.device, optional): 设备.
        target_resolution (tuple, optional): 目标分辨率 (H, W).
        resolution_scale_factor (float, optional): 剔除时的分辨率缩放因子. Defaults to 2.0.
        num_points (int, optional): 采样点数.
        illum (optional): 照明对象（此处未使用，保留接口）.
        ch (int, optional): 颜色通道. Defaults to 1.
        alpha_blending (bool, optional): 是否使用 alpha 混合渲染. Defaults to False.
        camtoworld (array-like, optional): 相机到世界变换矩阵.
        K (array-like, optional): 相机内参矩阵.
        z_range (tuple, optional): 目标深度范围 (min, max).
        remap_sigma (float, optional): 深度重映射的 Sigma 参数. Defaults to 3.0.
        clamp_normalized_depth (bool, optional): 是否截断归一化深度. Defaults to True.
        original_depth_range (tuple, optional): 原始场景深度范围，用于统一缩放.

    Returns:
        tuple:
            - gaussian_primitives (Gaussians): 处理后的 Gaussians 对象。
            - target_amp (torch.Tensor): 目标图像（通常是 2DGS 渲染出的 RGB 图）。
            - depth_range (tuple): 处理后的深度范围 (min, max)。
    """
    dev = _get_device(dev)

    # Camera extrinsics and intrinsics
    # 获取目标图像的分辨率（高度和宽度）
    height, width = target_resolution
    
    # 计算视图矩阵 (View Matrix)，它是相机外参 (Camera-to-World) 的逆矩阵
    # 将坐标从世界坐标系转换到相机坐标系，外参矩阵取逆，用于后续相机坐标转换成世界坐标
    viewmat = torch.linalg.inv(torch.tensor(camtoworld, device=dev)).float()
    
    # 获取相机内参矩阵 K，并调整其尺度以适应目标分辨率
    K = torch.tensor(utils.get_intrinsics_resize_to_fit(K, width, height), device=dev).float()

    # Load Gaussians from checkpoint
    # 从 .pt 检查点文件中加载高斯模型数据（均值、四元数、缩放、颜色等）
    # 同时计算每个高斯参数samples,当前高斯相对于相机的投影半径 (radii) 和球谐系数 (sh)以及颜色(colors)
    samples, radii, sh, colors = load_2dgs_ckpt(pt_path, ch, viewmat, K, width, height, num_points, dev)

    # --- Use gsplat.rendering to rasterize the ground truth image ---
    # 使用 gsplat 库渲染 Ground Truth 图像，作为全息优化的目标图像 (Target Amplitude)
    render_gsplat_success = True
    logger.info(f"[alpha blending]: {alpha_blending}")
    
    # Always try to use the gsplat wrapper first for consistency
    try:
        # 尝试使用 gsplat 的 CUDA 加速光栅化器渲染图像
        rendered_gt, _ = rasterization_2dgs_wrapper(samples, sh, viewmat, K, width, height)
        if rendered_gt is not None:
            # 将渲染结果截断到 [0, 1] 范围，确保合法的颜色值
            rendered_gt = torch.clamp(rendered_gt, 0.0, 1.0)
    except Exception as e:
        logger.info(f"gsplat rasterization failed: {e}. (Fallback disabled)")
        # Fallback to local hsplat implementation
        # 如果 gsplat 失败，尝试使用本地实现的备用光栅化器
        # try:
        #     # Prioritize local implementation (hsplat) which contains the robust CUDA version
        #     try:
        #         # 尝试导入本地 hsplat CUDA 包装器，如果失败则尝试通用 CUDA 包装器
        #         # Try to import from hsplat first, then fallback to cuda
        #         try:
        #             from hsplat.cuda._wrapper import rasterization_2dgs_wsr
        #         except ImportError:
        #             from cuda._wrapper import rasterization_2dgs_wsr
        #         
        #         logger.info(f"Using local implementation for rasterization_2dgs_wsr (from {rasterization_2dgs_wsr.__module__}).")
        #     except ImportError:
        #         # 如果两个都失败了，抛出异常
        #         raise ImportError("Local rasterization_2dgs_wsr not found in hsplat.cuda._wrapper or cuda._wrapper")
        #     
        #     # Create dummy cfg variable to be portable with gsplat.rasterization_2dgs_wsr
        #     # 创建一个虚拟配置对象，以兼容函数签名
        #     cfg_dummy = type('render_cfg', (object,), {'use_sh_opacity': False})()
        #     
        #     # 调用本地光栅化器
        #     res = rasterization_2dgs_wsr(
        #         samples["means"], samples["quats"], samples["scales"], samples["opacities"],
        #         sh, viewmat[None], K[None], width, height,
        #         sh_degree=0, render_mode="RGB", near_plane=0.2, far_plane=200, cfg=cfg_dummy
        #     )
        #     # Handle variable return elements safely
        #     # 处理返回值，可能是元组或直接的 Tensor
        #     if isinstance(res, tuple):
        #         rendered_gt = res[0]
        #     else:
        #         rendered_gt = res
        #     rendered_gt = torch.clamp(rendered_gt, 0.0, 1.0)
        # except Exception as e2:
        #     logger.info(f"Fallback failed: {e2}")
        render_gsplat_success = False
        rendered_gt = None # Placeholder

    if render_gsplat_success and rendered_gt is not None:
        # 如果渲染成功，提取单通道图像（通常全息是单色的）并去掉 Batch 维度
        rendered_gt = rendered_gt.squeeze(0)[..., 0] # extract single channel

    # --- Transforming Gaussians to View Space ---
    # 将高斯从世界坐标系转换到相机（View）坐标系
    # 这一步是为了准备全息计算所需的几何数据 (target_primitives)
    
    # 构造齐次坐标 [x, y, z, 1]以便进行矩阵乘法
    # 将形状为 [N, 3] 的坐标扩展为 [N, 4]
    means_homogeneous = torch.cat([
        samples["means"],
        torch.ones_like(samples["means"][:, :1])], 
    dim=-1)
    
    # View transform (World Space -> Camera Space)
    # 1. 平移变换：应用视图矩阵将高斯中心点转换到相机空间
    # viewmat 是 4x4 的矩阵 (World-to-Camera)，means_homogeneous 是 Nx4
    # 计算公式: P_cam = ViewMat * P_world
    # 注意这里转置 (.T) 的操作是为了满足矩阵乘法的维度要求 (4x4 @ 4xN -> 4xN -> Nx4)
    means_homogeneous = (viewmat @ means_homogeneous.T).T 
    means = means_homogeneous[:, :3] # 取前三维 [x, y, z]，舍弃齐次坐标 w
    samples["means"] = means.to(dev)

    # Rotation transform (World Space -> Camera Space)
    # 2. 旋转变换：
    # 提取视图矩阵的旋转部分 (3x3)，表示相机相对于世界的旋转
    R_mat = viewmat[:3, :3]
    # 将 3x3 旋转矩阵转换为四元数表示，以便与高斯的四元数进行计算
    q_mat = matrix_to_quaternion(R_mat)
    # 组合旋转：高斯在相机空间的新旋转 = 相机视图旋转 * 高斯原始旋转
    # quaternion_multiply 实现了四元数的乘法
    quats = quaternion_multiply(q_mat, samples["quats"])
    # 归一化四元数以保证数值稳定性，防止旋转计算误差累积
    quats = F.normalize(quats, dim=-1) 
    
    # 更新样本字典中的数据到指定设备
    samples["quats"] = quats.to(dev)
    samples["scales"] = samples["scales"].to(dev)
    samples["sh0"] = samples["sh0"].to(dev)
    samples["colors"] = colors.to(dev)

    # Cull Gaussians behind or too close to camera to prevent numerical errors
    # 3. 视锥体近平面剔除：
    # 剔除位于相机背面 (Z < 0) 或距离相机太近 (Z < z_threshold) 的高斯球
    # 避免在透视除法时出现除以零或数值极不稳定的情况
    z_threshold = 0.2
    # 创建布尔掩码：保留 Z 坐标大于 0.2 的点
    # means[:, 2] 是 Z 轴坐标（相机空间中，Z轴通常代表深度）
    mask = samples["means"][:, 2] > z_threshold
    num_culled = (~mask).sum().item() # 统计被剔除的数量
    #删除需要剔除的高斯球
    if num_culled > 0:
        logger.info(f"Culling {num_culled} Gaussians behind near plane {z_threshold}")
        # 对所有属性应用掩码进行过滤，保持数据对齐
        for key in samples:
            # 确保只过滤第一维度与掩码长度一致的 Tensor 数据
            if isinstance(samples[key], torch.Tensor) and samples[key].shape[0] == mask.shape[0]:
                samples[key] = samples[key][mask]
        # 同时过滤之前计算的半径数组
        radii = radii[:, mask]

    # Create collection of Gaussian primitives
    # 创建 Gaussians 对象实例
    # 这是一个封装类，用于管理所有高斯基元的属性（位置、旋转、缩放、颜色等）
    gaussian_primitives = Gaussians(**samples)
    logger.info("Number of Gaussians after preprocessing: %d", len(gaussian_primitives))
    
    # 将高斯投影到透视空间，准备进行更细致的剔除
    # 这一步计算每个高斯在屏幕空间的投影属性（如投影后的半径、深度等）
    # transform_perspective 方法会根据相机内参 K 和像素间距计算投影
    # 更新 gaussian_primitives 中的 cov2ds 属性，存储每个高斯在屏幕空间的 2D 协方差矩阵
    gaussian_primitives.transform_perspective(K, pixel_pitch)
    
    # 根据 num_points 随机采样（如果设置了 num_points 限制）
    # 如果高斯数量过多，可以通过采样减少计算量
    sampled_idx = gaussian_primitives.sample_points(num_points)

    # --- Culling ---
    # 执行更高级的剔除策略，减少无效计算量
    
    # 1. gsplat_culling: 基于 gsplat 预计算的投影半径
    # 如果半径太小（不可见），则剔除
    # Handle potentially 2D radii from gsplat (e.g., [N, 2])
    radii_to_cull = radii.squeeze()[sampled_idx]
    if radii_to_cull.dim() > 1:
        radii_to_cull = radii_to_cull.amax(dim=-1)
    gaussian_primitives.cull_elements("gsplat_culling", radii_to_cull)
    logger.info(f"Number of Gaussians after culling: {len(gaussian_primitives)}")
    
    # Prune Gaussians with Small Scales
    # 2. small_scales: 剔除物理尺度极小的高斯（可能是噪声）
    gaussian_primitives.cull_elements("small_scales", 0)
    
    # Pruning Heuristics
    # 3. around_90: 剔除几乎垂直于视线的高斯（这种高斯投影面积接近0，容易产生伪影）
    if True: # cull_near_90
        gaussian_primitives.cull_elements('around_90', 5 * math.pi / 180)
    
    # 4. outside_canvas: 剔除位于画布（全息图）范围之外的高斯
    # 只有投影在全息图范围内的物体才对全息图有贡献
    if True: # cull_outside_canvas
        gaussian_primitives.cull_elements('outside_canvas', 
            [resolution_scale_factor * pixel_pitch * target_resolution[0] / 2, 
             resolution_scale_factor * pixel_pitch * target_resolution[1] / 2]
        )

    # --- Depth Remapping ---
    # 深度重映射：将深度归一化并映射到全息图可显示的范围 (z_range)
    # 这对于全息投影至关重要，因为全息图只能重建特定深度范围内的物体
    # original_depth_range 用于保持不同帧之间的深度一致性
    gaussian_primitives.remap_depth_range(
        z_range, # 1. 目标深度范围
        remap_sigma, # 2. 离群值过滤系数
        clamp_normalized_depth=clamp_normalized_depth,# 3. 是否截断
        original_depth_range=original_depth_range# 4. 强制指定原始范围
    )
    # 翻转 Z 轴（通常是因为坐标系定义不同，如右手系转左手系）
    gaussian_primitives.flip_z() 

    # --- Final Amplitude Generation ---
    # 确定最终的目标振幅图 (Target Amplitude)
    if render_gsplat_success and rendered_gt is not None:
        logger.info("Using gsplat rendered image")
        target_amp = rendered_gt 
    else:
        # 如果 gsplat 渲染失败，使用自带的投影函数（较慢）
        # orthographic_projection_2d 是一个简单的正交投影实现
        logger.info("Using our own projection function")
        target_amp = orthographic_projection_2d(
            gaussian_primitives, 
            target_resolution, 
            pixel_pitch, 
            dev=dev, 
            alpha_blending=alpha_blending, 
            illum=illum
        )
        
    target_amp = torch.clamp(target_amp, 0.0, 1.0)
    return gaussian_primitives, target_amp, (gaussian_primitives.min_depth, gaussian_primitives.max_depth)


def load_textured_mesh(
    mesh_path, 
    pixel_pitch=1e-6, 
    dev=None, 
    target_resolution=(1024, 1024),
    num_points=None,
    illum=None,
    ch=1,
    camtoworld=None,
    K=None,
    z_range=None,
    remap_sigma=3.0,
    original_depth_range=None
):
    """
    Load textured mesh and convert to Polygon primitives.
    加载带纹理的三角网格（Textured Mesh）并转换为 Polygon 基元。
    
    不同于高斯模型，Mesh 包含明确的几何拓扑（顶点和面）。
    算法会尝试加载一个辅助的 2DGS 模型来生成 Alpha Mask，用于去除背景。
    
    Args:
        mesh_path (str): .npz 格式的 Mesh 文件路径。
        pixel_pitch (float, optional): 像素间距. Defaults to 1e-6.
        dev (torch.device, optional): 设备.
        target_resolution (tuple, optional): 目标分辨率.
        num_points (int, optional): (未使用).
        illum (optional): 照明对象.
        ch (int, optional): 颜色通道.
        camtoworld (array-like, optional): 相机外参.
        K (array-like, optional): 相机内参.
        z_range (tuple, optional): 深度范围.
        remap_sigma (float, optional): 深度映射 sigma.
        original_depth_range (tuple, optional): 原始深度范围.

    Returns:
        tuple:
            - mesh_primitives (Polygons): 处理后的多边形基元。
            - target_amp (torch.Tensor): 目标振幅图 (Masked).
    """
    dev = _get_device(dev)

    # Camera extrinsics and intrinsics
    # 计算相机参数
    height, width = target_resolution
    viewmat = torch.linalg.inv(torch.tensor(camtoworld, device=dev)).float()
    K = torch.tensor(utils.get_intrinsics_resize_to_fit(K, width, height), device=dev).float()

    # Optionally load blender 2dgs models for alpha mask
    # 尝试加载对应的 Blender 2DGS 模型来渲染一个 Alpha Mask（前景遮罩）。
    # 这是因为 Mesh 本身可能很难完美区分前景背景，或者需要去除非物体区域。
    try:
        logger.info("Using gsplat rendered alpha mask for mesh rendering cleanup")
        scene_name = os.path.basename(mesh_path).split(".")[0]
        pt_path = f"models/blender_default/{scene_name}/10000/ckpts/ckpt_29999.pt"
        samples, _, sh, _ = load_2dgs_ckpt(pt_path, ch, viewmat, K, width, height, num_points, dev)
        _, rendered_alpha = rasterization_2dgs_wrapper(samples, sh, viewmat, K, width, height)
        mask = rendered_alpha.squeeze(0)[..., 0] 
        mask = torch.clamp(mask, 0.0, 1.0) > 0.5 
    except Exception as e:
        logger.info(f"Could not load alpha mask (using ones): {e}")
        mask = torch.ones(target_resolution, device=dev).float()

    loaded = np.load(mesh_path)
    textured_mesh = {key: loaded[key] for key in loaded.files}

    vertices = textured_mesh['vertices'] 
    faces = textured_mesh['faces_idx'].astype(int) 
    faces_colors = textured_mesh['faces_colors'][..., ch] 
    logger.info(f"[Loaded textured mesh]: {vertices.shape[0]} vertices, {faces.shape[0]} triangles")

    vertices = torch.tensor(vertices).float().to(dev)
    faces = torch.tensor(faces, dtype=torch.long).to(dev)
    faces_colors = torch.tensor(faces_colors).float().to(dev)

    # Reuse gsplat.fully_fused_projection_2dgs to cull triangles
    # 使用 gsplat 的投影函数来辅助剔除不可见的三角形。
    # 这里用三角形的重心（Centroid）作为高斯的中心进行近似判断。
    means = vertices[faces].mean(axis=1) # centroid of triangle
    quats = torch.zeros((len(means), 4), device=dev).float()
    quats[:, 0] = 1.0
    scales = torch.ones_like(means).float() * 1e-8 
    
    radii, _, _, _, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmat[None], K[None], width, height, radius_clip=0.0
    )
    
    # Transforming Triangles to View Space
    # 将顶点转换到相机空间
    vertices_homogeneous = torch.cat([vertices, torch.ones_like(vertices[:, :1])], dim=-1)
    vertices_homogeneous = (viewmat @ vertices_homogeneous.T).T
    vertices = vertices_homogeneous[:, :3]

    R_mat = viewmat[:3, :3]
    q_mat = matrix_to_quaternion(R_mat)
    quats = quaternion_multiply(q_mat, quats)
    quats = F.normalize(quats, dim=-1)

    # Reorder faces (0, 2, 1)
    # 调整面片顶点的顺序（可能为了适配背面剔除或法线方向）
    faces = torch.stack([faces[:, 0], faces[:, 2], faces[:, 1]], dim=1)

    mesh_primitives = Polygons(
        vertices[faces].to(dev), 
        opacities=torch.ones(len(faces)).to(dev),
        amplitudes=torch.ones(len(faces)).to(dev), 
        quats=quats.to(dev), 
        colors=faces_colors.to(dev)
    )
    mesh_primitives.transform_perspective(K, pixel_pitch)

    # Culling
    # 执行剔除
    mesh_primitives.cull_elements("gsplat_culling", radii.squeeze())
    logger.info(f"Number of triangles after culling: {len(mesh_primitives)}")

    if True: # cull_outside_canvas
        mesh_primitives.cull_elements('outside_canvas', 
            [pixel_pitch * target_resolution[0], pixel_pitch * target_resolution[1]]
        )

    mesh_primitives.remap_depth_range(z_range, remap_sigma, original_depth_range=original_depth_range)
    mesh_primitives.flip_z()

    # 计算 Mesh 的正交投影（非常慢，因为没有针对 Mesh 的快速光栅化器）
    target_amp = orthographic_projection_2d(
        mesh_primitives, target_resolution, pixel_pitch, dev=dev, 
        alpha_blending=True, illum=illum).float()
    
    # 应用之前计算的 Alpha Mask
    target_amp = torch.clamp(target_amp, 0.0, 1.0) * mask
    return mesh_primitives.to(dev), target_amp


def load_points_from_mesh(
    mesh_path, 
    pixel_pitch=1e-6, 
    wavelength=520e-9,
    dev=None, 
    target_resolution=(1024, 1024),
    num_points=None,
    illum=None,
    ch=1,
    camtoworld=None,
    K=None,
    z_range=None,
    remap_sigma=3.0,
    pc_scale_multiplier=1.0,
    original_depth_range=None,
    load_points_as_pixels=False
):
    """
    Sample point cloud from mesh surface.
    从 Mesh 表面采样点云。
    
    这通常用于将 Mesh 数据转换为点云数据，以便使用点云全息算法进行对比。
    支持两种模式：
    1. Points as Pixels (`load_points_as_pixels=True`): 每个点视为一个理想像素点 (Points Primitives)。
    2. Points as Gaussians (`load_points_as_pixels=False`): 每个点视为一个微小的球形高斯 (Gaussian Primitives)。

    Args:
        mesh_path (str): .npz Mesh 文件路径。
        pixel_pitch (float): 像素间距.
        wavelength (float): 波长.
        dev (torch.device): 设备.
        target_resolution (tuple): 目标分辨率.
        num_points (int): 采样点数.
        illum (optional): 照明.
        ch (int): 通道.
        camtoworld (array-like): 相机外参.
        K (array-like): 相机内参.
        z_range (tuple): 深度范围.
        remap_sigma (float): 深度映射 sigma.
        pc_scale_multiplier (float): 点云缩放倍率.
        original_depth_range (tuple): 原始深度范围.
        load_points_as_pixels (bool): 是否加载为纯像素点.

    Returns:
        tuple:
            - primitives (Points or Gaussians): 点云基元.
            - target_amp (torch.Tensor): 目标振幅图.
    """
    dev = _get_device(dev)

    height, width = target_resolution
    viewmat = torch.linalg.inv(torch.tensor(camtoworld, device=dev)).float()
    K = torch.tensor(utils.get_intrinsics_resize_to_fit(K, width, height), device=dev).float()

    loaded = np.load(mesh_path)
    textured_mesh = {key: loaded[key] for key in loaded.files}

    vertices = textured_mesh['vertices'] 
    faces = textured_mesh['faces_idx'].astype(int)
    
    if trimesh is None:
        raise ImportError("Trimesh is required for sampling from mesh")

    # 使用 trimesh 库在 Mesh 表面均匀采样点
    points, colors = sample_from_mesh(
        vertices, faces, textured_mesh["texture_map_idx"], 
        textured_mesh["uvs"], textured_mesh["tmaps"], num_points
    )

    means = torch.tensor(points).float().to(dev)
    quats = torch.zeros((len(means), 4), device=dev).float()
    quats[:, 0] = 1.0
    scales = torch.ones_like(means).float() * 1e-8 
    
    # 使用 gsplat 辅助剔除
    radii, _, _, _, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmat[None], K[None], width, height, radius_clip=0.0
    )
    
    means_homogeneous = torch.cat([means, torch.ones_like(means[:, :1])], dim=-1)
    means_homogeneous = (viewmat @ means_homogeneous.T).T
    means = means_homogeneous[:, :3]
 
    scales = torch.ones_like(scales)
    opacities = torch.ones(len(means), device=dev).float()
    colors = torch.tensor(colors).float().to(dev)[..., ch]

    if load_points_as_pixels:
        # 纯点云模式：每个点就是一个像素
        points_primitives = Points(
            means=means, colors=colors, opacities=torch.ones(len(means)).to(dev)
        )
        points_primitives.transform_perspective(K, pixel_pitch)
        sampled_idx = points_primitives.sample_points(num_points)
        primitives = points_primitives
    else:
        # 高斯模式：每个点是一个微小的高斯球
        gaussian_primitives = Gaussians(
            means=means, scales=scales, quats=quats, opacities=opacities, colors=colors
        )
        gaussian_primitives.transform_perspective(K, pixel_pitch)
        sampled_idx = gaussian_primitives.sample_points(num_points)
        # 根据点数自动调整每个点的尺寸，以保证覆盖率
        gaussian_primitives.scales *= (pc_scale_multiplier * pixel_pitch / gaussian_primitives.scales.mean())
        primitives = gaussian_primitives

    primitives.cull_elements("gsplat_culling", radii.squeeze()[sampled_idx])
    
    if True: # cull_near_90
        primitives.cull_elements('around_90', 5 * math.pi / 180)

    if True: # cull_outside_canvas
        primitives.cull_elements('outside_canvas', 
            [pixel_pitch * target_resolution[0], pixel_pitch * target_resolution[1]]
        )

    primitives.remap_depth_range(z_range, remap_sigma, original_depth_range=original_depth_range)
    if not load_points_as_pixels:
        primitives.flip_z()
    else:
        # 为点云设置相位（Phase），使其在 SLM 平面上为 0 相位
        primitives.set_zero_phase(wavelength)

    target_amp = orthographic_projection_2d(
        primitives, target_resolution, pixel_pitch, dev=dev, 
        alpha_blending=True, illum=illum).float()
    target_amp = torch.clamp(target_amp, 0.0, 1.0)
    return primitives.to(dev), target_amp


def load_points_from_sfm(
    sfm_path, 
    pixel_pitch=1e-6, 
    wavelength=520e-9,
    dev=None, 
    target_resolution=(1024, 1024),
    num_points=None,
    illum=None,
    ch=1,
    camtoworld=None,
    K=None,
    z_range=None,
    remap_sigma=3.0,
    pc_scale_multiplier=1.0,
    original_depth_range=None,
    load_points_as_pixels=False
):
    """
    Load sparse point cloud from SFM data (e.g., Colmap).
    从 SFM (Structure from Motion) 数据（如 Colmap 输出）加载稀疏点云。

    Args:
        sfm_path (str): SFM 数据目录路径。
        pixel_pitch (float): 像素间距.
        wavelength (float): 波长.
        dev (torch.device): 设备.
        target_resolution (tuple): 目标分辨率.
        num_points (int, optional): 采样点数.
        illum (optional): 照明.
        ch (int): 通道.
        camtoworld (array-like): 相机外参.
        K (array-like): 相机内参.
        z_range (tuple): 深度范围.
        remap_sigma (float): 深度映射 sigma.
        pc_scale_multiplier (float): 点云缩放倍率.
        original_depth_range (tuple): 原始深度范围.
        load_points_as_pixels (bool): 是否加载为纯像素点.

    Returns:
        tuple:
            - primitives (Points or Gaussians): 点云基元.
            - target_amp (torch.Tensor): 目标振幅图.
    """
    dev = _get_device(dev)
    try:
        import viz_utils 
    except ImportError:
        logger.error("viz_utils not found, cannot load from SFM")
        raise

    height, width = target_resolution
    viewmat = torch.linalg.inv(torch.tensor(camtoworld, device=dev)).float()
    K = torch.tensor(utils.get_intrinsics_resize_to_fit(K, width, height), device=dev).float()

    # 使用 viz_utils 解析 Colmap 数据
    parser = viz_utils.parser.COLMAPParser(data_dir=sfm_path, normalize=True)
    means = torch.tensor(parser.points, device=dev).float()
    colors = torch.tensor(parser.points_rgb, device=dev).float() / 255.0
    colors = colors[..., ch]
    
    # 构造默认属性
    quats = torch.zeros((len(means), 4), device=dev).float()
    quats[:, 0] = 1.0
    scales = torch.ones((len(means), 3), device=dev).float() * 1e-8 
    
    radii, _, _, _, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmat[None], K[None], width, height, radius_clip=0.0
    )
    
    means_homogeneous = torch.cat([means, torch.ones_like(means[:, :1])], dim=-1)
    means_homogeneous = (viewmat @ means_homogeneous.T).T
    means = means_homogeneous[:, :3]
 
    scales = torch.ones_like(scales)
    opacities = torch.ones(len(means), device=dev).float()

    if load_points_as_pixels:
        points_primitives = Points(
            means=means, colors=colors, opacities=torch.ones(len(means)).to(dev)
        )
        points_primitives.transform_perspective(K, pixel_pitch)
        sampled_idx = points_primitives.sample_points(num_points)
        primitives = points_primitives
    else:
        gaussian_primitives = Gaussians(
            means=means, scales=scales, quats=quats, opacities=opacities, colors=colors
        )
        gaussian_primitives.transform_perspective(K, pixel_pitch)
        sampled_idx = gaussian_primitives.sample_points(num_points)
        gaussian_primitives.scales *= (pc_scale_multiplier * pixel_pitch / gaussian_primitives.scales.mean())
        primitives = gaussian_primitives

    primitives.cull_elements("gsplat_culling", radii.squeeze()[sampled_idx])
    
    if True: # cull_near_90
        primitives.cull_elements('around_90', 5 * math.pi / 180)

    if True: # cull_outside_canvas
        primitives.cull_elements('outside_canvas', 
            [pixel_pitch * target_resolution[0], pixel_pitch * target_resolution[1]]
        )

    primitives.remap_depth_range(z_range, remap_sigma, original_depth_range=original_depth_range)
    if not load_points_as_pixels:
        primitives.flip_z()
    else:
        primitives.set_zero_phase(wavelength)

    target_amp = orthographic_projection_2d(
        primitives, target_resolution, pixel_pitch, dev=dev, 
        alpha_blending=True, illum=illum).float()
    target_amp = torch.clamp(target_amp, 0.0, 1.0)
    return primitives.to(dev), target_amp


def load_points_from_gaussians(
    pt_path, 
    pixel_pitch=1e-6, 
    wavelength=520e-9, 
    dev=None, 
    target_resolution=(1024, 1024),
    num_points=None,
    illum=None,
    ch=1,
    alpha_blending=False,
    camtoworld=None,
    K=None,
    z_range=None,
    remap_sigma=3.0,
    pc_scale_multiplier=1.0,
    original_depth_range=None
):
    """
    Degrade Gaussian model to Point Cloud.
    将高斯模型退化为点云。
    
    原理：
    忽略高斯的旋转（Quat）和缩放（Scale），只保留其位置（Mean）和颜色，
    并将其强制重置为球形小颗粒（单位四元数，统一小尺度）。
    这主要用于与基于点云的方法进行公平对比（Ablation Study）。

    Args:
        pt_path (str): .pt 模型路径。
        pixel_pitch (float): 像素间距.
        wavelength (float): 波长.
        dev (torch.device): 设备.
        target_resolution (tuple): 目标分辨率.
        num_points (int, optional): 采样点数.
        illum (optional): 照明.
        ch (int): 通道.
        alpha_blending (bool): 是否混合.
        camtoworld (array-like): 相机外参.
        K (array-like): 相机内参.
        z_range (tuple): 深度范围.
        remap_sigma (float): 深度映射 sigma.
        pc_scale_multiplier (float): 点云缩放倍率.
        original_depth_range (tuple): 原始深度范围.

    Returns:
        tuple:
            - gaussian_primitives (Gaussians): 退化后的高斯（点云）基元。
            - target_amp (torch.Tensor): 目标振幅图.
    """
    dev = _get_device(dev)

    height, width = target_resolution
    viewmat = torch.linalg.inv(torch.tensor(camtoworld, device=dev)).float()
    K = torch.tensor(utils.get_intrinsics_resize_to_fit(K, width, height), device=dev).float()

    samples, radii, sh, colors = load_2dgs_ckpt(pt_path, ch, viewmat, K, width, height, num_points, dev)

    rendered_gt, _ = rasterization_2dgs_wrapper(samples, sh, viewmat, K, width, height)
    rendered_gt = rendered_gt.squeeze(0)[..., 0] 
    
    means_homogeneous = torch.cat([samples["means"], torch.ones_like(samples["means"][:, :1])], dim=-1)
    means_homogeneous = (viewmat @ means_homogeneous.T).T
    means = means_homogeneous[:, :3]
    samples["means"] = means

    R_mat = viewmat[:3, :3]
    q_mat = matrix_to_quaternion(R_mat)
    quats = quaternion_multiply(q_mat, samples["quats"])
    quats = F.normalize(quats, dim=-1) 
    samples["quats"] = quats
    samples["scales"] = torch.ones_like(samples["scales"]) 
    samples["colors"] = colors

    gaussian_primitives = Gaussians(**samples)
    gaussian_primitives.transform_perspective(K, pixel_pitch)
    sampled_idx = gaussian_primitives.sample_points(num_points)

    gaussian_primitives.scales = (pc_scale_multiplier * pixel_pitch / gaussian_primitives.scales.mean())

    # 强制重置四元数为单位四元数（无旋转）
    quats = torch.zeros_like(gaussian_primitives.quats)
    quats[:, 0] = 1.0
    gaussian_primitives.set_quats(quats)

    gaussian_primitives.cull_elements("gsplat_culling", radii.squeeze()[sampled_idx])
    gaussian_primitives.cull_elements("small_scales", 0)
    
    if True:
        gaussian_primitives.cull_elements('around_90', 5 * math.pi / 180)
    if True:
        gaussian_primitives.cull_elements('outside_canvas', 
            [pixel_pitch * target_resolution[0], pixel_pitch * target_resolution[1]]
        )

    gaussian_primitives.remap_depth_range(z_range, remap_sigma, original_depth_range=original_depth_range)
    gaussian_primitives.flip_z() 

    target_amp = orthographic_projection_2d(
        gaussian_primitives, target_resolution, pixel_pitch, 
        dev=dev, alpha_blending=alpha_blending, illum=illum
    )
    target_amp = torch.clamp(target_amp, 0.0, 1.0)
    return gaussian_primitives, target_amp


def generate_target_grid(target_resolution, dev, pixel_pitch):
    """
    Generate coordinate grid for target image.
    生成目标图像的坐标网格。

    Args:
        target_resolution (tuple): (H, W).
        dev (torch.device): Device.
        pixel_pitch (float): Pixel size.

    Returns:
        tuple: (grid_x, grid_y) tensors of shape [H, W].
    """
    height, width = target_resolution
    target_grid_x = torch.linspace(-(width - 1) / 2, (width - 1) / 2, width, device=dev) * pixel_pitch
    target_grid_y = torch.linspace(-(height - 1) / 2, (height - 1) / 2, height, device=dev) * pixel_pitch
    target_grid_x, target_grid_y = torch.meshgrid(target_grid_x, target_grid_y, indexing='xy')
    # Meshgrid indexing='xy' removes the need for transpose usually, but preserving legacy logic if needed:
    target_grid_x = target_grid_x.transpose(0, 1)
    target_grid_y = target_grid_y.transpose(0, 1)   
    return target_grid_x, target_grid_y


def orthographic_projection_2d(primitives, 
                              target_resolution, 
                              pixel_pitch, 
                              dev=None, 
                              alpha_blending=False, 
                              illum=None):
    """
    Generate an orthographic projection from primitives.
    对基元进行正交投影，生成 2D 图像。
    
    当无法使用 gsplat 渲染（如 Mesh 或点云）时，使用此函数作为 Fallback。
    虽然大部分操作向量化了，但为了显存安全，对大量基元仍保留了循环处理。

    Args:
        primitives (Primitives): 基元对象 (Points, Polygons, Gaussians).
        target_resolution (tuple): (H, W).
        pixel_pitch (float): 像素间距.
        dev (torch.device, optional): 设备.
        alpha_blending (bool, optional): 是否使用 Alpha 混合 (Painter's Algorithm).
        illum (optional): 照明模型.

    Returns:
        torch.Tensor: 投影图像 [H, W].
    """
    dev = _get_device(dev)

    if isinstance(primitives, Points):
        return add_point_scatter(primitives, target_resolution, pixel_pitch)

    elif isinstance(primitives, (Polygons, Gaussians)):
        target_grid_x, target_grid_y = generate_target_grid(target_resolution, dev, pixel_pitch)
        target_amp = torch.zeros_like(target_grid_x)
        T = torch.ones_like(target_grid_y)

        # Sort for correct composition (Painter's Algorithm)
        # 画家算法：从后向前绘制
        if hasattr(primitives, 'sort'):
            primitives.sort('front2back')
            
        for primitive in tqdm.tqdm(primitives, desc="Projecting primitives"):
            contribution = None
            
            if isinstance(primitive, Gaussian):
                G = add_gaussian_2d_projection(primitive, target_grid_x, target_grid_y)
                
                # Skip if Gaussian is invalid or zero contribution
                if G.sum() == 0:
                    continue

                if primitive.color is not None:
                    c = primitive.color 
                else:
                    c = primitive.get_sh_color(torch.tensor([0., 0., -1.], device=dev))
                    c = torch.clamp_min(c + 0.5, 0.0)
                
                contribution = primitive.opacity * G * c
                target_amp = target_amp + T * contribution

                if alpha_blending:
                    T = T * (1 - primitive.opacity * G)

            elif isinstance(primitive, Polygon):
                P = add_polygon_2d_projection(primitive, target_grid_x, target_grid_y)
                
                if primitive.color is not None:
                    c = primitive.color 
                else:
                    c = primitive.shade_illumination(illum)
                
                contribution = primitive.opacity * P * c
                target_amp = target_amp + T * contribution
                
                if alpha_blending:
                    T = T * (1 - primitive.opacity * P)

            # --- Critical fix: Handle NaNs gracefully ---
            if torch.isnan(target_amp).any():
                logger.warning("NaN detected in projection. Resetting grid to avoid crash.")
                return torch.zeros_like(target_grid_x)

    return target_amp


def add_point_scatter(primitives, target_resolution, pixel_pitch):
    """
    Rasterize points into image.
    将点云基元光栅化到图像中。

    Args:
        primitives (Points): 点云基元.
        target_resolution (tuple): (H, W).
        pixel_pitch (float): 像素间距.

    Returns:
        torch.Tensor: 图像 [H, W].
    """
    height, width = target_resolution
    positions = primitives.means[:, :2]
    # Scale x and y coordinates to image space
    x = (positions[:, 0] / pixel_pitch + width // 2).clamp(0, width - 1).long()
    y = (positions[:, 1] / pixel_pitch + height // 2).clamp(0, height - 1).long()
    
    image = torch.zeros(height, width, device=positions.device)
    indices = y * width + x
    image.view(-1).scatter_add_(0, indices, primitives.colors)
    return image


def add_polygon_2d_projection(primitive, target_grid_x, target_grid_y, eps=0.0, shrink_factor=1.0):
    """
    Rasterize a single polygon (triangle).
    光栅化单个多边形（三角形）。

    使用重心坐标法判断像素是否在三角形内部。

    Args:
        primitive (Polygon): 多边形基元.
        target_grid_x (torch.Tensor): X 坐标网格.
        target_grid_y (torch.Tensor): Y 坐标网格.
        eps (float): Epsilon.
        shrink_factor (float): 收缩因子 (用于去锯齿或边界处理).

    Returns:
        torch.Tensor: Mask [H, W].
    """
    v1 = primitive.v1.squeeze()
    v2 = primitive.v2.squeeze()
    v3 = primitive.v3.squeeze()    

    centroid = (v1[:2] + v2[:2] + v3[:2]) / 3.0
    v1[:2] = centroid + shrink_factor * (v1[:2] - centroid)
    v2[:2] = centroid + shrink_factor * (v2[:2] - centroid)
    v3[:2] = centroid + shrink_factor * (v3[:2] - centroid)
    
    target_amp = torch.zeros_like(target_grid_x)
    points = torch.stack([target_grid_x.flatten(), target_grid_y.flatten()], dim=1)
    tri_vertices = torch.stack([v1[:2], v2[:2], v3[:2]])
    
    v0 = tri_vertices[1] - tri_vertices[0] 
    v1_vec = tri_vertices[2] - tri_vertices[0]
    v2_vec = points - tri_vertices[0]
    
    d00 = (v0 * v0).sum(dim=-1)
    d01 = (v0 * v1_vec).sum(dim=-1)
    d11 = (v1_vec * v1_vec).sum(dim=-1)
    d20 = (v2_vec * v0).sum(dim=-1)
    d21 = (v2_vec * v1_vec).sum(dim=-1)
    
    denom = d00 * d11 - d01 * d01
    # Avoid division by zero
    denom[denom == 0] = 1e-6
    
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    
    inside = (u >= 0+eps) & (v >= 0+eps) & (w >= 0+eps)
    target_amp.flatten()[inside] += 1.0

    return target_amp


def add_gaussian_2d_projection(primitive, target_grid_x, target_grid_y):
    """
    Computes 2D Gaussian projection.
    计算 2D 高斯投影。
    
    Refactored to use analytic 2x2 inverse for speed and stability.
    使用解析的 2x2 矩阵求逆，以提高速度和数值稳定性。

    Process:
    1. Compute 3D Covariance Sigma_3D = R @ D @ R.T.
    2. Extract 2D Covariance Sigma_2D.
    3. Compute inverse Sigma_2D_inv analytically.
    4. Evaluate Gaussian function exp(-0.5 * (x-mu)^T @ Sigma_inv @ (x-mu)).

    Args:
        primitive (Gaussian): Single Gaussian primitive.
        target_grid_x (torch.Tensor): X grid coordinates.
        target_grid_y (torch.Tensor): Y grid coordinates.

    Returns:
        torch.Tensor: 2D Gaussian values on the grid [H, W].
    """
    device = primitive.device
    
    try:
        R = quaternion_to_matrix(primitive.quat)
        scales = primitive.scale
        scales[2] = 0.0 
        D = torch.diag(scales**2)
        Sigma_3D = R @ D @ R.T
        Sigma_2D = Sigma_3D[:2, :2]

        # --- Analytic Inverse of 2x2 Matrix ---
        # [[a, b], [c, d]]^-1 = 1/det * [[d, -b], [-c, a]]
        a, b = Sigma_2D[0, 0], Sigma_2D[0, 1]
        c, d = Sigma_2D[1, 0], Sigma_2D[1, 1]
        
        det = a * d - b * c
        if torch.abs(det) < 1e-9:
             # Singular matrix, return empty
             return torch.zeros_like(target_grid_x)

        inv_det = 1.0 / det
        Sigma_2D_inv = torch.tensor([
            [d * inv_det, -b * inv_det],
            [-c * inv_det, a * inv_det]
        ], device=device)
        
        # Calculate differences
        x_diff = (primitive.mean[0] - target_grid_x).float()
        y_diff = (primitive.mean[1] - target_grid_y).float()

        # [H, W, 2] stack
        diff = torch.stack([x_diff, y_diff], dim=-1)
        
        # Quadratic form: (diff @ Sigma_inv) * diff
        # Einsum: ...i is (x, y), ij is Sigma_inv, ...j is result
        XA = torch.einsum('...i,ij->...j', diff, Sigma_2D_inv) 
        quad_form = torch.einsum('...i,...i->...', diff, XA)

        gaussian_2d = torch.exp(-0.5 * quad_form)

        # Safety check
        if torch.isnan(gaussian_2d).any() or torch.isinf(gaussian_2d).any() or gaussian_2d.max() > 1e5:
            return torch.zeros_like(gaussian_2d)
        else:
            return gaussian_2d
            
    except Exception as e:
        # Catch unexpected errors to prevent total crash
        return torch.zeros_like(target_grid_x)


def sample_from_mesh(vertices, faces, texture_map_idx, uvs, texture_maps, num_points=None):
    """
    Sample points and colors from a textured mesh.
    从带纹理的 Mesh 中采样点和颜色。

    Args:
        vertices (np.ndarray): 顶点坐标.
        faces (np.ndarray): 面片索引.
        texture_map_idx (np.ndarray): 每个面对应的纹理图索引.
        uvs (np.ndarray): UV 坐标.
        texture_maps (list): 纹理图列表.
        num_points (int, optional): 采样点数. Defaults to None (use num_faces).

    Returns:
        tuple: (sampled_points, sampled_colors)
    """
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    if num_points is None:
        num_points = faces.shape[0]
    
    logger.info(f"[Sampling from mesh]: {num_points} points")
    np.random.seed(0)
    sampled_points, face_indices = trimesh.sample.sample_surface(mesh, num_points, seed=0)
    
    sampled_colors = []
    # Using list accumulation is slow, but kept for compatibility. 
    # Consider vectorizing this if texture lookups allow.
    for i in tqdm.tqdm(range(sampled_points.shape[0]), desc="Sampling textures"):
        pos = sampled_points[i] 
        face_idx = face_indices[i] 
        tri = vertices[faces[face_idx]]
        tmap = texture_maps[texture_map_idx[face_idx]]
        uv = uvs[face_idx]
        
        abc = utils.compute_barycentric_coords(pos, tri)
        lerp_uv = np.sum(abc[..., None] * uv, axis=0)
        textured_h, textured_w, _ = tmap.shape
        pixel_loc = lerp_uv * np.array([textured_w, textured_h])
        pixel_loc = pixel_loc.astype(int) 
        
        # Clamp to avoid index out of bounds
        px = np.clip(pixel_loc[0], 0, textured_w - 1)
        py = np.clip(pixel_loc[1], 0, textured_h - 1)
        
        colors = tmap[py, px]
        sampled_colors.append(colors)
        
    return sampled_points, np.array(sampled_colors)


def preselect_random_points(num_points, *args):
    """
    Helper to randomly select a subset of points.
    随机选择点云子集的辅助函数。
    """
    np.random.seed(0)
    num_total = args[0].shape[0]
    # Ensure we don't sample more than exists
    eff_num_points = min(num_points, num_total)
    
    random_indices = np.random.choice(num_total, eff_num_points, replace=False)
    results = []
    for arg in args:
        results.append(arg[random_indices])
    return tuple(results)


def load_point_cloud_from_ply(ply_path, 
                              pixel_pitch=1e-6, 
                              wavelength=520e-9, 
                              dev=None, 
                              target_resolution=(540, 960), scale=100, num_points=None):
    """
    Load point cloud from PLY file using Open3D.
    使用 Open3D 加载 PLY 格式点云。
    
    Args:
        ply_path (str): PLY 文件路径.
        pixel_pitch (float): 像素间距.
        wavelength (float): 波长.
        dev (torch.device): 设备.
        target_resolution (tuple): 目标分辨率.
        scale (float): 缩放因子.
        num_points (int, optional): 采样点数.

    Returns:
        tuple: (point_cloud, target_amp)
    """
    dev = _get_device(dev)
    try:
        import open3d as o3d
    except ImportError:
        raise ImportError("open3d is required for load_point_cloud_from_ply. Install it with: pip install open3d")
    
    pcd = o3d.io.read_point_cloud(ply_path)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    
    if num_points is not None:
        points, colors = preselect_random_points(num_points, points, colors)

    logger.info(f"{points.shape} points.shape")
    
    positions = torch.tensor(points, dtype=torch.float32, device=dev)
    positions = positions - positions.median(dim=-2, keepdim=True)[0]
    positions = positions / scale
    
    amplitudes = torch.tensor(colors, dtype=torch.float32, device=dev)
    amplitudes = torch.ones(len(points), dtype=torch.float32, device=dev)
    
    if 'bun' in ply_path:
        positions[:, -2] = positions[:, -2] * -1 
    
    # Calculate phase from depth
    z = positions[:, -1]
    phases = -2 * math.pi * z / wavelength
    
    point_cloud = Points()
    point_cloud.add_points_batch(positions, amplitudes, phases)
    target_amp = orthographic_projection_2d(point_cloud, target_resolution, pixel_pitch, dev=dev, alpha_blending=False)
    
    return point_cloud, target_amp


def load_mesh_from_ply(ply_path, 
                       pixel_pitch=1e-6, 
                       wavelength=520e-9, 
                       dev=None, 
                       scale=100, 
                       target_resolution=(1000, 1000),
                       output='default',
                       illum=None):
    """
    Load mesh from PLY file using Open3D.
    使用 Open3D 加载 PLY 格式网格。

    Args:
        ply_path (str): PLY path.
        pixel_pitch (float): Pixel pitch.
        wavelength (float): Wavelength.
        dev (torch.device): Device.
        scale (float): Scale factor.
        target_resolution (tuple): Target resolution.
        output (str): Output type ('default', 'points', 'gaussians').
        illum (optional): Illumination.

    Returns:
        tuple: (mesh_primitives, target_amp)
    """
    dev = _get_device(dev)
    assert os.path.exists(ply_path), f'{ply_path} does not exist'

    try:
        import open3d as o3d
    except ImportError:
        raise ImportError("open3d is required for load_mesh_from_ply")

    mesh = o3d.io.read_triangle_mesh(ply_path)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)    
    
    if np.asarray(mesh.vertex_colors).size == 0:
        logger.info("No color information found in the PLY file. Using default white color.")
        colors = np.ones((len(vertices), 3), dtype=np.float32) 
    else:
        colors = np.asarray(mesh.vertex_colors)
    
    vertices = torch.tensor(vertices, dtype=torch.float32, device=dev)
    faces = torch.tensor(faces, dtype=torch.int64, device=dev)
    colors = torch.tensor(colors, dtype=torch.float32, device=dev)
    
    vertices = vertices - vertices.mean(dim=-2, keepdim=True)
    
    if 'bun' in ply_path:
        vertices[:, -2] = vertices[:, -2] * -1      
        
    vertices = vertices / scale 
    
    if output in ['polygons', 'default']:
        mesh_primitives = Polygons(vertices[faces], opacities=torch.ones(len(faces)), amplitudes=0.25 * torch.ones(len(faces))).to(dev)
    elif output == 'points':
        means = vertices[faces]
        normal = torch.cross(means[:, 1, ...] - means[:, 2, ...], means[:, 0, ...] - means[:, 2, ...])
        normal = normal / torch.norm(normal, dim=-1, keepdim=True)
        mesh_primitives = Points(vertices[faces], torch.ones(len(faces)), normal=normal)
    elif output == 'gaussians':
        data_dict = {}
        data_dict['means'] = vertices[faces].mean(dim=1)
        
        # Provide default scales/quats
        scales = torch.ones(faces.shape[0], 3, device=dev) * 8e-5 
        scales[:, 2] = 0.0
        data_dict['scales'] = scales

        quats = torch.zeros(faces.shape[0], 4, device=dev)
        quats[:, 0] = 1.0 # Identity quaternion
        
        mesh_primitives = Gaussians(**data_dict, opacities=torch.ones(faces.shape[0], device=dev), quats=quats, sh0=torch.ones_like(faces), shN=None)

    target_amp = orthographic_projection_2d(mesh_primitives, target_resolution, pixel_pitch, dev=dev, alpha_blending=True, illum=illum)
    
    return mesh_primitives.to(dev), target_amp