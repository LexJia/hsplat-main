"""
A script to implement CGH algorithms using primitives.

Released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC):
  - License is for non-commercial use only (contact Stanford for commercial licensing).
  - Provided as-is, without warranties.
  - Please cite our work if you use any code, data, or publish research based on this.

Article:
S. Choi, B. Chao, J. Yang, M. Gopakumar, G. Wetzstein
"Gaussian Wave Splatting for Computer-generated Holography",
ACM Transactions on Graphics (Proc. SIGGRAPH 2025)
"""

import os
import math
import logging
import numpy as np

import tqdm
import torch
import torch.nn.functional as F
import imageio

import utils

from load_data import generate_target_grid
from primitives import Point, Polygon, Gaussian, Points, Polygons, Gaussians
from propagations import ASM_parallel
from cuda._wrapper import cgh_gaussians_naive

logger = logging.getLogger(__name__)

def get_cgh_method(cfg):
    """Return the selected CGH method based on the configuration.
    根据配置返回选定的 CGH（计算全息）生成方法。
    """
    if cfg.method in ["naive-slow", "naive_slow"]:
        logger.info('Using naive-slow method ...')
        return naive_cgh_from_primitives
    elif cfg.method in ["naive-fast", "naive_fast"]:
        logger.info('Using naive-fast method ...')
        return naive_cgh_from_primitives_fast
    elif cfg.method in ["silhouette", "silhouette-based", "silhouette_based"]:
        logger.info('Using silhouette-based method ...')
        return silhouette_based_method
    elif cfg.method in ["alpha-wave-blending", "alpha_wave_blending"]:
        logger.info('Using alpha-wave-blending method ...')
        return alpha_wave_blending
    else:
        raise ValueError(f"Unsupported CGH method: {cfg.method}")

def ifft(a):
    """Centered 2D IFFT with orthonormal normalization.
    二维中心化逆傅里叶变换。
    使用 'ortho' 归一化以保证能量守恒。
    ifftshift 用于将零频分量移动到频谱中心。
    """
    return torch.fft.ifftshift(torch.fft.ifftn(torch.fft.fftshift(a, dim=(-2, -1)), dim=(-2, -1), norm='ortho'), dim=(-2, -1))

def fft(a):
    """Centered 2D FFT with orthonormal normalization.
    二维中心化傅里叶变换。
    使用 'ortho' 归一化。
    """
    return torch.fft.ifftshift(torch.fft.fftn(torch.fft.fftshift(a, dim=(-2, -1)), dim=(-2, -1), norm='ortho'), dim=(-2, -1))

def lateral_shift(input_wavefront, shift, pixel_pitch, resolution_hologram):
    """
    Laterally shift the wavefront by the specified vector.
    在空间域对波前进行横向平移。
    
    实现原理：
    通过构建仿射变换矩阵（theta），使用 grid_sample 对波前进行重采样。
    注意：这里是在全息图平面上移动，对应于改变重建图像在视场中的位置。
    
    Args:
        input_wavefront: 输入波前复振幅
        shift: (dx, dy) 平移量，单位通常是米
        pixel_pitch: 像素间距
        resolution_hologram: 全息图分辨率 (H, W)
    """
    x_scale = resolution_hologram[-1] / input_wavefront.shape[-1]
    y_scale = resolution_hologram[-2] / input_wavefront.shape[-2]
    theta = torch.tensor([
        [x_scale, 0, -2 * shift[0] / pixel_pitch * x_scale / resolution_hologram[-1]],
        [0, y_scale, -2 * shift[1] / pixel_pitch * y_scale / resolution_hologram[-2]]
    ],
        device=input_wavefront.device,
        dtype=torch.get_default_dtype()
    ).unsqueeze(0)

    grid = F.affine_grid(theta, (1, 1, *resolution_hologram), align_corners=False)
    output_wavefront = utils.grid_sample_complex(input_wavefront, grid, align_corners=False, mode='nearest')
    return output_wavefront

def cgh_from_point(primitive, cfg):
    """
    Generate hologram for a point primitive via slow FFT-based method.
    通过慢速 FFT 方法生成点基元的全息图。
    
    原理：
    1. 在点基元的深度 z 处创建一个子全息图，中心为该点的振幅和相位。
    2. 使用角谱法 (ASM) 将该波前传播到 z=0 平面。
    3. 在空间域进行横向平移，将波前移动到点的 (x, y) 位置。
    """
    z = primitive.position[-1]
    try:
        subhologram_size = abs(z) * math.tan(math.asin(cfg.wavelength / cfg.pixel_pitch))
        subhologram_size = math.ceil(subhologram_size.item() / cfg.pixel_pitch)
        subhologram_size = 2 * subhologram_size + 1
    except Exception:
        subhologram_size = 3

    input_wavefront = torch.zeros(
        1, 1, subhologram_size, subhologram_size, dtype=torch.complex64, device=cfg.dev)
    input_wavefront[..., subhologram_size // 2, subhologram_size // 2] = (
        primitive.amplitude * torch.exp(1j * primitive.phase)
    )

    asm = ASM_parallel(cfg)
    propagated_wavefront = asm(input_wavefront, z)
    output_wavefront = lateral_shift(propagated_wavefront, primitive.position[:2],
                                     cfg.pixel_pitch, cfg.resolution_hologram)
    return output_wavefront

def cgh_from_triangle(primitive, cfg, prev_wavefront=None):
    """
    Compute the wavefront from a triangle primitive.
    计算三角形基元的波前。调用 fully_analytic_cgh_basic 实现。
    """
    wavefront = fully_analytic_cgh_basic(
        primitive, cfg, shape='triangle', prev_wavefront=prev_wavefront)

    if torch.is_tensor(wavefront) and torch.isnan(wavefront).any():
        raise ValueError('wavefront is nan')

    return wavefront

def cgh_from_gaussian(primitive, cfg, prev_wavefront=None, frequency_grid=None):
    """
    Compute the wavefront from a single Gaussian primitive.
    计算单个高斯基元的波前。调用 fully_analytic_cgh_gaussian 实现。
    """
    wavefront = fully_analytic_cgh_gaussian(
        primitive,
        cfg,
        shape='gaussian',
        prev_wavefront=prev_wavefront,
        frequency_grid=frequency_grid
    )

    if torch.is_tensor(wavefront) and torch.isnan(wavefront).any():
        raise ValueError('wavefront is nan')

    return wavefront

def cgh_from_gaussians_fast(primitives, cfg, prev_wavefront=None):
    """
    Compute the wavefront from Gaussian primitives (batched CUDA implementation).
    批量计算高斯基元集的波前（CUDA 加速实现）。
    """
    wavefront = fully_analytic_cgh_gaussians_fast(
        primitives, cfg, shape='gaussian', prev_wavefront=prev_wavefront)

    if torch.isnan(wavefront).any():
        raise ValueError('wavefront is nan')

    return wavefront

def cgh_from_primitive(primitive, cfg, prev_wavefront=None, frequency_grid=None):
    """
    Dispatch wavefront computation for an individual primitive type.
    基元波前计算的分发函数。
    根据基元类型（Point, Polygon, Gaussian）调用相应的计算函数。
    """
    if isinstance(primitive, Point):
        return cgh_from_point(primitive, cfg)
    elif isinstance(primitive, Polygon):
        return cgh_from_triangle(primitive, cfg, prev_wavefront=prev_wavefront)
    elif isinstance(primitive, Gaussian):
        return cgh_from_gaussian(primitive, cfg, prev_wavefront=prev_wavefront, frequency_grid=None)
    else:
        raise TypeError('Unsupported primitive type: {}'.format(type(primitive)))

def cgh_from_primitives_fast(primitives, cfg, prev_wavefront=None):
    """
    Batched fast wavefront computation for primitives collection.
    基元集合的批量快速波前计算接口。
    目前主要支持 Gaussians 类型的批量计算。
    """
    if isinstance(primitives, Gaussians):
        return cgh_from_gaussians_fast(primitives, cfg, prev_wavefront=prev_wavefront)
    else:
        raise TypeError('Unsupported primitives container: {}'.format(type(primitives)))

def naive_cgh_from_primitives(primitives, cfg):
    """
    Generate a mid-plane hologram (Wavefront Recording Plane, WRP) from primitives using PyTorch (single-threaded).
    朴素 CGH 生成算法（慢速参考实现）。
    
    原理：
    线性叠加法。遍历每个基元，独立计算其在全息面上的复振幅分布，然后简单相加。
    不处理基元之间的相互遮挡关系。
    """
    # Setup target grid (not actually used in this basic implementation, but preserved for future compatibility)
    # 生成目标网格坐标（在此基础实现中未使用，但保留以兼容未来扩展）
    _ = generate_target_grid(cfg.resolution_hologram, cfg.dev, cfg.pixel_pitch)

    # Initialize the wavefront as zeros
    # 初始化全息面波前为全零复数张量 [1, 1, H, W]
    wavefront = torch.zeros(
        1, 1, *cfg.resolution_hologram, dtype=torch.complex64, device=cfg.dev)
    
    # 透射率 T 初始化为全 1（假设初始完全透明）
    # 注意：在朴素算法中，T 并没有动态更新，因此实际上没有处理遮挡
    T = torch.ones_like(wavefront)

    # Main primitive rendering loop
    # 遍历所有基元进行渲染
    for primitive in tqdm.tqdm(primitives):
        # 计算单个基元在全息面上的波前分布
        # cgh_from_primitive 会根据基元类型（如点、三角形、高斯）调用相应的解析计算函数
        occluded_wavefront = cgh_from_primitive(
            primitive, cfg, prev_wavefront=wavefront)
        
        # 阈值过滤：将振幅小于 epsilon 的微弱波前置零，减少噪声干扰
        # 这里的操作是：如果 abs > epsilon 则保留原值，否则设为 0（相位设为 0）
        occluded_wavefront = (
            occluded_wavefront * (occluded_wavefront.abs() > cfg.threshold_epsilon)
            + torch.zeros_like(occluded_wavefront) * torch.exp(1j * torch.zeros_like(occluded_wavefront))
            #第二部分相当于加0，强行构造了一个带有虚部结构（即使虚部是0）的复数张量 ，确保加法操作是在纯复数域内完成的，避免任何隐式的类型转换风险
        )
        
        # 获取基元颜色（作为振幅调制因子）
        c = primitive.color
        
        # 波前相干叠加
        # 公式：U_total = U_total + T * opacity * U_obj * color
        # 由于 T 始终为 1，这实际上就是简单的线性叠加：U_total += opacity * U_obj * color
        wavefront = wavefront + T * primitive.opacity * occluded_wavefront * c

    return wavefront

def naive_cgh_from_primitives_fast(primitives, cfg):
    """
    Generate a mid-plane hologram using fast CUDA kernel implementation.
    naive_cgh_...:提供了一些基础/慢速的参考实现用于对比。
    朴素 CGH 算法的快速实现。
    使用 CUDA 内核批量计算所有基元的波前并叠加，依然不处理遮挡。
    """
    logger.info("Using naive fast CGH method")
    wavefront = torch.zeros(
        1, 1, *cfg.resolution_hologram, dtype=torch.complex64, device=cfg.dev)

    # Batched, CUDA version of cgh_from_primitive:
    wavefront = cgh_from_primitives_fast(primitives, cfg)
    return wavefront

def silhouette_based_method(primitives, cfg):
    """
    Generates a mid-plane hologram using silhouette-based occlusion handling.
    基于轮廓遮挡（Silhouette）的 CGH 生成方法。
    
    原理：
    1. 将基元按深度从后向前排序 (Back-to-Front)。
    2. 逐层累积波前。
    3. 对于每个新加入的基元，计算其波前，并利用其不透明度（Opacity）和振幅作为遮挡蒙版 (Mask)。
    4. 当前总波前被新基元遮挡的部分减弱，并叠加新基元的波前。
    
    公式：
    U_new = (1 - |U_obj| * alpha) * U_old + U_obj * color * alpha
    其中 U_obj 是当前基元的波前，alpha 是不透明度。
    """
    # Setup grid and frequency grid for mask operations as needed
    target_grid_x, target_grid_y = generate_target_grid(cfg.resolution_hologram, cfg.dev, cfg.pixel_pitch)
    wavefront = torch.zeros(
        1, 1, *cfg.resolution_hologram, dtype=torch.complex64, device=cfg.dev)
    frequency_grid = utils.make_freq_grid(cfg)

    primitives.sort('back2front')
    asm_prop = ASM_parallel(cfg)
    prev_z = None
    cfg.return_at_object_depth = True

    for primitive in tqdm.tqdm(primitives):
        if prev_z is not None:
            # 将之前累积的波前传播到当前基元的深度平面
            propagated_wavefront = asm_prop(wavefront, primitive.z())
        else:
            propagated_wavefront = wavefront

        prev_z = primitive.z()
        # 计算当前基元在其自身深度的波前
        object_wavefront, phase_compensation = cgh_from_primitive(primitive, cfg)
        # 修正相位（如果需要）
        object_wavefront = asm_prop(object_wavefront, primitive.z(), linear_conv=False, phase_compensation=phase_compensation)
        object_wavefront = (
            object_wavefront * (object_wavefront.abs() > cfg.threshold_epsilon)
            + torch.zeros_like(object_wavefront) * torch.exp(1j * torch.zeros_like(object_wavefront))
        )
        c = primitive.color
        
        # 遮挡混合核心逻辑
        wavefront = (
            (1 - object_wavefront.abs() * primitive.opacity) * propagated_wavefront
            + object_wavefront * c * primitive.opacity
        )

        # 将混合后的波前传播回全息面 (z=0)，以便下一轮循环使用
        wavefront = asm_prop(wavefront, -primitive.z())

    return wavefront

def alpha_wave_blending(primitives, cfg):
    """
    Alpha Wave Blending (AWB) method for occlusion-aware rendering of primitives.
     实现了 GWS 的核心逻辑，处理多个高斯体的前后遮挡和波场叠加。
     Alpha Wave Blending (AWB) 算法。
     这是 Gaussian Wave Splatting 的核心算法，用于正确处理波前域中的半透明和遮挡关系。
     
     原理：
     与传统的 Alpha Blending 类似，但在全息图的波前域（Wavefront Domain）进行操作。
     使用累积透射率 (Accumulated Transmittance, T) 来模拟光线穿过多个半透明物体的过程。
     
     公式：
     U_total = sum( T_i * alpha_i * U_i )
     其中：
     - U_i: 第 i 个基元的波前（传播到全息面 z=0）
     - alpha_i: 第 i 个基元的不透明度
     - T_i: 到达第 i 个基元时的剩余透射率 (T_i = prod(1 - alpha_j) for j < i)
     
     Args:
        primitives: 基元集合
        cfg: 配置对象
    """
    assert cfg.return_at_object_depth, 'return_at_object_depth must be True for alpha wave blending'
    frequency_grid = utils.make_freq_grid(cfg)
    _ = generate_target_grid(cfg.resolution_hologram, cfg.dev, cfg.pixel_pitch)
    wavefront = torch.zeros(
        1, 1, *cfg.resolution_hologram, dtype=torch.complex64, device=cfg.dev
    )
    # 按深度从前向后排序 (Front-to-Back)，以便正确计算累积透射率 T
    primitives.sort('front2back' if cfg.order_front2back else 'back2front')
    asm_prop = ASM_parallel(cfg)
    # 初始化累积透射率 T 为 1（完全透明）
    T = torch.ones_like(wavefront)

    for primitive in tqdm.tqdm(primitives):
        # 计算基元在自身的局部波前（不含传播）
        object_wavefront, phase_compensation = cgh_from_primitive(
            primitive, cfg, frequency_grid=frequency_grid
        )

        # Optionally add Gaussian-distributed random phase
        # 可选：添加随机相位以减少散斑噪声或模拟漫反射表面
        if cfg.random_sigma_gaussian > 0.0:
            object_wavefront = object_wavefront * torch.exp(
                1j * torch.randn_like(object_wavefront) * cfg.random_sigma_gaussian
            )

        c = primitive.color

        # Compute the splatted wavefront at the SLM plane
        # 将当前基元的波前传播到 SLM 平面 (z=0)
        # 这里的关键是乘以当前的累积透射率 T 和不透明度 opacity
        splatted_object_wavefront = asm_prop(
            T * primitive.opacity * c * object_wavefront,
            0.0,
            linear_conv=False,
            phase_compensation=phase_compensation,
        )

        if cfg.threshold_epsilon > 0.0:
            splatted_object_wavefront = splatted_object_wavefront * (
                splatted_object_wavefront.abs() > cfg.threshold_epsilon
            )

        if cfg.order_front2back:
            wavefront = wavefront + splatted_object_wavefront

        # Occlusion mask propagation for alpha wave blending
        # 更新遮挡蒙版（累积透射率 T）
        if cfg.alpha_wave_blending:
            # 计算当前基元造成的遮挡 alpha_u
            alpha_u = primitive.opacity * object_wavefront.abs()
            alpha_u = alpha_u * (alpha_u > cfg.threshold_epsilon)
            if cfg.threshold_binary_gaussian > 0.0:
                # Threshold makes alpha_u binary; activations below threshold suppressed to 0.
                # 如果设置了二值化阈值，将遮挡蒙版二值化
                alpha_u = (alpha_u > cfg.threshold_binary_gaussian).float()

            # T accumulates occlusion masks, i.e., what gets masked by front objects
            # 更新 T：剩下的光 = 之前的光 * (1 - 当前遮挡)
            T = T * (1 - alpha_u)

    return wavefront

def angular_spectrum_reference(fx, fy, shape='triangle'):
    """
    Generate reference angular spectrum (AS) for a few primitive shapes.
    生成基本几何形状（三角形、圆形、高斯）的参考角谱。
    这些角谱是在标准位置（通常是中心化、无旋转）下的频域解析表达式。
    """
    if shape == 'triangle':
        # Reference: Zhang et al., Polygon CGH review paper; Applied Optics, 2022
        # 三角形的解析角谱公式（基于 Zhang et al.）
        G0 = ((torch.exp(-1j * 2 * torch.pi * fx) - 1) / ((2 * torch.pi) ** 2 * fx * fy)) + \
             ((1 - torch.exp(-1j * 2 * torch.pi * (fx + fy))) / ((2 * torch.pi) ** 2 * fy * (fx + fy))
        )

        # 处理频率为 0 的奇异点 (Singularity Handling)
        G0[(fx == 0) & (fy != 0)] = ((1 - torch.exp(-1j * 2 * torch.pi * fy[(fx == 0) & (fy != 0)])) /
                                     (2 * torch.pi * fy[(fx == 0) & (fy != 0)]) ** 2) - \
                                    (1j / (2 * torch.pi * fy[(fx == 0) & (fy != 0)]))

        G0[(fx != 0) & (fy == 0)] = ((torch.exp(-1j * 2 * torch.pi * fx[(fx != 0) & (fy == 0)]) - 1) /
                                     (2 * torch.pi * fx[(fx != 0) & (fy == 0)]) ** 2) + \
                                   (1j * torch.exp(-1j * 2 * torch.pi * fx[(fx != 0) & (fy == 0)])) / \
                                   (2 * torch.pi * fx[(fx != 0) & (fy == 0)])

        G0[(fx == fy) & (fx == 0)] = 0.5
        G0[(fx == -fy) & (fx != 0)] = ((1 - torch.exp(1j * 2 * torch.pi * fy[(fx == -fy) & (fx != 0)])) /
                                       (2 * torch.pi * fy[(fx == -fy) & (fx != 0)]) ** 2) + \
                                      (1j / (2 * torch.pi * fy[(fx == -fy) & (fx != 0)]))
    elif shape == 'rectangle':
        raise NotImplementedError("Rectangle angular spectrum not implemented")
    elif shape == 'circle':
        # Reference angular spectrum for circles
        # 圆形的解析角谱：一阶贝塞尔函数 (J1)
        G0 = torch.special.bessel_j1(2 * torch.pi * torch.sqrt(fx**2 + fy**2)) / torch.sqrt(fx**2 + fy**2)
    elif shape == 'gaussian':
        # Reference angular spectrum of a gaussian is another gaussian
        # 高斯的解析角谱：仍然是高斯函数
        # 傅里叶变换特性：高斯的傅里叶变换是高斯
        G0 = 2 * torch.pi * torch.exp(-(2 * torch.pi)**2 * (fx**2 + fy**2) / 2)
    else:
        raise ValueError("Unknown shape for angular_spectrum_reference: {}".format(shape))
    return G0

def fully_analytic_cgh_basic(
    primitive, cfg, shape='triangle', return_angular_spectrum=False, *args, **kwargs
):
    """
    Analytic angular spectrum computation for triangle elements.
    Returns (optionally) phase compensation for occlusion handling. Output is always (x, y, z) ordering.
    
    三角形基元的解析角谱计算。
    原理：通过仿射变换将任意三角形映射到参考直角三角形，利用傅里叶变换的旋转和缩放性质计算角谱。
    """
    try:
        sgn = primitive.normal[2] / primitive.normal[2].abs()
        X = torch.cat([primitive.v1, primitive.v2, primitive.v3], dim=1)  # (3,3)
        fx, fy, fz = utils.make_freq_grid(cfg)
        n = primitive.normal
        # 计算旋转矩阵，将三角形法线对齐到 Z 轴
        R = utils.get_rotation_matrix(n)
        coord = X[:, 0]
        # 旋转顶点坐标
        Xl = R @ X
        c = -Xl[:, 0]
        Xl = Xl - Xl[:, 0:1]

        detXl = Xl[0, 2] * Xl[1, 1] - Xl[1, 2] * Xl[0, 1]
        if detXl == 0:
            raise ValueError('Degenerate triangle: vertices are collinear.')

        # 计算仿射变换矩阵 A
        A = torch.tensor(
            [
                [Xl[1, 1] - Xl[1, 2], -Xl[0, 1] + Xl[0, 2]],
                [-Xl[1, 2], Xl[0, 2]],
            ],
            device=X.device,
        ) / detXl

        # 旋转频率网格
        flx, fly, flz = utils.rotate_frequency_grid(R, fx, fy, fz, cfg.wavelength)
        uc = torch.tensor([0.0, 0.0, 1.0], device=X.device)
        du = (R @ uc) / cfg.wavelength
        fx_l_offset = flx - du[0]
        fy_l_offset = fly - du[1]
        # 在变换后的频率空间采样参考角谱
        fx_ref, fy_ref = utils.rotate_frequency_grid(torch.inverse(A.t()), fx_l_offset, fy_l_offset)

        G0 = angular_spectrum_reference(fx_ref, fy_ref, shape=shape)
        # 根据雅可比行列式缩放幅值
        Gl = G0 / torch.det(A)

        if cfg.phase_matching and not cfg.return_at_object_depth:
            Gl = Gl * torch.exp(1j * 2 * torch.pi / cfg.wavelength * coord[2])

        # Triangle's AS in world space
        # 转换回世界坐标系的角谱
        G = Gl * flz / fz * torch.exp(-1j * 2 * torch.pi * (fx * coord[0] + fy * coord[1]))
        if not cfg.return_at_object_depth:
            G = G * torch.exp(-1j * 2 * torch.pi * fz * coord[2])

        G = G.unsqueeze(0).unsqueeze(0)
        # 逆傅里叶变换得到波前
        wavefront = torch.fft.fftshift(
            torch.fft.ifftn(
                torch.fft.ifftshift(G, dim=(-2, -1)),
                dim=(-2, -1),
                norm='backward'
            ),
            dim=(-2, -1)
        )
        wavefront = utils.crop_image(wavefront, cfg.resolution_hologram)
        normalization_factor = 1 / (cfg.pixel_pitch**2)
        wavefront = wavefront * normalization_factor

        if cfg.return_at_object_depth:
            phase_comp = 2 * torch.pi / cfg.wavelength * coord[2] - 2 * torch.pi * fz * coord[2]
            return sgn * wavefront, phase_comp
        else:
            return sgn * wavefront, None
    except Exception as e:
        logger.info(f'Error in fully_analytic_cgh_basic: {e}')
        zeros = torch.zeros(cfg.resolution_hologram, device=cfg.dev)
        if cfg.return_at_object_depth:
            return zeros, zeros
        else:
            return zeros, None

def fully_analytic_cgh_gaussian(
    primitive, cfg, shape='gaussian', return_angular_spectrum=False, frequency_grid=None, *args, **kwargs
):
    """
    Compute analytically the CGH of an individual Gaussian primitive.
    实现了高斯波前溅射的核心数学公式（解析角谱法）。
    
    原理：
    利用高斯函数的傅里叶变换性质，直接在频域计算旋转、缩放后的高斯基元的角谱。
    
    步骤：
    1. 获取高斯的旋转（四元数）和缩放参数。
    2. 构建仿射变换矩阵 A（包含旋转和缩放）。
    3. 在频域应用坐标变换：
       u' = (A^T)^(-1) * u
    4. 计算标准高斯的参考角谱。
    5. 应用平移相位因子（Shift Theorem）。
    6. 逆傅里叶变换得到空域波前。
    """
    return_at_object_depth = cfg.return_at_object_depth

    if frequency_grid is None:
        fx, fy, fz = utils.make_freq_grid(cfg)
    else:
        fx, fy, fz = frequency_grid

    # Euler angles from quaternion
    # 从四元数提取欧拉角
    theta_x, theta_y, theta_z = utils.quaternion_to_euler_angles_zyx(primitive.quat)

    # 构建旋转矩阵
    Rx = utils.coordinate_rotation_matrix('x', -theta_x).to(primitive.device)
    Ry = utils.coordinate_rotation_matrix('y', -theta_y).to(primitive.device)
    # 构建缩放矩阵的逆 Sinv
    Sinv = torch.diag(1 / primitive.scale[:2])
    R = (Ry @ Rx)
    coord = primitive.mean
    Rz = utils.coordinate_rotation_matrix('z', -theta_z).to(primitive.device)
    
    # 组合变换矩阵 A = Sinv * Rz_2D
    # 这里处理的是局部 2D 变换
    A = Sinv @ Rz[:2, :2]

    # 旋转频率网格 (Global Rotation)
    flx, fly, flz = utils.rotate_frequency_grid(R, fx, fy, fz, cfg.wavelength)
    uc = torch.tensor([0.0, 0.0, 1.0], device=primitive.device)
    # 计算频域偏移
    du = (R @ uc) / cfg.wavelength
    fx_l_offset = flx - du[0]
    fy_l_offset = fly - du[1]
    
    # 在变换后的局部频域采样参考角谱
    # 对应公式：u_ref = (A^T)^(-1) * u_local
    fx_ref, fy_ref = utils.rotate_frequency_grid(torch.inverse(A.t()), fx_l_offset, fy_l_offset)

    G0 = angular_spectrum_reference(fx_ref, fy_ref, shape='gaussian')
    # 幅值缩放
    Gl = G0 / torch.det(A)
    if cfg.phase_matching and not return_at_object_depth:
        Gl = Gl * torch.exp(1j * 2 * torch.pi / cfg.wavelength * coord[2])

    # 添加平移相位因子 (Shift Theorem)
    # 对应公式：exp(-i * 2pi * (fx*x + fy*y + fz*z))
    G = Gl * flz / fz * torch.exp(-1j * 2 * torch.pi * (fx * coord[0] + fy * coord[1]))
    if not return_at_object_depth:
        G = G * torch.exp(-1j * 2 * torch.pi * fz * coord[2])

    G = G.unsqueeze(0).unsqueeze(0)
    # IFFT 得到波前
    wavefront = torch.fft.fftshift(
        torch.fft.ifftn(
            torch.fft.ifftshift(G, dim=(-2, -1)),
            dim=(-2, -1),
            norm='backward'
        ),
        dim=(-2, -1)
    )
    wavefront = utils.crop_image(wavefront, cfg.resolution_hologram)
    normalization_factor = 1 / (cfg.pixel_pitch**2)
    wavefront = wavefront * normalization_factor

    if return_at_object_depth:
        # 如果需要在物体深度返回波前，计算相位补偿
        phase_compensation = 2 * torch.pi / cfg.wavelength * coord[2] - 2 * torch.pi * fz * coord[2]
        return wavefront, phase_compensation
    else:
        if return_angular_spectrum:
            return wavefront, G
        else:
            return wavefront

def fully_analytic_cgh_gaussians_fast(
    primitives, cfg, shape='gaussian', return_angular_spectrum=False, *args, **kwargs
):
    """
    Batched, CUDA implementation of analytic Gaussian CGH. Accepts a Primitives container (with .means, .quats, etc).
    批量、CUDA 加速的解析高斯 CGH 实现。
    
    特点：
    1. 使用 PyTorch 的批量操作处理所有高斯的参数（旋转、缩放、位置）。
    2. 调用 CUDA 自定义核函数 (cgh_gaussians_naive) 在频域一次性累加所有高斯的角谱。
    3. 最后只做一次 IFFT，大大提高了效率。
    """
    # 获取计算设备和颜色数据
    device = primitives.means.device
    colors = primitives.colors

    # Compute frequency grid
    # 生成频率网格 (fx, fy, fz)，对应于全息图的频域坐标
    fx, fy, fz = utils.make_freq_grid(cfg)
    # 将四元数批量转换为欧拉角，用于构建旋转矩阵
    theta_x, theta_y, theta_z = utils.quaternion_to_euler_angles_zyx(primitives.quats)

    # 批量构建旋转和变换矩阵
    # 1. 计算绕 X、Y 轴的旋转矩阵 (Batch Size, 3, 3)
    Rx = utils.coordinate_rotation_matrix('x', -theta_x, keep_channel_dim=True).to(device)
    Ry = utils.coordinate_rotation_matrix('y', -theta_y, keep_channel_dim=True).to(device)
    # 2. 构建缩放矩阵的逆 Sinv (Batch Size, 2, 2)，因为高斯是 2D 的，只取前两个维度
    Sinv = torch.diag_embed(1 / primitives.scales[..., :2])
    # 3. 组合旋转矩阵 R = Ry * Rx
    R = torch.bmm(Ry, Rx)
    # 4. 计算高斯中心在局部坐标系下的位置 c = -R * mean
    #    这里 squeeze/unsqueeze 是为了匹配矩阵乘法的维度要求
    c = torch.bmm(-R, primitives.means.unsqueeze(-1)).squeeze(-1)#把中心点搬到高斯的局部坐标系里
    # 5. 计算绕 Z 轴的旋转矩阵
    Rz = utils.coordinate_rotation_matrix('z', -theta_z, keep_channel_dim=True).to(device)
    # 6. 构建最终的仿射变换矩阵 A = Sinv * Rz_2D
    #    这个矩阵 A 描述了高斯椭圆的形状和方向
    A = torch.bmm(Sinv, Rz[..., :2, :2])
    # 7. 预计算 A 的转置逆矩阵 (A^T)^(-1) 和行列式 det(A)
    #    这些参数将直接传入 CUDA 核函数，用于频域坐标变换
    A_inv_T = torch.inverse(A.transpose(-1, -2))#用来“把当前频率点变换到标准高斯那里去查值”
    A_det = torch.det(A)#用来“把当前频率点变换到标准高斯那里去查值”
    
    # 预计算频域参数
    # 定义单位向量 uc = [0, 0, 1]，表示局部坐标系的 Z 轴方向
    uc = torch.tensor([0.0, 0.0, 1.0], device=device).unsqueeze(0).expand(R.shape[0], -1)
    # R 的转置，用于将向量从全局坐标系转换回局部坐标系
    R_T = R.transpose(-1, -2)
    # 计算局部角谱的平移量 (Local Angular Spectrum Shift)
    # 物理意义：基元中心 c 在旋转后的局部坐标系 Z 轴上的投影，用于相位补偿
    #从 c 里抽出“沿局部法线方向（z）的位移”
    local_AS_shift = torch.sum(uc * torch.bmm(R_T, c.unsqueeze(-1)).squeeze(-1), dim=-1)
    # 计算“沿局部法线方向（z）的倾斜角度”
    du = torch.bmm(R, uc.unsqueeze(-1)).squeeze(-1) / cfg.wavelength #把 uc 投影到局部 z 方向，再除以波长就是“沿局部法线方向（z）的倾斜角度”

    # Generate random phases if configured
    if getattr(cfg, "random_sigma_gaussian", 0.0) > 0.0:
        # Generate Gaussian noise N(0, sigma)
        random_phases = torch.randn(primitives.means.shape[0], device=device, dtype=primitives.means.dtype) * cfg.random_sigma_gaussian
    else:
        random_phases = torch.zeros(primitives.means.shape[0], device=device, dtype=primitives.means.dtype)

    # Compute Nyquist limit based on pixel pitch
    nyquist_limit = 1.0 / (2.0 * cfg.pixel_pitch)

    # CUDA kernel for summing up all Gaussians in a single pass in Fourier domain:
    # Iterate over color channels
    # 使用 CUDA 核函数在频域累加
    G_list = []
    # 确保颜色通道维度正确
    if len(colors.shape) == 1:
        colors = colors.unsqueeze(-1)
    
    num_channels = colors.shape[1]
    
    # 遍历每个颜色通道 (R, G, B)
    for ch in range(num_channels):
        color_ch = colors[:, ch]
        
        # 调用 C++/CUDA 扩展函数 cgh_gaussians_naive
        # 该函数会在 GPU 上并行计算所有高斯的角谱并累加到 G_real_ch, G_imag_ch 中
        # 输入参数必须是连续内存 (.contiguous())
        G_real_ch, G_imag_ch = cgh_gaussians_naive(
            fx.contiguous(),
            fy.contiguous(),
            fz.contiguous(),
            cfg.wavelength,
            R.contiguous(),
            A_inv_T.contiguous(),
            A_det.contiguous(),
            c.contiguous(),
            du.contiguous(),
            local_AS_shift.contiguous(),
            primitives.opacities.contiguous(),
            color_ch.contiguous(),
            random_phases.contiguous(),
            nyquist_limit # Pass nyquist limit
        )
        # 组合实部和虚部得到复数角谱
        G_list.append(G_real_ch + 1j * G_imag_ch)

    # 堆叠所有通道的结果
    G = torch.stack(G_list, dim=0) # [C, H, W]
    G = G.unsqueeze(0) # [1, C, H, W]

    # Apply circular aperture filter to prevent aliasing (Match AWB behavior)
    # 在 IFFT 前，对 G 做圆孔带限（与 ASM_parallel.compute_H 的逻辑一致）
    max_sq = (fx**2 + fy**2).max()
    H_filter = ((fx**2 + fy**2) <= (cfg.F_aperture**2) * max_sq).to(G.dtype)
    G = G * H_filter

    print("G abs max:", (G.abs().max().item()), "min:", (G.abs().min().item()))

    # IFFT 得到最终全息图
    # 1. IFFT: 频域 -> 空域
    # 2. fftshift/ifftshift: 处理零频中心化
    # 3. norm='backward': 归一化模式
    wavefront = torch.fft.fftshift(
        torch.fft.ifftn(
            torch.fft.ifftshift(G, dim=(-2, -1)),
            dim=(-2, -1),
            norm='backward'
        ),
        dim=(-2, -1)
    )
    # 裁剪到目标分辨率
    wavefront = utils.crop_image(wavefront, cfg.resolution_hologram)
    # 归一化因子
    normalization_factor = 1 / (cfg.pixel_pitch**2)
    wavefront = wavefront * normalization_factor

    print("wavefront abs max:", wavefront.abs().max().item(), 
          "nan?", torch.isnan(wavefront).any().item())
    
    # 阈值过滤 (可选)
    # 将振幅极小的噪声置零，保持复数类型
    # wavefront = (
    #     wavefront * (wavefront.abs() > cfg.threshold_epsilon)
    #     + torch.zeros_like(wavefront) * torch.exp(1j * torch.zeros_like(wavefront))
    # )

    if return_angular_spectrum:
        return wavefront, G
    else:
        return wavefront