"""
Main execution script
主执行脚本

This code and data is released under the Creative Commons Attribution-NonCommercial 4.0 International license (CC BY-NC.) In a nutshell:
    # The license is only for non-commercial use (commercial licenses can be obtained from Stanford).
    # The material is provided as-is, with no warranties whatsoever.
    # If you publish any code, data, or scientific work based on this, please cite our work.

Article: 
S. Choi, B. Chao, J. Yang, M. Gopakumar, G. Wetzstein
"Gaussian Wave Splatting for Computer-generated Holography",
ACM Transactions on Graphics (Proc. SIGGRAPH 2025)
"""

import os
from pathlib import Path
import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import torch
import imageio
import tyro  # 用于命令行参数解析
import matplotlib.pyplot as plt
import tqdm  # 进度条

# 导入自定义模块
from load_data import load_primitives  # 加载场景数据（如 Gaussian Splats）
from algorithms import get_cgh_method  # 获取 CGH 生成算法
from propagations import ASM_parallel  # 角谱法传播算法
import time

import viz_utils  # 可视化工具
import json

import utils  # 通用工具函数

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

@dataclass
class Config:
    """
    配置类，定义了仿真和渲染的所有参数。
    使用 dataclass 方便与 tyro 配合进行命令行参数解析。
    """
    # 1.遮挡与叠加相关参数
    # 单位定义，将常用单位转换为米
    cm, mm, um, nm = 1e-2, 1e-3, 1e-6, 1e-9
    dev: torch.device = torch.device("cuda")  # 默认使用 CUDA 设备（变量名：类型注解=默认值）
    pixel_pitch: float = 8*um  # 全息图（SLM）的像素间距
    src_pixel_pitch: float = 8*um  # 源平面的像素间距（通常与 SLM 一致）
    wavelengths: Tuple[float, float, float] = (638*nm, 520*nm, 488*nm)  # 红绿蓝三色激光波长
    ch_str: Tuple[str] = ('red', 'green', 'blue')  # 通道名称
    channel: int = 1  # 当前处理的通道索引，1 对应绿色 (3 is RGB)
    
    out_resolution_hologram: Tuple[int, int] = (1024, 1536)  # 输出全息图的分辨率 (H, W)
    resolution_scale_factor: float = 2  # 分辨率缩放因子，用于内部计算以提高精度
    culling_scale_factor: float = 2  # 视锥剔除的缩放因子，这是一个 安全边界（Padding/Margin） 。防止在渲染全息图边缘时，因为突然切断了外面的物体而产生伪影或不自然的断层

    pad_n: int = 1  # for analytical method # 解析方法的填充倍数
    n_pad_src: int = 4  # for tilted plane # 倾斜平面源平面的填充倍数
    n_pad_dst: int = 4  # for tilted plane # 倾斜平面目标平面的填充倍数

    # 目标资产类型：高斯点云、带纹理网格、从高斯导出的点、从网格导出的点、SfM 点云、RGBD 数据
    target_asset: Literal[
        "gaussians", "textured_mesh", "points_from_gaussians",
        "points_from_mesh", "points_from_sfm", "rgbd",
    ] = "gaussians"

    num_points: Optional[int] = None  # 采样的点数（如果适用）
    # target_size_scale: float = 300  # 目标尺寸缩放因子
    num_frames: int = 1  # 同一视角下重复渲染的次数，与

    data_path: Optional[str] = None  # 数据路径
    out_path: Optional[str] = None  # 输出路径
    gs_model_path: Optional[str] = None  # 3D Gaussian Splatting 模型路径

    illum: Optional[torch.Tensor] = None  # 设计初衷 ：作者原本想通过这个参数来控制全息图重建时的 参考光角度 或者场景的 光照方向 。
    #照明模式，并未使用

    alpha_wave_blending: bool = True  # 是否启用 Alpha Wave Blending（核心贡献之一）
    phase_matching: bool = True  # 相位匹配，是否在计算全息图时考虑物体深度（Z轴位置）引起的绝对相位偏移
    #True (开启) ： 符合物理规律 。算法会计算光波从世界坐标原点传播到物体所在位置 [ o bj ec tO bj ec t ] z 所积累的相位。这意味着位于不同深度的物体之间会有正确的相位差，它们发出的光会发生 干涉 （Interference）。
    #False (关闭) ： 非物理近似 。算法会忽略物体绝对深度带来的相位差，通常假设每个物体在自己的中心位置相位都归零。这会消除不同深度物体之间的干涉条纹。
    order_front2back: bool = True  # 是否按从前到后的顺序渲染

    # 2.渲染方法选择
    #naive_slow：逐个图元算波场然后直接加（慢、用于参考）
    #naive_fast：CUDA/批处理加速版本（更快）
    # silhouette：用轮廓/遮罩的方式处理遮挡（另一条基线）
    # alpha_wave_blending：论文核心 AWB（推荐）
    method: Literal[
        "naive_slow", "naive_fast",
        "silhouette", "alpha-wave-blending", "alpha_wave_blending",
    ] = "naive_slow"
    batch_size: int = None  # 批处理大小

    #3. 场景与相机参数（用于加载相机轨迹、投影到视图空间）
    scene_dir: Optional[str] = None  # 场景目录（用于加载相机参数）
    num_trajectory_frames: Optional[int] = None  # 轨迹帧数，要不要渲染一段相机轨迹（视频/多帧），None：只取某一帧（默认测试帧）
    # 有数字：生成轨迹并渲染多帧（从 frame_start_idx 到 frame_end_idx）
    camtoworld: Optional[np.ndarray] = None  # 外参矩阵，相机到世界的 4×4 变换矩阵（相机姿态/位置）
    K: Optional[np.ndarray] = None  # 相机内参矩阵（焦距、主点等）
    frame_start_idx: int = 0  # 起始帧索引
    frame_end_idx: int = 0  # 结束帧索引

    #4.焦堆（Focal Stack）与深度重映射
    num_focal_slices: int = 5  # 焦堆（Focal Stack）的切片数量，为了生成流畅的循环视频，代码实际上会生成 2 * num_focal_slices 帧（先从近到远，再从远到近）
    z_min: float = -0.005  # 重聚焦范围的最小深度
    z_max: float = 0.005  # 重聚焦范围的最大深度
    remap_sigma: float = 1.0  # 用于智能确定原始场景的有效深度范围，原始 3D 场景 
    #（特别是从 SfM 或 NeRF 重建的点云/高斯）往往包含很多 噪声点 或 极远点 （Outliers）。
    # 如果直接取场景的 min(z) 和 max(z) ，这些离群点会导致主要的物体被压缩成一个极薄的纸片。
    #值越大 ：保留的深度范围越广，越不容易丢失边缘物体，但主体可能被压缩得更厉害。 
    # 值越小 ：深度范围越集中在主体上，对比度更强，但可能会切掉物体的前后部分。

    #5.传播与物理约束
    F_aperture: float = 1.0  # 在角谱传播里加的一个“频域孔径/低通”滤波强度。
    # 1.0：基本不过滤（通过范围最大）
    # < 1.0：更强低通 → 模拟更小数值孔径/更强衍射模糊，能抑制高频噪声/伪影，但会变糊
    # > 1.0：在你这份实现里通常不会比 1.0 更“放大通过范围”（因为阈值基于 max_sq）
    return_at_object_depth: bool = True  # 图元解析计算时，返回的是“物体所在深度平面”的波场，还是已经传播到“全息/SLM 平面”的波场。
    #在 AWB 里： 必须是 True（代码写死要求），因为 AWB 需要配合 phase_compensation 做遮挡一致性处理。
    #True, 函数返回的是该基元（如高斯球）切面上的复振幅分布。它还没有传播到全息面（SLM）。
    # False, 函数返回的是该基元（如高斯球）在全息面（SLM）的复振幅分布。
    threshold_epsilon: float = 1/255  # 阈值 epsilon，阈值大一点：更干净、更快（很多小贡献直接丢掉），但可能损失微弱细节
    #阈值很小/0：更精确，但更容易有数值噪声，计算也更重

    #6.点云/随机相位/二值遮罩等实验参数
    pc_scale_multiplier: float = 0.5  # 点云缩放倍数，当你把点云当成“高斯”来渲染时，用它来缩放高斯大小（scale）。值大：每个点“更胖”，更容易连成面但更糊、遮挡更强
    #值小：每个点“更瘦”，更锐利但可能稀疏、孔洞多
    random_sigma_gaussian: float = 0.0  #一个用于 抑制相干伪影 的技巧性参数，给每个基元的初始相位添加一个随机扰动。
    #这个扰动服从正态分布N ( 0 , σ 2 ) ，其中 σ 就是这个参数
    #设为 0 (默认) ：纯净的物理计算，但可能在平坦区域看到干涉纹。
    #设为 > 0 (如 0.5) ：打散相位结构，消除条纹，但会给图像引入类似“磨砂玻璃”的颗粒噪点（Speckle noise）。通常在需要模拟漫反射表面时使用。
    threshold_binary_gaussian: float = -1.0  # 用于控制高斯不透明度的二值化 - 默认 (-1.0) ：禁用二值化。 
    #高斯保持原本的半透明渐变特性（Soft edge）。 设为 > 0 (如 0.5) ：启用二值化。如果高斯某处的 Opacity > 阈值，则强制设为 1（完全不透明），否则设为 0（完全透明）
    load_points_as_pixels: bool = False  # 决定了“点”在算法内部的数据结构
    #True:，把点当成“像素点”(Points)，极快，但无法处理亚像素精度，也无法进行复杂的深度重聚焦（因为没有波前扩散模型）
    #False：小高斯斑点”(Gaussians)，更物理。即使是“点”，也有大小和模糊范围，能参与所有的全息波前计算（衍射、离焦），效果远好于前者。
    profiling: bool = False  # 是否启用性能分析，性能测试相关开关。会使用 PyTorch Profiler 或手动计时器记录各步骤的显存占用和耗时。

def save_results(wavefront, target_amp, cfg, name=None, out_folder=None, no_save=False):
    """
    保存结果到磁盘。
    
    Args:
        wavefront: 计算得到的复数波前。
        target_amp: 目标振幅。
        cfg: 配置对象。
        name: 文件名后缀。
        out_folder: 输出文件夹。
        no_save: 如果为 True，则不保存文件，只返回处理后的振幅和角度。
    """
    try:
        # 将字典格式的张量解码（如果需要）,decode_dict_to_tensor  
        # 负责把它们还原成统一的 tensor（第二个返回值通常是一些 meta 信息，这里不用所以用 _
        #{'red': tensor_r, 'green': tensor_g, 'blue': tensor_b}->[Batch, 3, H, W]
        wavefront, _ = utils.decode_dict_to_tensor(wavefront)
        target_amp, _ = utils.decode_dict_to_tensor(target_amp)
        
        # squeeze去除数据中1的维度，剩下大于1的维度，这里对于多帧情况，取第一帧，这里使用切片是为了保留batch维度
        if len(target_amp.squeeze().shape) == 4:
            target_amp = target_amp[0:1]  # handle multiple frame cases

        # 把 wavefront 裁剪到 cfg.out_resolution_hologram 指定大小（一般是 [H, W]）。
        wavefront = utils.crop_image(wavefront, cfg.out_resolution_hologram)
        # 处理 NaN 和 Inf 值，避免后续保存/计算炸掉
        wavefront = torch.nan_to_num(wavefront, nan=0.0, posinf=0.0, neginf=0.0)
        #wavefront.shape=[Batch,3,H,W]
        # 计算振幅：|wavefront|,.mean(dim=0, keepdim=True)：对 dim=0 求均值并保留维度 
        # 这里 dim=0 通常是“batch / spp / 多个采样 / 多个视角中的某一维”（取决于你的 
        # wavefront 形状）,.sqrt()：回到均方根幅度（RMS amplitude）
        amp = (wavefront.abs() ** 2).mean(dim=0, keepdim=True).sqrt()#对dim=0求均值并保留维度，再开方，得到RMS amplitude

        angle = None
        # 如果是复数类型，计算相位角
        if wavefront.dtype == torch.complex64:
            angle = (wavefront.angle() + math.pi) / (2 * math.pi)#(+π) / (2π)：把相位映射到 [0, 1]，方便存成灰度图或 colormap。

        # Amplitude adjustment
        # 振幅调整逻辑,如果目标资产是 "points"（点云之类）就不做这一步。
        if target_amp is not None and "points" not in cfg.target_asset:
            if target_amp.shape[1] == 3:
                # RGB 三通道处理
                amp_chs = []
                for ch in range(3):
                    target_amp_ch = target_amp[:, ch:ch+1]#取目标振幅中的第ch个通道，保持维度为[Batch, 1, H, W]
                    amp_ch = amp[:, ch:ch+1]#取实际振幅中的第ch个通道，保持维度为[Batch, 1, H, W]
                    # 计算目标振幅
                    target_amp_ch = (target_amp_ch.abs() ** 2).mean(dim=0, keepdim=True).sqrt()
                    # 裁剪以匹配尺寸
                    amp_crop_ch = utils.crop_image(amp_ch, target_amp_ch.shape[-2:])#将实际振幅裁剪到与目标振幅相同的尺寸，如果实际振幅小于目标振幅尺寸，则执行下面的操作
                    target_amp_ch = utils.crop_image(target_amp_ch, amp_crop_ch.shape[-2:])#将目标振幅裁剪到与实际振幅相同的尺寸    
                    # 计算缩放因子 s_ch，使得 amp * s 接近 target_amp，目的是消除重建图像（ amp_crop_ch ）和目标图像（ target_amp_ch ）之间的 整体亮度/能量差异 ，以便进行更公平的误差评估（PSNR）
                    s_ch = (amp_crop_ch * target_amp_ch.squeeze()).mean() / (amp_crop_ch ** 2).mean()
                    # 应用缩放并截断到 [0, 1]
                    amp_ch = (amp_ch * s_ch).clamp(0, 1)
                    amp_chs.append(amp_ch)
                amp = torch.cat(amp_chs, dim=1)#将三通道振幅拼接起来，保持维度为[Batch, 3, H, W]
            else:
                # 单通道处理
                target_amp = (target_amp.abs() ** 2).mean(dim=0, keepdim=True).sqrt()
                amp_crop = utils.crop_image(amp, target_amp.shape[-2:])
                target_amp = utils.crop_image(target_amp, amp_crop.shape[-2:])
                s = (amp_crop * target_amp.squeeze()).mean() / ((amp_crop ** 2).mean() + 1e-12)
                amp = (amp * s).clamp(0, 1)

        # 内部辅助函数：保存图像
        def save_image(data, name, cmap=None):
            """
            Helper function to save image data to disk.
            辅助函数：将图像数据保存到磁盘。

            Args:
                data (torch.Tensor): Image data to save.
                                     图像数据，可以是单通道或多通道 Tensor。
                name (str): Suffix for the filename.
                            文件名后缀，用于标识图像类型（如 amp, phase, target）。
                cmap (str, optional): Colormap for matplotlib (used for phase images).
                                      Matplotlib 的颜色映射表（主要用于保存相位图）。
            """
            if data is None:
                return
            
            # Construct the base filename including config details
            # 构建基础文件名，包含资产类型、名称、像素间距和帧数信息
            path_base = f'{out_folder}/{cfg.target_asset}_{name}_{cfg.pixel_pitch*1e6:.0f}um_{cfg.num_frames}frames'
            
            # Detach from computation graph and move to CPU
            # 从计算图中分离并移动到 CPU，以便转换为 numpy 数组
            data = data.detach().cpu()
            
            # --- Case 1: RGB / Multi-channel Image ---
            # 处理 3 通道图像 (RGB) 或多通道数据
            if data.dim() >= 3 and data.shape[1] == 3:
                # Ensure batch dimension exists [1, 3, H, W]
                # 确保存在 Batch 维度
                if data.dim() == 3:
                    # 如果 data 是 [3, H, W]，则在最前面插入 batch 维度，变成 [1, 3, H, W]
                    data = data.unsqueeze(0)
                
                # Iterate over batch and save each image
                # 遍历 Batch 中的每一张图进行保存
                for i, data_i in enumerate(data):
                    out_path = f'{path_base}_color_{i}.png'
                    # Convert [C, H, W] -> [H, W, C], scale to 0-255, and save as uint8
                    # 1. permute(1, 2, 0): 将通道维移到最后 [C,H,W] -> [H,W,C]，符合常见图像格式
                    # 2. * 255: 将 [0,1] 浮点数映射到 [0,255]
                    # 3. clamp(0, 255): 截断超出范围的值，防止溢出或下溢
                    # 4. numpy().astype(np.uint8): 转为 numpy 数组并强制转换为 8位无符号整数 (标准图片格式)
                    imageio.imwrite(out_path, (data_i.permute(1, 2, 0) * 255).clamp(0, 255).numpy().astype(np.uint8))
            
            # --- Case 2: Single-channel / Grayscale Image ---
            # 处理单通道图像
            else:
                data = data.squeeze() # Remove dimensions of size 1
                
                # If batch dimension remains [Batch, H, W]
                # 如果是多帧单通道数据
                if data.ndim == 3:
                    for i in range(data.shape[0]):
                        out_path = f'{path_base}_{i}.png'
                        imageio.imwrite(out_path, (data[i, ...] * 255).clamp(0, 255).numpy().astype(np.uint8))
                
                # If single image [H, W]
                # 如果是单张单通道图像
                else:
                    out_path = f'{path_base}.png'
                    # If colormap is specified (e.g. for Phase), use plt.imsave
                    # 如果指定了色图（如相位图），使用 matplotlib 保存带颜色的伪彩图
                    if cmap is not None:
                        plt.imsave(out_path, data.numpy(), cmap=cmap)
                    # Otherwise save as standard grayscale image
                    # 否则保存为标准灰度图
                    else:
                        imageio.imwrite(out_path, (data * 255).clamp(0, 255).numpy().astype(np.uint8))

        if not no_save:
            # Save raw wavefront tensor for later analysis
            # 保存原始波前张量 (.pt)，用于后续可能的重新加载或分析
            torch.save(wavefront, f'{out_folder}/{cfg.target_asset}_{name}_{cfg.pixel_pitch*1e6:.0f}um_{cfg.num_frames}frames_wavefront.pt')
            
            # Save Amplitude Image (Reconstructed Intensity)
            # 保存振幅图像（全息图重建的强度部分）
            # Filename: ..._amp_z0_red.png etc.
            save_image(amp, f'amp{ "_" + str(name) if name is not None else ""}')
            
            # Save Phase Image (Reconstructed Phase)
            # 保存相位图像（全息图重建的相位部分）
            # Filename: ..._phase_red.png etc.
            # 使用 'plasma' 色图进行可视化
            if angle is not None:
                 # Check if name contains color information (e.g., z0_red, z0_green)
                 # 检查名称中是否包含颜色信息
                 if name is not None:
                     # Extract color suffix if present
                     # 提取颜色后缀
                     color_suffix = None
                     for color in ["red", "green", "blue"]:
                         if color in name:
                             color_suffix = color
                             break
                     
                     if color_suffix:
                          save_image(angle, f'phase_{color_suffix}', cmap='plasma')
                     elif "c_" in name: # Fallback for numbered channels if any
                         channel = name.split("c_")[-1]
                         save_image(angle, f'phase_c_{channel}', cmap='plasma')
                     else:
                         save_image(angle, 'phase', cmap='plasma')
                 else:
                     save_image(angle, 'phase', cmap='plasma')

            # Save Target Amplitude Image (Ground Truth)
            # 保存目标振幅图像（Ground Truth）
            if target_amp is not None:
                # Check if name contains color information (e.g., z0_red, z0_green)
                # 检查名称中是否包含颜色信息
                if name is not None:
                    # Extract color suffix if present
                    # 提取颜色后缀
                    color_suffix = None
                    for color in ["red", "green", "blue"]:
                        if color in name:
                            color_suffix = color
                            break
                    
                    if color_suffix:
                         # Save with color suffix: ..._target_red.png
                         # 保存为带颜色后缀的文件名
                         save_image(target_amp, f'target_{color_suffix}')
                    elif "c_" in name: # Fallback for numbered channels if any
                        channel = name.split("c_")[-1]
                        save_image(target_amp, f'target_c_{channel}')
                    else:
                        save_image(target_amp, 'target')
                else:
                    save_image(target_amp, 'target')

        return amp, angle
    except Exception as e:
        logger.error(f"Error saving results: {e}")
        # 如果保存失败，返回 None 以避免后续崩溃
        return None, None

def get_camera_params(cfg):
    """
    Load camera intrinsics and extrinsics for CGH rendering.
    为 CGH 渲染加载相机内参和外参。
    支持 Colmap 和 Blender/NeRF Synthetic 数据集格式。
    """
    if cfg.scene_dir is not None and "360" in cfg.scene_dir:
        # 针对 360 数据集 (Colmap 格式) 的处理，作者写死“每个场景选哪一帧当测试帧”的索引
        test_idx_dict = {
            "kitchen": 7, "bicycle": 12, "stump": 10, "counter": 17,
            "room": 21, "bonsai": 36, "garden": 16
        }
        # 使用 Colmap 解析器
        parser = viz_utils.parser.COLMAPParser(data_dir=cfg.scene_dir, normalize=True)
        #COLMAPParser 会读 COLMAP 导出的相机、位姿等数据。
        #normalize=True 通常表示把场景做归一化（例如把相机/点云缩放到一个标准尺度），这样不同场景的数值范围更稳定（对传播/深度 remap 有利）。
        #scene_name 用于在 test_idx_dict 里查对应索引。
        scene_name = Path(cfg.scene_dir).name
        
        #只取单帧 or 生成轨迹，num_trajectory_frames为None则表示只取一阵，有值表示取一串
        if cfg.num_trajectory_frames is None:
            # 如果未指定轨迹帧数，则选择特定的测试帧
            test_frame_idx_list = [idx for idx in range(len(parser.camtoworlds)) if idx % parser.test_every == 0]
            #COLMAP/数据集常把某些帧划为 test（例如每隔 N 帧一张是 test），这里取出所有 test 帧索引列表。
            if scene_name not in test_idx_dict:#数据集中不包含制定场景就报错
                raise NotImplementedError(f"Scene {scene_name} is not supported.")
            test_idx = test_idx_dict[scene_name]#然后从 test 列表里选第 test_idx 个作为“固定测试视角”。
            test_frame_idx = test_frame_idx_list[test_idx]
            trajectory_camtoworlds = parser.camtoworlds[test_frame_idx:test_frame_idx + 1]#slice[test_frame_idx:test_frame_idx+1] 保证输出仍然是 [1,4,4] 的形状
        else:
            # 从已有相机集合生成一个椭圆轨迹（可视化常用：绕场景转一圈）。 再按 start/end 截取子区间（注意 end_idx + 1 是因为 Python 切片右边不包含）
            trajectory_camtoworlds = viz_utils.visualization.get_ellipse_path(parser.camtoworlds, num_frames=cfg.num_trajectory_frames)
            trajectory_camtoworlds = trajectory_camtoworlds[cfg.frame_start_idx:cfg.frame_end_idx + 1]
        K = list(parser.Ks_dict.values())[0]
        
    elif cfg.scene_dir is not None and "nerf_synthetic" in cfg.scene_dir:
        # 针对 NeRF Synthetic 数据集 (Blender 格式) 的处理
        test_idx_dict = {
            "chair": 35, "drums": 5, "ficus": 65, "hotdog": 51, "lego": 91,
            "materials": 18, "mic": 58, "ship": 85
        }
        # Handle trailing slashes and windows path separators
        # 处理路径末尾的斜杠和 Windows 路径分隔符
        scene_name = Path(cfg.scene_dir).name
        if cfg.num_trajectory_frames is None:
            # 使用 Blender 解析器加载验证集
            parser = viz_utils.parser.BlenderParser(data_dir=cfg.scene_dir, split='val')
            if scene_name not in test_idx_dict:
                # raise NotImplementedError(f"Scene {scene_name} is not supported.")
                logger.warning(f"Scene {scene_name} is not in the predefined test_idx_dict. Using first frame.")
                frame_idx = 0
            else:
                frame_idx = test_idx_dict[scene_name]
            trajectory_camtoworlds = parser.camtoworlds[frame_idx:frame_idx+1]#提取制定单帧的外参矩阵
        else:
            # 加载测试集并生成轨迹
            parser = viz_utils.parser.BlenderParser(data_dir=cfg.scene_dir, split='test')#读 test 集相机位姿
            trajectory_camtoworlds = parser.camtoworlds[::4]#每4帧取一个外参矩阵
            cfg.num_trajectory_frames = len(trajectory_camtoworlds)#把 cfg.num_trajectory_frames 重写成实际帧数
            trajectory_camtoworlds = trajectory_camtoworlds[cfg.frame_start_idx:cfg.frame_end_idx + 1]
        K = parser.K
    else:
        # Fallback to simple scene name extraction if "nerf_synthetic" check fails or path is complex
        # 如果不是标准路径，尝试作为通用 Blender 数据集加载
        try:
             # Try to parse as nerf_synthetic even if path doesn't strictly contain "nerf_synthetic" string
             # This handles cases where user renamed the folder or uses relative paths
            parser = viz_utils.parser.BlenderParser(data_dir=cfg.scene_dir, split='val')
            K = parser.K
            trajectory_camtoworlds = parser.camtoworlds[0:1]
            logger.warning(f"Scene directory {cfg.scene_dir} treated as generic Blender dataset. Using first frame.")
        except Exception:
             raise NotImplementedError(f"Scene directory {cfg.scene_dir} is not supported.")
    return trajectory_camtoworlds, K

def process_cfg(cfg):
    """
    处理和验证配置参数。
    """
    # 增加路径存在性检查
    if cfg.gs_model_path and not os.path.exists(cfg.gs_model_path):
        raise FileNotFoundError(f"gs_model_path not found: {cfg.gs_model_path}")
    if cfg.data_path and not os.path.exists(cfg.data_path):
         # data_path 可能不是必须的，或者可以为 None，视情况而定
         logger.warning(f"data_path not found: {cfg.data_path}")

    if cfg.gs_model_path is None:
        raise ValueError("gs_model_path must be provided for all target assets for depth range remapping.")
    
    # 根据缩放因子调整内部计算全息图分辨率，传播/相位计算、频域采样、位移插值等操作在更大分辨率上更稳定、更少 aliasing
    # 最后再裁剪/缩回 out_resolution_hologram
    cfg.resolution_hologram = (
        int(cfg.out_resolution_hologram[0] * cfg.resolution_scale_factor),
        int(cfg.out_resolution_hologram[1] * cfg.resolution_scale_factor)
    )
    
    # method 与 AWB 开关不打架（naive 自动关 AWB），如果方法名称包含 "naive"，禁用 Alpha Wave Blending
    if "naive" in cfg.method:
        cfg.alpha_wave_blending = False
    
    # 如果目标资产是 points_from_*，自动设置采样点数，点云来源不同、场景复杂度不同，如果随便采点：
    # 点太少 → 稀疏、破洞
    # 点太多 → 很慢、显存爆
    # 作者用一个“每个场景对应一个大致合理的点数”的表做默认值，保证体验和效果稳定。    
    if "points_from" in cfg.target_asset:
        if cfg.num_points is None:
            scene_name = cfg.scene_dir.split("/")[-1]
            if scene_name not in utils.NUM_TRIANGLES:
                raise NotImplementedError(f"Scene {scene_name} is not supported.")
            logger.info(f"[{cfg.target_asset}]: Sampling {utils.NUM_TRIANGLES[scene_name]} points.")
            cfg.num_points = utils.NUM_TRIANGLES[scene_name]
        else:
            logger.info(f"[{cfg.target_asset}]: Sampling {cfg.num_points} points.")
            
    # 对于 naive_fast 方法，增加填充以提高数值稳定性
    #naive_fast 默认更追求速度，但在 FFT/频域传播中，padding 不够容易引入数值不稳定/边界环绕（wrap-around）等问题， 
    # 所以如果你不是在专门做性能 profiling，就默认把 padding 增加。
    if cfg.method == "naive_fast" and not cfg.profiling:
        logger.info("Increasing padding to 2 for numerical stability.")
        # cfg.pad_n = 2
        pass
        
    # 轨迹渲染索引不越界（start/end 补齐并检查），处理轨迹帧（frame_start_idx / frame_end_idx）的默认值与合法性
    if cfg.num_trajectory_frames is not None:
        if cfg.frame_start_idx is None:
            cfg.frame_start_idx = 0
        else:
            assert cfg.frame_start_idx >= 0 #如果起始帧非0，判断其是否为正数，不是正数的话就中断程序
        if cfg.frame_end_idx is None:
            cfg.frame_end_idx = cfg.num_trajectory_frames - 1
        else:
            assert cfg.frame_end_idx < cfg.num_trajectory_frames #如果最终帧比起始帧小，则中断程序
    return cfg

def main(cfg: Config):
    """
    Main function to compute wavefront and amplitude.
    输入：一份完整配置 cfg
    输出：
    wavefront：你算出来的复波场（全息面/物体面上的复数振幅）
    target_amp：目标振幅（你希望重建出来的振幅/参考图）
    info：这次运行的统计信息（目前只有耗时）
    """
    # 加载目标基元（例如高斯球）和目标振幅
    target_primitives, target_amp = load_primitives(cfg)
    logger.debug("Loaded primitives. Starting CGH algorithm...")
    
    start_t = time.time()
    # 获取 CGH 方法并执行
    # s1:get_cgh_method(cfg) 它会根据 cfg.method 
    # （例如 "naive_slow", "naive_fast", "alpha_wave_blending" 等） 
    # 返回一个可调用对象，本质上是一个函数指针/函数对象，比如：
    # fully_analytic_cgh_basic
    # fully_analytic_cgh_gaussian
    # alpha_wave_blending
    # 或者其他你项目里的方法
    # s2:(...)(target_primitives, cfg)
    # 拿到这个“算法函数”后立刻调用它，输入：
    # target_primitives：场景图元（已经准备好）
    # cfg：配置（波长、像素间距、传播距离、是否 AWB、是否相位匹配、padding 等）
    #s3:输出：wavefront：算法算出来的复波场（通常是 torch.Tensor， 
    # 可能是 complex dtype，或者用两通道表示复数）
    wavefront = get_cgh_method(cfg)(target_primitives, cfg)
    torch.cuda.synchronize() # 等待 GPU 计算完成
    
    elapsed_time = time.time() - start_t
    info = {"elapsed_time": elapsed_time}
    # logger.info(f"Elapsed time: {elapsed_time:.2f} sec") # 减少日志干扰
    
    return wavefront, target_amp, info

def run_cgh_pipeline(cfg: Config):
    """
    执行完整的 CGH 渲染管线。
    包括路径设置、循环遍历帧和通道、结果保存和可视化。
    """
    # 1.获取相机参数
    camtoworlds, K = get_camera_params(cfg)
    #camtoworlds: 形状通常是 [num_frames, 4, 4] 或类似，表示每一帧相机姿态（相机坐标到世界坐标的外参矩阵）。
    #K: 相机内参矩阵，通常是 3x3，决定3D点到2D像素的投影变换。

    # 设置输出文件夹
    if cfg.out_path is not None:
        out_folder = cfg.out_path
    else:
        # 尝试从 data_path 提取名称，如果 data_path 为空，使用 'default'
        data_name = cfg.data_path.split("/")[-1][:-4] if cfg.data_path else "default"
        out_folder = f'results/{data_name}_'
    
    # 2. 根据配置生成更直观的输出文件夹后缀
    # Append intuitive suffixes to output folder based on configuration
    if not cfg.alpha_wave_blending:
        # AWB: Alpha Wave Blending (Alpha波前混合)
        # 如果未开启 AWB，标记为 "_no_AWB"（原: _no_ab）
        out_folder += "_no_AWB"
    if not cfg.phase_matching:
        # PM: Phase Matching (相位匹配)
        # 如果未开启相位匹配，标记为 "_no_PhaseMatching"（原: _no_pm）
        out_folder += "_no_PhaseMatching"
    if not cfg.order_front2back:
        # Sorting Order: Front-to-Back (从前向后排序)
        # 如果未按从前向后排序（即使用了剪影/遮挡模式），标记为 "_SilhouetteMode"（原: _silhouette）
        out_folder += "_SilhouetteMode"
    logger.info('Output folder: %s', out_folder)
    os.makedirs(out_folder, exist_ok=True)

    is_rgb = (cfg.channel == 3)
    
    # 3.遍历每一帧（视角）
    # 使用 tqdm 显示总进度（帧循环）
    frame_iterator = tqdm.tqdm(range(camtoworlds.shape[0]), desc="Rendering Frames")
    # 遍历每一帧（视角）
    for frame_id in frame_iterator:
        frame_folder = os.path.join(out_folder, f"frame_{frame_id + cfg.frame_start_idx}")
        os.makedirs(frame_folder, exist_ok=True)

        #4.更新 cfg 里的相机参数，把当前帧的外参、内参写回 cfg，让你后面调用 main(cfg) 时，它知道“当前相机视角”是什么。
        cfg.camtoworld = camtoworlds[frame_id]
        # cfg.K = torch.tensor(K)
        if isinstance(K, torch.Tensor):
            cfg.K = K.clone().detach().to(device=cfg.dev)
        else:
            cfg.K = torch.tensor(K, device=cfg.dev)
        # cfg.camtoworld = torch.tensor(camtoworlds[frame_id], device=cfg.dev)  # 看你后续是否需要tensor
        
        #5.初始化一些容器，用于存彩色/视频数据
        video_amps = {}#video_amps[key] = fs_amps：存焦堆（随传播距离变化的振幅序列），用于输出视频和 focal stack
        wfs_color = {}#wfs_color[key] = wfs：存每个通道的波前（复数场）
        target_amps_color = {}#target_amps_color[key] = target_amps：存每个通道的目标振幅。

        #6.通道循环：RGB 就跑 0/1/2，否则只跑一个
        # 确定要处理的通道（RGB 或单通道）
        channels = range(3) if is_rgb else [cfg.channel]
        # 通道循环（如果是 RGB，进度条可能太快，可以根据需要决定是否显示）
        channel_iterator = tqdm.tqdm(channels, desc="color Channels", leave=False) if is_rgb else channels
        
        for channel in channel_iterator:
            cfg.channel = channel
            cfg.wavelength = cfg.wavelengths[cfg.channel]#（不同颜色不同波长）
            # 设置照明方向（假设为平面波）
            cfg.illum = torch.tensor([0., 0., 1.], device=cfg.dev)

            #7.同一通道下多次渲染
            wfs = []#wfs[key] = wfs：存每个通道的波前（复数场）
            target_amps = []#target_amps[key] = target_amps：存每个通道的目标振幅。

            # 同一视角、同一通道，算 num_frames 次 wavefront，得到 wfs 的第 0 维大小就是 num_frames，这里的作用，时间复用从而进行降散斑
            for _ in range(cfg.num_frames):
                #负责“渲染单帧单通道的一次核心计算
                wavefront, target_amp, info = main(cfg)#真正生成全息波前 wavefront，并给出目标振幅 target_amp 
                #（可能是渲染图/期望振幅分布），还返回一些 info（运行参数、统计信息等）
                wfs.append(wavefront.reshape(1, 1, *wavefront.shape[-2:]))#取wavefront最后2维，reshape(1,1,H,W) 的目的： 
                #把单张 (H,W) 统一变成 4D 张量，方便后面 torch.cat 按 batch 拼起来。
                target_amps.append(target_amp.reshape(1, 1, *target_amp.shape[-2:]))#reshape(1,1,H,W) 的目的： 
                #把单张 (H,W) 统一变成 4D 张量，方便后面 torch.cat 按 batch 拼起来。

            # #8.拼接成 batch，并处理 NaN/Inf 值
            wfs = torch.cat(wfs, dim=0)#将wfs按照0维度拼接起来，最终得到 (num_frames, 1, H, W) 的张量
            wfs = torch.nan_to_num(wfs, nan=0.0, posinf=0.0, neginf=0.0) 
            #CGH/传播/插值有时数值会炸出 NaN/Inf（尤其边界、除零、sqrt 负值等）， 
            #这里强制把异常值清掉，避免保存图像或后续传播时崩溃。 nan, posinf正无穷, neginf负无穷
            target_amps = torch.cat(target_amps, dim=0)#将target_amps按照0维度拼接起来，最终得到 (num_frames, 1, H, W) 的张量

            # 9.保存 z=0 处的结果（波前→振幅/相位图）
            # Map channel index to color name
            color_name = {0: "red", 1: "green", 2: "blue"}.get(channel, str(channel))
            
            amp, phase = save_results(wfs, target_amps, cfg,
                                      name=f"z0_{color_name}",
                                      out_folder=frame_folder)
            
            if amp is None: # 保存失败检查
                logger.error(f"Failed to save results for frame {frame_id}, channel {channel}")
                continue

            # 释放显存
            # torch.cuda.empty_cache()
            
            # 11.计算焦堆（Focal Stack）以进行重聚焦可视化
            amps = []
            prop_dists = np.concatenate([
                np.linspace(cfg.z_min, cfg.z_max, cfg.num_focal_slices),
                np.linspace(cfg.z_max, cfg.z_min, cfg.num_focal_slices)
            ])#生成一串传播距离 prop_dists：从 z_min → z_max 再 z_max → z_min（往返），便于做“来回对焦”的视频效果。
            for prop_dist in prop_dists:
                # 使用角谱法传播到不同距离
                asm = ASM_parallel(cfg)#建一个角谱传播器 ASM_parallel(cfg)
                wfs2 = asm(wfs, prop_dist)#把 z=0 的波场 wfs 传播到 prop_dist 得到 wfs2
                amp_res, _ = save_results(wfs2, target_amps, cfg, no_save=True)#计算传播后振幅 amp_res（但 no_save=True 不落盘）
                if amp_res is not None:
                    amps.append(amp_res.squeeze(-3))#收集每个深度的振幅图，形成焦堆序列(单通道单帧)

            # 12.把所有深度的振幅图（单通道单帧），按深度维度 stack 起来，形成焦堆（多通道多帧）
            if amps:
                fs_amps = torch.stack(amps)
                key = cfg.ch_str[channel]
                video_amps[key] = fs_amps
                wfs_color[key] = wfs
                target_amps_color[key] = target_amps

        # 保存彩色结果
        save_results(wfs_color, target_amps_color,
                     cfg, out_folder=frame_folder)
        # 保存视频和焦堆
        utils.save_video(video_amps, frame_folder)
        utils.save_focal_stack(video_amps, frame_folder)
        # 保存运行信息
        try:
            with open(os.path.join(frame_folder, "info.json"), "w") as f:
                json.dump(info, f)
        except Exception as e:
            logger.warning(f"Could not save info.json: {e}")

if __name__ == "__main__":
    with torch.no_grad():
        # 解析命令行参数
        cfg = tyro.cli(Config)
        # 处理配置，把 cfg 里的参数“补齐 + 纠错 + 统一口径”，避免后面运行到一半才报错，或者跑出来的结果不符合你以为的配置
        cfg = process_cfg(cfg)
        # 运行管线
        run_cgh_pipeline(cfg)
