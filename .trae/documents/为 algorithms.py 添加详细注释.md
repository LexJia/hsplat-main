我将为 `d:\paper_code\hsplat-main\hsplat\algorithms.py` 添加详细的中文注释，以增强代码的可读性和可维护性。

**修改计划详情：**

1.  **文件头部与导入部分**：
    *   简要说明文件用途：基于不同基元（Primitives）实现全息图生成算法（CGH）。

2.  **核心算法函数 (`get_cgh_method`)**：
    *   解释该工厂函数的作用：根据配置 (`cfg.method`) 选择并返回相应的 CGH 算法函数。

3.  **辅助数学函数 (`ifft`, `fft`, `lateral_shift`)**：
    *   `ifft`/`fft`: 说明其执行的是二维中心化傅里叶变换/逆变换，且使用正交归一化。
    *   `lateral_shift`: 解释其作用是通过频域相移来实现波前的横向平移。

4.  **基元波前生成函数**：
    *   `cgh_from_point`: 说明这是基于慢速 FFT 的点基元全息生成方法。
    *   `cgh_from_triangle`: 说明这是三角形基元的波前计算接口。
    *   `cgh_from_gaussian`: 说明这是单个高斯基元的波前计算接口。
    *   `cgh_from_primitive`: 说明这是分发函数，根据基元类型调用对应的计算函数。

5.  **朴素 CGH 算法 (`naive_cgh_from_primitives`)**：
    *   解释其原理：最基础的叠加法，不处理复杂的遮挡关系，通过循环遍历每个基元并累加其波前。
    *   指出其特点：单线程，速度较慢，主要用于基准测试。

6.  **轮廓遮挡算法 (`silhouette_based_method`)**：
    *   解释其原理：基于轮廓（Silhouette）的遮挡处理方法。
    *   步骤说明：按深度排序 -> 逐层传播 -> 利用不透明度（Opacity）和振幅进行遮挡混合（Masking）。

7.  **Alpha Wave Blending (`alpha_wave_blending`)**：
    *   **重点注释**：这是 Gaussian Wave Splatting (GWS) 的核心算法。
    *   解释其原理：利用 Alpha 通道在波前域（Wavefront Domain）进行混合，正确处理半透明和遮挡关系。
    *   步骤说明：
        1.  排序（Front-to-back）。
        2.  计算每个高斯的波前。
        3.  累积透射率（Transmittance `T`）。
        4.  混合当前波前到总波前中。

8.  **解析角谱计算 (`fully_analytic_cgh_...`)**：
    *   `angular_spectrum_reference`: 解释不同形状（三角形、圆形、高斯）的参考角谱公式。
    *   `fully_analytic_cgh_basic` (三角形): 解释坐标旋转、频率网格旋转、雅可比行列式计算等数学步骤。
    *   `fully_analytic_cgh_gaussian` (高斯): **重点注释**，解释如何通过解析法直接计算高斯基元在频域的角谱，涉及四元数旋转、缩放矩阵求逆、坐标变换等复杂数学过程。
    *   `fully_analytic_cgh_gaussians_fast`: 说明这是对应的 CUDA 加速批量实现。

9.  **其他辅助逻辑**：
    *   对 `phase_matching`、`return_at_object_depth` 等关键配置参数在代码中的作用进行标注。

我将通过 `SearchReplace` 工具分块应用这些注释。