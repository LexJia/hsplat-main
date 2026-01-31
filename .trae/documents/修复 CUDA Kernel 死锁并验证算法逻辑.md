基于对 `supple_paper.md` 中算法 4 (Fast Naïve Wave Splatting) 和 `cgh_gaussians_naive.cu` 的代码审查，我发现了 **一个严重的并行计算 Bug (Deadlock)** 和 **一些数学实现的验证结果**。

### 1. 严重问题：`__syncthreads()` 导致的死锁

**问题描述**：
在 CUDA 内核中，`__syncthreads()` 是一个栅栏同步原语，要求线程块（Block）中的**所有**线程都必须到达该点才能继续执行。
当前代码在第 39 行进行了边界检查，如果像素坐标超出图像范围，线程会直接 `return`：

```cpp
// d:\paper_code\hsplat-main\hsplat\cuda\csrc\cgh_gaussians_naive.cu L39
if (pixel_x >= grid_W || pixel_y >= grid_H) {
    return;
}
```

然而，在后续的循环中（L66 和 L86），代码调用了 `__syncthreads()`：

```cpp
// L64
for(uint32_t gaussian_start_idx = 0; gaussian_start_idx < N; gaussian_start_idx += batch_size) {
    // ...
    __syncthreads(); // <--- 死锁点
    // ...
}
```

**后果**：
当图像尺寸不是线程块大小（32x32）的整数倍时，位于图像边缘的线程块会包含部分“有效线程”（在图像内）和部分“无效线程”（在图像外）。
- “无效线程”在 L39 处直接返回并退出了。
- “有效线程”继续执行并到达 L66 的 `__syncthreads()`，等待块内其他线程。
- 由于“无效线程”已经退出，永远不会到达栅栏，导致“有效线程”无限等待，**程序死锁 (Hang)**。

**修复方案**：
必须移除早期的 `return`，改用 `bool` 标志位来控制内存读写和计算，确保所有线程都能参与 `__syncthreads()` 的同步。

### 2. 数学实现验证

我对比了代码与论文公式及 Python 参考实现：

*   **相位符号 (Phase Sign)**:
    *   论文 (Eq S24): $e^{j \mathbf{k} \cdot \mu}$ (正号)
    *   代码 (L111): `T phi = -(...);` ... `cosf(phi)` ... (等效于 $e^{-j \phi}$)
    *   **结论**: 虽然与论文符号相反，但这与 `algorithms.py` 中的 Python 参考实现 (`exp(-1j * ...)`) 保持一致。这通常是因为 FFT 定义习惯（前向/逆向变换的符号选择）不同。鉴于 Python 版是正确基准且之前已修复过此问题，**代码中的负号是正确的**。
*   **载波项与位移 (Carrier & Shift)**:
    *   代码正确地将载波项 `local_AS_shift` 融合到了相位计算中。
*   **缩放因子 (Scale)**:
    *   代码 L115 `scale = (flz_val / fz_val) * (1.0 / (shared_A_det[offset]));` 正确实现了论文中的 Jacobian 行列式和尺度行列式项。

### 修复计划

我将修改 `d:\paper_code\hsplat-main\hsplat\cuda\csrc\cgh_gaussians_naive.cu`：

1.  **移除早期 Return**: 删除 L39-41 的 `return` 语句。
2.  **引入有效性掩码**: 定义 `bool valid_pixel = (pixel_x < grid_W && pixel_y < grid_H);`。
3.  **保护全局内存读取**: 仅在 `valid_pixel` 为真时读取 `fx`, `fy`, `fz`。
4.  **保护计算与写入**: 仅在 `valid_pixel` 为真时累加 `G_real_val`, `G_imag_val` 以及写入最终结果。
5.  **保持同步完整性**: 确保 `for` 循环和 `__syncthreads()` 对所有线程（无论是否在图像内）都执行。

这个修改将解决边缘块死锁的问题，同时保持算法逻辑不变。