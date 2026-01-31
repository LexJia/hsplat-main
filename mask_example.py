import torch

# 1. 模拟数据：假设有 5 个高斯点
# 每个点有 [x, y, z] 坐标
# 注意观察第 3 列 (Z轴/深度)
means = torch.tensor([
    [1.0, 2.0, 5.0],  # 点A: Z=5.0 (远 > 0.2) -> 保留
    [0.5, 0.5, 0.1],  # 点B: Z=0.1 (太近 < 0.2) -> 剔除
    [-1.0, 0.0, -2.0],# 点C: Z=-2.0 (在背后 < 0.2) -> 剔除
    [2.0, 1.0, 1.5],  # 点D: Z=1.5 (远 > 0.2) -> 保留
    [0.0, 0.0, 0.21]  # 点E: Z=0.21 (刚好大于 0.2) -> 保留
])

# 模拟 samples 字典
samples = {"means": means}

# 2. 设定阈值
z_threshold = 0.2
print(f"阈值 (z_threshold): {z_threshold}\n")

print("原始坐标 (Means):")
print(samples["means"])
print("-" * 30)

# 3. 执行核心代码
# samples["means"][:, 2] 取出所有行的第2列（即 Z 坐标）
z_values = samples["means"][:, 2]
print(f"提取出的 Z 坐标: {z_values}")

# 生成掩码 (Mask)
mask = z_values > z_threshold
print(f"生成的掩码 (Mask): {mask}")
print("-" * 30)

# 4. 应用掩码进行过滤
filtered_means = samples["means"][mask]

print("过滤后的坐标 (只保留 Mask 为 True 的行):")
print(filtered_means)
