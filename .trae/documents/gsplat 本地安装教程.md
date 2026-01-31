# gsplat 本地安装指南 (CUDA 12.8 + RTX 5060Ti)

由于当前安装的 `gsplat` (v1.5.3) 似乎与项目代码（基于旧版 API）不兼容，以下步骤将指导您删除现有库，克隆旧版本代码，并进行本地编译安装。

### 1. 卸载现有 gsplat

首先，清除当前环境中可能不兼容的版本：

```powershell
pip uninstall gsplat
```

### 2. 克隆兼容版本代码

项目代码使用了 `spherical_harmonics` 和 `fully_fused_projection_2dgs`，这些 API 主要存在于 `gsplat` v0.1.x 到 v1.0.0 之前的版本。建议尝试克隆 `v0.1.11` 或 `v1.0.0` 之前的版本。

```powershell
# 克隆 gsplat 仓库
git clone https://github.com/nerfstudio-project/gsplat.git
cd gsplat

# 检出兼容的旧版本 (推荐 v0.1.11 或尝试 0.1.9)
git checkout v0.1.11
```

### 3. 设置编译环境 (关键)

由于您的 CUDA 版本较新 (12.8) 而显卡也是最新的 RTX 5060Ti (架构 sm\_90 或更高)，编译旧版 CUDA 代码可能需要注意架构兼容性。

**设置环境变量**：
在 PowerShell 中运行以下命令以指定目标架构（50 系列显卡通常是 compute\_120，但如果旧版不支持，可尝试 89 或更低兼容模式）：

```powershell
$env:TORCH_CUDA_ARCH_LIST="8.9;9.0"
$env:DISTUTILS_USE_SDK=1
$env:MSSdk=1
```

### 4. 本地编译安装

在 `gsplat` 目录下运行 pip 安装命令。这会触发本地 CUDA 编译，可能需要几分钟。

```powershell
pip install .
```

### 5. 验证安装

安装完成后，返回项目目录并测试导入：

```powershell
cd ..
python -c "import gsplat; print(gsplat.__version__)"
```

如果成功输出版本号且没有报错，说明安装成功。之后您可以重新运行 `hsplat` 的主程序。
