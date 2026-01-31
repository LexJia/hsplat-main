### 本地编译安装 gsplat 教程

根据您的环境（Windows, CUDA 12.8, RTX 5060 Ti），建议按照以下步骤进行彻底的重新安装。

#### 1. 卸载现有版本
首先确保卸载已安装的 gsplat，避免残留文件干扰。

```powershell
pip uninstall gsplat
# 如果有缓存，建议手动删除（可选）
# rm -rf build/ dist/ *.egg-info
```

#### 2. 获取源码
克隆 gsplat 官方仓库到本地（建议与 hsplat 同级目录，或者直接在 hsplat 外部）：

```powershell
git clone https://github.com/nerfstudio-project/gsplat.git
cd gsplat
# 切换到推荐的稳定版本（可选，hsplat 代码较旧，可能需要 0.1.x 或 1.0.0 版本，但先尝试最新版）
# git checkout v1.0.0 
```

*注意：* `hsplat` 代码中引用了 `gsplat.cuda._wrapper`，这在 gsplat v1.0+ 中可能已经被重构。如果最新版编译后仍然报错 `ImportError`，您可能需要检出旧版本（如 `v0.1.11`）。

#### 3. 设置编译环境
在 Windows 下编译 CUDA 扩展，设置适当的环境变量非常重要。

```powershell
# 设置 CUDA 架构（RTX 5060 Ti 属于 Ada Lovelace 架构，通常对应 sm_89，但 CUDA 12.8 向下兼容）
# 注意：PyTorch 官方目前最高支持 CUDA 12.4，确保您的 PyTorch 版本与本地 CUDA 12.8 兼容
$env:TORCH_CUDA_ARCH_LIST="8.9"

# 强制使用本地 CUDA 编译器
$env:CUDA_HOME="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"

# 解决 Windows 编译常见错误
$env:DISTUTILS_USE_SDK=1
$env:MSSdk=1
```

#### 4. 本地编译安装
使用 `--no-build-isolation` 避免构建隔离，确保使用当前环境的 PyTorch 和 Numpy。

```powershell
pip install . --no-build-isolation --verbose
```
或者，如果您想进行开发模式安装（修改代码后无需重装）：
```powershell
pip install -e . --no-build-isolation --verbose
```

#### 5. 验证安装
安装完成后，在 Python 中尝试导入：

```python
python -c "import gsplat; print(gsplat.__version__)"
```
如果能正常输出版本号且不报错，即说明安装成功。
