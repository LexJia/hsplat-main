
import sys
import importlib.util

def check_package(package_name, import_name=None):
    if import_name is None:
        import_name = package_name
    
    try:
        if import_name == "gsplat":
            # gsplat 特殊处理，检查 cuda 扩展
            import gsplat
            print(f"✅ {package_name} (v{gsplat.__version__}) installed.")
            try:
                from gsplat.cuda._wrapper import spherical_harmonics
                print(f"   - gsplat.cuda._wrapper importable (CUDA extensions ok)")
            except Exception as e:
                print(f"   ⚠️ gsplat installed but CUDA extension import failed: {e}")
                print(f"      (This is expected if no GPU/CUDA is detected or compile failed)")
        
        elif import_name == "pytorch3d":
             import pytorch3d
             print(f"✅ {package_name} installed.")
        
        else:
            __import__(import_name)
            print(f"✅ {package_name} installed.")
            
    except ImportError:
        print(f"❌ {package_name} NOT found.")
        return False
    except Exception as e:
        print(f"❌ {package_name} error: {e}")
        return False
    return True

print("=== Environment Verification ===")

# 1. Core System
print("\n[Core Libraries]")
check_package("torch")
try:
    import torch
    print(f"   - PyTorch Version: {torch.__version__}")
    print(f"   - CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   - CUDA Device: {torch.cuda.get_device_name(0)}")
except:
    pass

check_package("numpy")
check_package("scipy")
check_package("tyro")
check_package("tqdm")

# 2. Graphics/Vis
print("\n[Graphics & Visualization]")
check_package("imageio")
check_package("matplotlib")
check_package("trimesh")
check_package("open3d")

# 3. Project Specific
print("\n[Project Dependencies]")
check_package("gsplat")
check_package("pytorch3d")

print("\n=== Verification Complete ===")
