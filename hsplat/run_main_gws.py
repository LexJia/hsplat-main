import argparse
import os
import subprocess
import sys
from pathlib import Path


# SCENES_360 = ["garden", "kitchen", "room", "counter", "bicycle", "stump", "bonsai"]
# SCENES_360 = ["bonsai"]
# SCENES_BLENDER = ["lego", "ficus", "drums", "ship", "mic", "materials", "chair", "hotdog"]
SCENES_BLENDER = ["ficus"]


def quote_cmd(cmd: list[str]) -> str:
    return " ".join([f'"{c}"' if any(ch.isspace() for ch in c) else c for c in cmd])


def run_one(cmd: list[str], dry_run: bool = False) -> None:
    print(quote_cmd(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def get_formatted_out_path(output_root: Path, target_asset: str, method: str, scene: str, resolution: tuple, ckpt_path: str) -> Path:
    """
    根据规范生成输出路径：
    基元名称_CGH渲染方法/场景名称/分辨率_迭代次数
    """
    # 1. 基元名称规范化
    if "gaussians" in target_asset:
        prim_name = "gaussian"
    elif "mesh" in target_asset:
        prim_name = "mesh"
    elif "points" in target_asset:
        prim_name = "point"
    else:
        prim_name = target_asset

    # 2. 组合基元名称和渲染方法
    # method: alpha_wave_blending, naive_fast, etc.
    experiment_group = f"{prim_name}_{method}"

    # 3. 提取迭代次数 (假设路径包含 'ckpt_XXXX.pt')
    # 例如: .../ckpts/ckpt_29999.pt -> 30k
    try:
        ckpt_name = Path(ckpt_path).stem  # ckpt_29999
        iter_num = int(ckpt_name.split("_")[-1])
        iter_str = f"{round((iter_num + 1) / 1000)}k"
    except (ValueError, IndexError):
        iter_str = "unknown_iter"

    # 4. 组合分辨率
    res_str = f"{resolution[0]}x{resolution[1]}"

    # 5. 构建完整路径
    # results/gaussian_naive_fast/ficus/1024x1024_30k
    return output_root / experiment_group / scene / f"{res_str}_{iter_str}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results", help="输出根目录，默认 results")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    parser.add_argument("--env", default="gaussian4CGH", help="期望的 conda 环境名（仅用于提示）")
    # parser.add_argument("--fast", action="store_true", help="使用快速模式 (Fast GWS, naive_fast)，复现论文中的高渲染速度")
    args = parser.parse_args()
    
    # 手动控制开关：True 开启快速模式 (Fast GWS), False 开启精确模式 (Exact GWS)
    use_fast_mode = True
    
    # 确定渲染方法名称
    method_str = "naive_fast" if use_fast_mode else "alpha_wave_blending"
    
    # 手动选择基元类型 (Target Asset)
    # 可选值: "gaussians", "textured_mesh", "points_from_mesh", "points_from_sfm", "points_from_gaussians"
    target_asset_type = "gaussians"

    output_dir = Path(args.output_dir)

    # 提示当前环境（脚本本身不能“激活”当前 shell 环境）
    cur_env = os.environ.get("CONDA_DEFAULT_ENV")
    if cur_env:
        print(f"[Info] 当前 conda 环境: {cur_env}")
    else:
        print("[Warn] 未检测到已激活的 conda 环境（CONDA_DEFAULT_ENV 为空）。")
        print(f"       建议先运行: conda activate {args.env}")

    # 用当前解释器跑 main.py：只要你是在 gaussian4CGH 环境里执行本脚本，就会自动用对依赖
    py = sys.executable

    # ========== Mip-NeRF 360 ==========
    # for scene in SCENES_360:
    #     culling_scale_factor = 1 if scene.lower() == "room" else 2
    #     resolution = (1024, 1536)
    #     ckpt_path = f"models/mipnerf360_tri_num/{scene}/ckpts/ckpt_29999.pt"
    #
    #     out_path = get_formatted_out_path(
    #         output_dir, target_asset_type, method_str, scene, resolution, ckpt_path
    #     )
    #     out_path.mkdir(parents=True, exist_ok=True)
    #
    #     cmd = [
    #         py, "main.py",
    #         f"--target_asset={target_asset_type}",
    #         f"--method={method_str}",
    #         # "--method=naive_fast",
    #         "--num_frames=1",
    #         "--channel=3",
    #         # "--num_points=15000",
    #         f"--gs_model_path=models/mipnerf360_default/{scene}/1000000/ckpts/ckpt_29999.pt",
    #         f"--data_path={ckpt_path}",
    #         f"--out_path={out_path.as_posix()}",
    #         f"--scene_dir=data/360_v2/{scene}",
    #         "--out_resolution_hologram", str(resolution[0]), str(resolution[1]),
    #         "--resolution_scale_factor", "2",
    #         "--culling_scale_factor", str(culling_scale_factor),
    #     ]
    #     run_one(cmd, dry_run=args.dry_run)

    # ========== Blender ==========
    for scene in SCENES_BLENDER:
        resolution = (1024, 1024)
        ckpt_path = f"models/blender_tri_num_white_bg/{scene}/ckpts/ckpt_29999.pt"
        
        out_path = get_formatted_out_path(
            output_dir, target_asset_type, method_str, scene, resolution, ckpt_path
        )
        out_path.mkdir(parents=True, exist_ok=True)
    
        cmd = [
            py, "main.py",
            f"--target_asset={target_asset_type}",
            f"--method={method_str}",
            "--num_frames=1",
            "--channel=3",
            # "--num_points=15000",
            f"--gs_model_path=models/blender_default/{scene}/1000000/ckpts/ckpt_29999.pt",
            f"--data_path={ckpt_path}",
            f"--out_path={out_path.as_posix()}",
            f"--scene_dir=data/nerf_synthetic/{scene}",
            "--out_resolution_hologram", str(resolution[0]), str(resolution[1]),
            "--resolution_scale_factor", "2",
        ]
        run_one(cmd, dry_run=args.dry_run)
    
    print("\nDone.")


if __name__ == "__main__":
    main()
