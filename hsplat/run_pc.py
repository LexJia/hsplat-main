import argparse
import os
import subprocess
import sys
from pathlib import Path


SCENES_360 = ["garden", "kitchen", "room", "counter", "bicycle", "stump", "bonsai"]
SCENES_BLENDER = ["hotdog", "lego", "ficus", "drums", "ship", "mic", "materials", "chair"]


def quote_cmd(cmd: list[str]) -> str:
    return " ".join([f'"{c}"' if any(ch.isspace() for ch in c) else c for c in cmd])


def run_one(cmd: list[str], dry_run: bool = False) -> None:
    print(quote_cmd(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results", help="输出根目录，默认 results")
    parser.add_argument("--pc_scale_multiplier", type=float, default=1.0, help="点云缩放倍率，默认 1.0")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    parser.add_argument("--env", default="gaussian4CGH", help="期望的 conda 环境名（仅用于提示）")
    args = parser.parse_args()

    # 提示当前 conda 环境（脚本本身不能激活 shell 环境）
    cur_env = os.environ.get("CONDA_DEFAULT_ENV")
    if cur_env:
        print(f"[Info] 当前 conda 环境: {cur_env}")
    else:
        print("[Warn] 未检测到已激活的 conda 环境（CONDA_DEFAULT_ENV 为空）。")
        print(f"       建议先运行: conda activate {args.env}")

    output_dir = Path(args.output_dir)
    tag_dir = f"pc_from_mesh_{args.pc_scale_multiplier:g}"

    # 用当前解释器跑 main.py：只要你在 gaussian4CGH 环境里执行本脚本，就会用对依赖
    py = sys.executable

    # ========== Mip-NeRF 360 ==========
    for scene in SCENES_360:
        out_path = output_dir / tag_dir / scene
        out_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            py, "main.py",
            "--target_asset=points_from_mesh",
            "--method=alpha_wave_blending",
            "--num_frames=1",
            "--channel=3",
            f"--gs_model_path=models/mipnerf360_default/{scene}/1000000/ckpts/ckpt_29999.pt",
            f"--data_path=models/processed_textured_mesh_cgh_v2/{scene}.npz",
            f"--out_path={out_path.as_posix()}",
            f"--scene_dir=data/360_v2/{scene}",
            "--out_resolution_hologram", "1024", "1536",
            "--resolution_scale_factor", "2",
            "--pc_scale_multiplier", str(args.pc_scale_multiplier),
        ]
        run_one(cmd, dry_run=args.dry_run)

    # ========== Blender ==========
    for scene in SCENES_BLENDER:
        out_path = output_dir / tag_dir / scene
        out_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            py, "main.py",
            "--target_asset=points_from_mesh",
            "--method=alpha_wave_blending",
            "--num_frames=1",
            "--channel=3",
            f"--gs_model_path=models/blender_default/{scene}/1000000/ckpts/ckpt_29999.pt",
            f"--data_path=models/processed_textured_mesh_cgh_v2/{scene}.npz",
            f"--out_path={out_path.as_posix()}",
            f"--scene_dir=data/nerf_synthetic/{scene}",
            "--out_resolution_hologram", "1024", "1024",
            "--resolution_scale_factor", "2",
            "--pc_scale_multiplier", str(args.pc_scale_multiplier),
        ]
        run_one(cmd, dry_run=args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
