import argparse
import os
import subprocess
import sys
from pathlib import Path


SCENES_360 = ["garden", "kitchen", "room", "counter", "bicycle", "stump", "bonsai"]
# SCENES_BLENDER = ["lego", "ficus", "drums", "ship", "mic", "materials", "chair", "hotdog"]
SCENES_BLENDER = ["lego"]

def run_one(cmd: list[str], dry_run: bool = False) -> None:
    # 打印可复制的命令（带简单引用）
    pretty = " ".join([f'"{c}"' if (" " in c or "\t" in c) else c for c in cmd])
    print(pretty)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results", help="输出根目录，默认 results")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # 建议：如果你期待在 gaussian4CGH 环境中运行，可做个提示
    env_name = os.environ.get("CONDA_DEFAULT_ENV")
    if env_name is None:
        print("[Warn] 未检测到已激活的 conda 环境（CONDA_DEFAULT_ENV 为空）。")
        print("       建议先运行: conda activate gaussian4CGH")
    else:
        print(f"[Info] 当前 conda 环境: {env_name}")

    # 用当前解释器去跑 main.py（如果你已 activate gaussian4CGH，那这里就是环境内的 python）
    py = sys.executable

    # ========== Mip-NeRF 360 ==========
    # for scene in SCENES_360:
    #     culling_scale_factor = 1 if scene.lower() == "room" else 2
    #
    #     out_path = output_dir / "full_awb_matched" / scene
    #     out_path.mkdir(parents=True, exist_ok=True)
    #
    #     cmd = [
    #         py, "main.py",
    #         "--target_asset=gaussians",
    #         "--method=alpha_wave_blending",
    #         "--num_frames=1",
    #         "--channel=3",
    #         f"--gs_model_path=models/mipnerf360_default/{scene}/1000000/ckpts/ckpt_29999.pt",
    #         f"--data_path=models/mipnerf360_tri_num/{scene}/ckpts/ckpt_29999.pt",
    #         f"--out_path={out_path.as_posix()}",
    #         f"--scene_dir=data/360_v2/{scene}",
    #         "--out_resolution_hologram", "1024", "1536",
    #         "--resolution_scale_factor", "2",
    #         "--culling_scale_factor", str(culling_scale_factor),
    #     ]
    #     run_one(cmd, dry_run=args.dry_run)

    # ========== Blender ==========
    for scene in SCENES_BLENDER:
        out_path = output_dir / "full_awb_matched" / scene
        out_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            py, "main.py",
            "--target_asset=gaussians",
            "--method=alpha_wave_blending",
            "--num_frames=1",
            "--channel=3",
            f"--gs_model_path=models/blender_default/{scene}/1000000/ckpts/ckpt_29999.pt",
            f"--data_path=models/blender_tri_num_white_bg/{scene}/ckpts/ckpt_29999.pt",
            f"--out_path={out_path.as_posix()}",
            f"--scene_dir=data/nerf_synthetic/{scene}",
            "--out_resolution_hologram", "1024", "1024",
            "--resolution_scale_factor", "2",
        ]
        run_one(cmd, dry_run=args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
