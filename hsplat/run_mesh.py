import argparse
import os
import subprocess
import sys
from pathlib import Path


SCENES_360 = ["garden", "kitchen", "room", "counter", "bicycle", "stump", "bonsai"]
SCENES_BLENDER = ["hotdog", "lego", "ficus", "drums", "ship", "mic", "materials", "chair"]


def quote_cmd(cmd: list[str]) -> str:
    return " ".join([f'"{c}"' if any(ch.isspace() for ch in c) else c for c in cmd])


def run_one(cmd: list[str], env_overrides: dict | None = None, dry_run: bool = False) -> None:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    print(quote_cmd(cmd))
    if env_overrides:
        # 只显示覆盖项，避免刷屏
        print(f"  [env overrides] {env_overrides}")

    if dry_run:
        return

    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results", help="输出根目录，默认 results")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    parser.add_argument("--env", default="gaussian4CGH", help="期望的 conda 环境名（仅用于提示）")
    parser.add_argument("--cuda_360", default="5", help="360 场景 CUDA_VISIBLE_DEVICES，默认 5（与原脚本一致）")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # 提示当前 conda 环境（脚本本身不能“激活”当前 shell）
    cur_env = os.environ.get("CONDA_DEFAULT_ENV")
    if cur_env:
        print(f"[Info] 当前 conda 环境: {cur_env}")
    else:
        print("[Warn] 未检测到已激活的 conda 环境（CONDA_DEFAULT_ENV 为空）。")
        print(f"       建议先运行: conda activate {args.env}")

    py = sys.executable

    # ========== Polygon CGH with textured meshes / Mip-NeRF 360 ==========
    for scene in SCENES_360:
        out_path = output_dir / "polygon_sil" / scene
        out_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            py, "main.py",
            "--target_asset=textured_mesh",
            "--method=silhouette",
            "--num_frames=1",
            "--channel=3",
            f"--gs_model_path=models/mipnerf360_default/{scene}/1000000/ckpts/ckpt_29999.pt",
            f"--data_path=models/processed_textured_mesh_cgh_v2/{scene}.npz",
            f"--out_path={out_path.as_posix()}",
            f"--scene_dir=data/360_v2/{scene}",
            "--out_resolution_hologram", "1024", "1536",
            "--no_alpha_wave_blending",
            "--resolution_scale_factor", "2",
        ]

        run_one(
            cmd,
            env_overrides={"CUDA_VISIBLE_DEVICES": str(args.cuda_360)},
            dry_run=args.dry_run,
        )

    # ========== Blender ==========
    for scene in SCENES_BLENDER:
        out_path = output_dir / "polygon_sil" / scene
        out_path.mkdir(parents=True, exist_ok=True)

        cmd = [
            py, "main.py",
            "--target_asset=textured_mesh",
            "--method=silhouette",
            "--num_frames=1",
            "--channel=3",
            f"--gs_model_path=models/blender_default/{scene}/1000000/ckpts/ckpt_29999.pt",
            f"--data_path=models/processed_textured_mesh_cgh_v2/{scene}.npz",
            f"--out_path={out_path.as_posix()}",
            f"--scene_dir=data/nerf_synthetic/{scene}",
            "--out_resolution_hologram", "1024", "1024",
            "--no_alpha_wave_blending",
            "--resolution_scale_factor", "2",
        ]

        run_one(cmd, dry_run=args.dry_run)

    print("\nDone.")


if __name__ == "__main__":
    main()
