
import os
import argparse
import torch
import numpy as np
import imageio.v2 as imageio
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import lpips
import pandas as pd
from tqdm import tqdm

def load_image(path):
    """Load an image and normalize to [0, 1]."""
    img = imageio.imread(path)
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    return img

def calculate_metrics(gt_path, pred_path, lpips_fn, device='cuda'):
    """Calculate PSNR, SSIM, and LPIPS for a pair of images."""
    if not os.path.exists(gt_path) or not os.path.exists(pred_path):
        return None

    gt = load_image(gt_path)
    pred = load_image(pred_path)

    # Ensure same shape (crop if necessary, centered)
    h, w = min(gt.shape[0], pred.shape[0]), min(gt.shape[1], pred.shape[1])
    
    # Center crop
    y1_gt, x1_gt = (gt.shape[0] - h) // 2, (gt.shape[1] - w) // 2
    y1_pred, x1_pred = (pred.shape[0] - h) // 2, (pred.shape[1] - w) // 2
    
    gt = gt[y1_gt:y1_gt+h, x1_gt:x1_gt+w]
    pred = pred[y1_pred:y1_pred+h, x1_pred:x1_pred+w]

    # PSNR
    psnr_val = psnr(gt, pred, data_range=1.0)

    # SSIM (multichannel if RGB)
    channel_axis = -1 if gt.ndim == 3 else None
    ssim_val = ssim(gt, pred, data_range=1.0, channel_axis=channel_axis)

    # LPIPS (requires tensor [1, C, H, W] in [-1, 1])
    # Convert to tensor
    gt_t = torch.tensor(gt).permute(2, 0, 1).unsqueeze(0).float().to(device) if gt.ndim == 3 else torch.tensor(gt).unsqueeze(0).unsqueeze(0).float().to(device)
    pred_t = torch.tensor(pred).permute(2, 0, 1).unsqueeze(0).float().to(device) if pred.ndim == 3 else torch.tensor(pred).unsqueeze(0).unsqueeze(0).float().to(device)
    
    # Normalize to [-1, 1]
    gt_t = gt_t * 2.0 - 1.0
    pred_t = pred_t * 2.0 - 1.0
    
    # Expand 1-channel to 3-channel for LPIPS if necessary
    if gt_t.shape[1] == 1:
        gt_t = gt_t.repeat(1, 3, 1, 1)
        pred_t = pred_t.repeat(1, 3, 1, 1)

    with torch.no_grad():
        lpips_val = lpips_fn(gt_t, pred_t).item()

    return {"PSNR": psnr_val, "SSIM": ssim_val, "LPIPS": lpips_val}

def main():
    parser = argparse.ArgumentParser(description="Evaluate CGH results against ground truth.")
    parser.add_argument("--results_dir", type=str, default="./results/gaussian_naive_fast/ficus", help="Root directory containing result folders")
    parser.add_argument("--output_csv", type=str, default="evaluation_ficus_fast_awb_metrics.csv", help="Output CSV file for metrics")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize LPIPS (VGG)
    lpips_fn = lpips.LPIPS(net='vgg').to(device)

    results_dir = Path(args.results_dir)
    scenes = [d for d in results_dir.iterdir() if d.is_dir()]
    
    all_metrics = []

    print(f"Found {len(scenes)} scenes in {results_dir}")

    for scene_path in tqdm(scenes, desc="Evaluating Scenes"):
        scene_name = scene_path.name
        
        # Usually results are stored in frame_X subfolders
        frames = sorted([f for f in scene_path.iterdir() if f.is_dir() and f.name.startswith("frame_")])
        
        for frame_path in frames:
            frame_id = frame_path.name
            
            # Find generated amplitude and target amplitude
            # Naming convention from main.py: 
            # Generated: {target_asset}_amp_..._frames.png OR amp.png
            # Target: {target_asset}_target_..._frames.png OR target.png
            
            # Try to find the files flexibly
            gen_files = list(frame_path.glob("*amp*.png"))
            target_files = list(frame_path.glob("*target*.png"))
            
            # Filter out target files from gen_files if overlap (though glob shouldn't overlap if naming distinct)
            gen_files = [f for f in gen_files if "target" not in f.name]
            
            if not gen_files or not target_files:
                # Try looking for specific color channels if RGB was split
                # e.g. amp_c_0.png, target_c_0.png
                # This script assumes combined RGB or single channel for simplicity, 
                # or calculates per-channel average.
                continue

            # Assuming the last modified or shortest name is the main result
            # Or strict matching:
            # We look for the main RGB output if available
            
            # Strategy: Match pairs by channel suffix or assume single image
            # Case 1: Separate channels (amp_c_0.png vs target_c_0.png)
            # Case 2: Combined RGB (amp.png vs target.png)
            
            pairs = []
            
            # Check for combined RGB first
            # Updated pattern: gaussians_amp_..._color_0.png (where color_0 actually means full color/channel 0 of set)
            # Or just generic *amp*color*.png
            gen_rgb = [f for f in gen_files if "color" in f.name]
            target_rgb = [f for f in target_files if "color" in f.name]
            
            if gen_rgb and target_rgb:
                 # Prefer files ending with color_0.png if multiple exist, as that's often the main output
                 g_best = next((f for f in gen_rgb if f.name.endswith("color_0.png")), gen_rgb[0])
                 t_best = next((f for f in target_rgb if f.name.endswith("color_0.png")), target_rgb[0])
                 pairs.append((g_best, t_best, "RGB"))
            else:
                # Check for individual channels (e.g. gaussians_amp_z0_c_0_8um_1frames.png)
                for ch in range(3):
                    # Glob pattern updated to match observed filenames
                    # Old: *amp*c_{ch}*.png
                    # New potential: *amp*channel_{ch}*.png or keep permissive
                    g = list(frame_path.glob(f"*amp*c_{ch}*.png"))
                    t = list(frame_path.glob(f"*target*c_{ch}*.png"))
                    if g and t:
                        pairs.append((g[0], t[0], f"Ch_{ch}"))

            for gen_p, target_p, tag in pairs:
                metrics = calculate_metrics(target_p, gen_p, lpips_fn, device)
                if metrics:
                    metrics["Scene"] = scene_name
                    metrics["Frame"] = frame_id
                    metrics["Channel"] = tag
                    all_metrics.append(metrics)

    if not all_metrics:
        print("No valid image pairs found to evaluate.")
        return

    df = pd.DataFrame(all_metrics)
    
    # Calculate averages
    print("\n=== Evaluation Results ===")
    print(df.groupby("Scene")[["PSNR", "SSIM", "LPIPS"]].mean())
    
    avg_psnr = df["PSNR"].mean()
    avg_ssim = df["SSIM"].mean()
    avg_lpips = df["LPIPS"].mean()
    
    print("\n=== Overall Average ===")
    print(f"PSNR: {avg_psnr:.4f}")
    print(f"SSIM: {avg_ssim:.4f}")
    print(f"LPIPS: {avg_lpips:.4f}")

    df.to_csv(args.output_csv, index=False)
    print(f"\nDetailed metrics saved to {args.output_csv}")

if __name__ == "__main__":
    main()
