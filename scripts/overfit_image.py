"""Visual overfit check: fit Gaussians to ONE real training image, save a figure.

End-to-end sanity for the Phase-1 pipeline (loader -> camera -> project -> render
-> loss -> autograd). Overfits a small Gaussian set to a single downscaled lego
frame and writes a [target | render | abs-error] strip to outputs/figures/.

This is a debug/verification entry point, not part of training. The real loop
lives in src/training/trainer.py. Phase-1 renderer is a Python per-Gaussian loop,
so keep resolution and point count modest.

Run: python scripts/overfit_image.py --scene lego --frame 0
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import imageio.v2 as imageio

from src.cameras import Camera
from src.data.blender import load_blender_scene
from src.gaussians import GaussianModel
from src.rasterizer.render import render
from src.training.losses import photometric_loss


def _psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.clamp_min(((pred - target) ** 2).mean(), 1e-8)
    return (-10.0 * torch.log10(mse)).item()


def main() -> None:
    p = argparse.ArgumentParser(description="Visual single-image overfit check.")
    p.add_argument("--scene", default="lego")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--frame", type=int, default=0, help="train-split frame index")
    p.add_argument("--res", type=int, default=128, help="square render resolution")
    p.add_argument("--points", type=int, default=4000)
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--scene-extent", type=float, default=1.3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="outputs/figures/overfit_image.png")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)

    # --- load one frame, downscale target + intrinsics together ---
    root = Path(args.data_root) / args.scene
    c2w_all, imgs_all = load_blender_scene(root, split="train")
    H0 = imgs_all.shape[-1]
    c2w = c2w_all[args.frame]
    target = imgs_all[args.frame].unsqueeze(0)                       # (1,3,H0,W0)
    target = F.interpolate(target, size=(args.res, args.res),
                           mode="area").squeeze(0).to(device)        # (3,res,res)

    with open(root / "transforms_train.json") as f:
        import json
        cam_angle_x = json.load(f)["camera_angle_x"]

    cam = Camera(c2w=c2w, width=args.res, height=args.res,
                 camera_angle_x=cam_angle_x, device=device)
    bg = torch.tensor([1.0, 1.0, 1.0], device=device)

    # --- student model: large initial scale so blobs are visible ---
    model = GaussianModel.from_random(num_points=args.points,
                                      scene_extent=args.scene_extent, device=str(device))
    model.active_sh_degree = 0  # color-only fit; geometry is the point of the check

    opt = torch.optim.Adam([
        {"params": [model.means],         "lr": 1e-3},
        {"params": [model.log_scales],    "lr": 5e-3},
        {"params": [model.quats],         "lr": 1e-3},
        {"params": [model.logit_opacity], "lr": 5e-2},
        {"params": [model.sh_dc],         "lr": 1e-2},
    ], eps=1e-15)

    psnr0 = _psnr(render(model, cam, args.res, args.res, bg).clamp(0, 1).detach(), target)
    print(f"[overfit] {args.scene} frame {args.frame} @ {args.res}px, "
          f"{args.points} pts, {args.iters} iters | init PSNR {psnr0:.2f} dB")

    for it in range(args.iters):
        pred = render(model, cam, args.res, args.res, bg)
        loss = photometric_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (it + 1) % 50 == 0 or it == 0:
            print(f"  iter {it + 1:4d}  loss {loss.item():.4f}")

    with torch.no_grad():
        final = render(model, cam, args.res, args.res, bg).clamp(0, 1)
    psnr_n = _psnr(final, target)
    print(f"[overfit] final PSNR {psnr_n:.2f} dB  (Δ {psnr_n - psnr0:+.2f})")

    # --- save [target | render | abs-error] strip ---
    def to_np(t: torch.Tensor) -> np.ndarray:
        return (t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    err = (final - target).abs().clamp(0, 1)
    strip = np.concatenate([to_np(target), to_np(final), to_np(err)], axis=1)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out_path, strip)
    print(f"[overfit] wrote {out_path}")


if __name__ == "__main__":
    main()
