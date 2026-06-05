# 3D Gaussian Splatting from scratch
> Conda env: gsplat-scratch | W&B: 3dgs-scratch/<entity-TBD> | Updated: 2026-06-05

## Goal
Implement 3D Gaussian Splatting from scratch for hands-on learning, guided by Kerbl et al.
2023 (arxiv 2308.04079), and train on the NeRF-synthetic (Blender) dataset. A staged
rasterizer (pure-PyTorch first for understanding, then accelerated) underpins the work.
Success = reproduce ≈33 PSNR on 1–2 scenes (lego primary, chair secondary).

## Stack
- Python 3.11 (conda env `gsplat-scratch`)
- PyTorch 2.x + CUDA 12.1: model + differentiable rendering (RTX 2060 = sm_75)
- Hydra + OmegaConf: config management, CLI overrides
- W&B: experiment tracking
- ruff: linting | mypy: type checking | pytest: testing
- imageio/pillow, numpy, einops, tqdm; lpips for eval metric
- Phase-2 accelerator (gsplat / diff-gaussian-rasterization / custom CUDA): TBD

## Architecture
- src/gaussians.py: Gaussian parameter container + activations only — no render/train logic
- src/cameras.py: camera intrinsics (from camera_angle_x), world→view, projection — geometry only
- src/data/blender.py: NeRF-synthetic loader, white-bg compositing — data loading only
- src/rasterizer/: sh.py (SH→RGB), project.py (3D cov + EWA 2D projection), render.py (alpha blend)
- src/training/: losses.py (L1+D-SSIM), density.py (clone/split/prune), trainer.py (loop+optim)
- src/metrics.py: PSNR/SSIM/LPIPS
- scripts/: thin entry points — parse args, call src/, exit
- configs/: single source of all hyperparameters and paths
- outputs/: gitignored checkpoints + figures | data/: gitignored datasets

## Testing Strategy
- tests/test_data_loader.py: camera count, image shape, white-bg. Run after src/data/.
- tests/test_cameras.py: focal from camera_angle_x, camera-center round-trip, depth sign, NDC near/far planes. Run after src/cameras.py.
- tests/test_sh.py: degree-0 view-independence + init round-trip, analytic basis values at axes, warmup ignores higher degrees. Run after src/rasterizer/sh.py.
- tests/test_project.py: on-axis pixel projection, circular/analytic conic, frustum culling, radius monotonicity, grad-flow to means. Run after src/rasterizer/project.py.
- tests/test_render_forward.py: bg fill, single-Gaussian peak+radial falloff, opacity scaling, depth-ordered occlusion, grad flow. Run after src/rasterizer/.
- tests/test_overfit_single_image.py: optimize to one image, assert PSNR threshold. Run after training/rasterizer.
- tests/test_density_control.py: synthetic grads → clone/split/prune counts. Run after src/training/density.py.
- scripts/debug_gradients.py: gradcheck projection+blend on tiny config. Run when rasterizer math changes.
- Full suite: `pytest tests/ -x`

## TODO
- [ ] Phase 0 — Setup [BLOCKING]
  - [x] Create conda env `gsplat-scratch` from environment.yml
  - [x] [BLOCKING] Verify CUDA reaches the RTX 2060 (torch.cuda.is_available + tiny kernel); resolve missing nvidia-smi
  - [x] Implement scripts/fetch_data.py → download + extract nerf_synthetic into data/raw/
  - [x] Implement src/data/blender.py; make tests/test_data_loader.py pass
- [x] Phase 1 — Pure-PyTorch rasterizer
  - [x] src/gaussians.py: param container + random cube init + activations
  - [x] src/cameras.py: intrinsics/extrinsics + projection matrices
  - [x] src/rasterizer/sh.py: real SH basis up to degree 3
  - [x] src/rasterizer/project.py: Σ=R S Sᵀ Rᵀ + EWA 2D projection
  - [x] src/rasterizer/render.py: depth-sort + front-to-back alpha blend
  - [x] src/training/losses.py: L1 + D-SSIM (λ=0.2)
  - [x] Make test_render_forward + test_overfit_single_image pass; visual overfit check
- [ ] Phase 2 — Accelerate + full training
  - [ ] [BLOCKING] Decide Phase 2 accelerator mechanism (see Open Questions)
  - [ ] Swap in fast rasterizer; src/training/density.py + trainer.py
  - [ ] [CLUSTER] 30k-iter run on lego → evaluate.py reports PSNR/SSIM/LPIPS; target ≈33
  - [ ] [CLUSTER] Repeat on chair

## Done
- [2026-06-03] Project initialized via PLAN mode; scaffold + configs + docs generated
- [2026-06-03] Phase 0 env + GPU verified: conda env `gsplat-scratch` created; RTX 2060 (driver 550.163.01) reachable from torch 2.5.1, tiny CUDA kernel ran
- [2026-06-05] Phase 0 data loader green (test_data_loader: counts/shapes/white-bg). src/gaussians.py implemented: param container + exp/sigmoid/normalize activations + random-cube init + quat→R.
- [2026-06-05] src/cameras.py done (tests/test_cameras.py green): focal from camera_angle_x, GL→CV world_view, EWA pixel path + OpenGL NDC projection matrix.
- [2026-06-05] src/rasterizer/sh.py done (tests/test_sh.py green): real SH basis to degree 3, coefficient-major (N,C,3) layout, progressive-degree warmup. Asserts intentionally omitted (degree fixed at 3; YAGNI).
- [2026-06-05] src/rasterizer/project.py done (tests/test_project.py green): EWA Σ'=JWΣWᵀJᵀ, 1.3·tan Jacobian clamp, +0.3 dilation, closed-form conic, frustum cull + masked scatter-back for density-control grads.
- [2026-06-05] src/rasterizer/render.py done (tests/test_render_forward.py green): SH color eval, depth-sort visible set, front-to-back alpha-over blend with α≤0.99 clamp + white-bg composite. Phase-1 per-pixel loop (correctness over speed).
- [2026-06-05] src/training/losses.py done (tests/test_losses.py green): L1, windowed SSIM (11×11 σ=1.5, per-channel conv, reused by metrics), D-SSIM=1−SSIM, photometric (1−λ)L1+λD-SSIM.
- [2026-06-05] Phase-1 end-to-end verified: test_render_forward + test_overfit_single_image green (6 passed). Visual overfit check via scripts/overfit_image.py: lego frame 0 @ 100px, 3000 pts, SH deg 0, 300 iters → 6.96→29.38 dB; figure outputs/figures/overfit_image.png (render matches target, near-black error map). Phase-1 pure-PyTorch rasterizer complete.

## Open Questions
- [BLOCKING for Phase 2] Phase 2 accelerator: gsplat vs diff-gaussian-rasterization vs own CUDA — decide after Phase 1 works.
- W&B entity (user's username) + confirm project name `3dgs-scratch`.
- Which improvements to ablate later: 3DGS-MCMC / Mip-Splatting / abs-grad densification — out of scope until vanilla works.

## Key Decisions
- [2026-06-03] Staged rasterizer (pure-PyTorch → accelerated): learn the math first, then chase paper PSNR.
- [2026-06-03] Vanilla 3DGS only; defer all improvements until vanilla is correct and understood.
- [2026-06-03] Local 2060 for dev/debug, Alliance cluster (SLURM) for full 30k-iter runs.
- [2026-06-03] Target ≈33 PSNR on 1–2 scenes (lego, chair), not all 8.
- [2026-06-03] NeRF-synthetic init = random ~100k-point cube (no COLMAP SfM for synthetic scenes).
- [2026-06-03] Env named `gsplat-scratch` to disambiguate from the Nerfstudio `gsplat` library.
- [2026-06-05] Camera convention: convert OpenGL c2w → CV (+z forward, y down) via diag(1,−1,−1); keep both an EWA pixel-space path (camera_to_pixel) and an OpenGL NDC path (full_proj_transform). project.py must pick which it consumes.

## Notes
- Local GPU verified [2026-06-03]: RTX 2060 6 GB, driver 550.163.01, torch 2.5.1 CUDA build, tiny kernel ran. 6 GB VRAM is tight at 800×800 with growing Gaussian count — keep full 30k runs on the cluster.
- NeRF-synthetic: 8 scenes, 800×800 RGBA, white bg, 100 train / 100 val / 200 test per scene.
- Reference impl conventions (graphdeco-inria) for LR schedule, densification thresholds, opacity reset.
