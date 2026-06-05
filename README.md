# gsplat-scratch

3D Gaussian Splatting implemented from scratch (guided by [Kerbl et al. 2023](https://arxiv.org/abs/2308.04079)) and trained on the NeRF-synthetic dataset. A pure-PyTorch rasterizer is implemented. 

Goal: Reproduce paper-level PSNR on a couple of scenes. See `PROJECT.md` for goals, architecture, and roadmap.

overfit_image.png [left: target, middle: ours, right: absolute difference]

## Setup
```bash
conda env create -f environment.yml
conda activate gsplat-scratch
python scripts/fetch_data.py        # download NeRF-synthetic into data/raw/
```

Full setup and usage instructions: _TBD_.
