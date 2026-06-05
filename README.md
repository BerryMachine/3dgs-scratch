# gsplat-scratch

3D Gaussian Splatting implemented from scratch (guided by [Kerbl et al. 2023](https://arxiv.org/abs/2308.04079)) and trained on the NeRF-synthetic dataset. A staged rasterizer — pure-PyTorch first for understanding, then accelerated — is used to reproduce paper-level PSNR on a couple of scenes. See `PROJECT.md` for goals, architecture, and roadmap.

## Setup
```bash
conda env create -f environment.yml
conda activate gsplat-scratch
python scripts/fetch_data.py        # download NeRF-synthetic into data/raw/
```
Full setup and usage instructions: _TBD_.
