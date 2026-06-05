# CLAUDE.md — gsplat-scratch
> 3D Gaussian Splatting implemented from scratch, trained on NeRF-synthetic.
> Read PROJECT.md for goal, architecture, TODO, and decisions.
## Commands
- Env: `conda env create -f environment.yml` then `conda activate gsplat-scratch`
- Test: `pytest tests/ -x`
- Lint: `ruff check src/ scripts/ tests/`
- Type check: `mypy src/`
- Data: `python scripts/fetch_data.py`
- Train: `python scripts/train.py scene=lego`
- Eval: `python scripts/evaluate.py scene=lego checkpoint=<path>`

## Architecture (where code goes)
- src/ — importable logic only; no `if __name__ == "__main__"`
- scripts/ — thin entry points: parse args, call src/, exit
- configs/ — ALL hyperparameters + paths; nothing hardcoded elsewhere
- src/rasterizer/ — projection + blend math (Phase 1 pure-PyTorch)
- src/training/ — loop, losses, density control (orchestration, not math)