#!/bin/bash
# SLURM submission for full training runs on the Alliance cluster.
# TODO (Phase 2): fill account, partition, module loads, and venv activation.
#
# Usage: sbatch scripts/submit_job.sh scene=lego

#SBATCH --job-name=gsplat-scratch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/experiments/%x-%j.out

# module load python/3.11 cuda
# source activate gsplat-scratch

python scripts/train.py "$@"
