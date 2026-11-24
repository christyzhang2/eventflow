#!/bin/bash
# Stage 2 of the tuning (top-3 configurations x 3 seeds, GRU and Transformer). From the repository root:
#   sbatch slurm/stage2.sbatch      (we submit with --partition=gpu when ws-ia is full: per-user job limit there)
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --job-name=stage2
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
python src/stage2.py
