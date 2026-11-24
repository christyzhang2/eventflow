#!/bin/bash
# Retrain the best GRU and Transformer configs once (seed 0) and save the weights to results/ckpt/ for the generation study.
#   sbatch --partition=gpu slurm/save_models.sbatch
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=save_models
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
python src/stage2.py --ckpt
