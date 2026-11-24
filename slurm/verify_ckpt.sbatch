#!/bin/bash
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=verify_ckpt
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
python src/verify_ckpt.py
