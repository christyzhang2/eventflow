#!/bin/bash
# Re-run the 18 stage-2 runs and save the test probabilities (tags final_*). From the repository root:
#   sbatch --partition=gpu slurm/final_preds.sbatch
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --job-name=final_preds
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
python src/stage2.py --final
python src/test_ensemble.py
