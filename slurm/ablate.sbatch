#!/bin/bash
# Ablations: 3 seeds run side by side on one GPU (the models are tiny). From the repository root:
#   sbatch --partition=gpu slurm/ablate.sbatch      (ws-ia works too when it is below the per-user job limit)
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --job-name=ablate
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
for s in 0 1 2; do python src/ablate.py --seed $s > logs/ablate_seed$s-$SLURM_JOB_ID.out 2>&1 & done
wait
