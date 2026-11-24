#!/bin/bash
# One deep-model run on one GPU. Usage (from the repository root):
#   sbatch slurm/deep_run.sbatch --model gru --layers 2
# Every argument is passed on to src/deep.py. Logs go to logs/.
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=deep
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
python src/deep.py "$@"
