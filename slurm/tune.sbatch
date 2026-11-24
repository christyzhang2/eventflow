#!/bin/bash
# Random hyper-parameter search on one GPU. Usage (from the repository root):
#   sbatch --job-name=gru_base slurm/tune.sbatch --model gru --inputs sev,gap,sens,miss,ctx --name gru_base
# Every argument is passed on to src/tune.py. Logs go to logs/, trials to results/tuning/<name>.csv.
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
python src/tune.py "$@"
