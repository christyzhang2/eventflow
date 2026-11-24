#!/bin/bash
# Untuned default runs (3 seeds per model) + a 300-epoch test of the best tuned configs, all in ONE job
# (the cluster allows few concurrent jobs per user). Run from the repository root: sbatch slurm/baseline_and_epochs.sbatch
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=base_epochs
#SBATCH --output=logs/%x-%j.out
source ~/envs/eventflow/bin/activate
cd "$SLURM_SUBMIT_DIR"
NOTE="untuned default (d=128, 2 layers, dropout 0.1, lr 1e-3, 60 epochs), base inputs"
for s in 0 1 2; do
  python src/deep.py --model gru --seed $s --tag default_gru_s$s --note "$NOTE"
  python src/deep.py --model transformer --pos rope --seed $s --tag default_tr_s$s --note "$NOTE"
done
echo "##### EPOCH TEST: best GRU config (tuning trial 39), 300 epochs"
python src/deep.py --model gru --d_model 64 --layers 2 --dropout 0.003 --lr 0.0018 --wd 0.09 --batch 32 --epochs 300 --patience 40 --no_log --tag long_gru
echo "##### EPOCH TEST: best Transformer config (tuning trial 43), 300 epochs"
python src/deep.py --model transformer --pos rope --d_model 256 --layers 3 --heads 8 --window 32 --dropout 0.301 --lr 0.0025 --wd 0.009 --batch 16 --epochs 300 --patience 40 --no_log --tag long_tr
