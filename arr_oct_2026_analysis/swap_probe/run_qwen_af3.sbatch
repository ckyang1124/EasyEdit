#!/bin/bash
# Swap-probe inference for Qwen2-Audio and AudioFlamingo3 on one H100.
# The two models run in parallel (about 69 GB together, about 1 h total).
# Submit from this folder: sbatch run_qwen_af3.sbatch
#SBATCH --job-name=swap_probe_qwen_af3
#SBATCH --account=mst115094
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --mail-user=b10902133@csie.ntu.edu.tw
#SBATCH --mail-type=END,FAIL

cd /work/b10902133/data/lalm-knowledge-editing/EasyEdit/arr_oct_2026_analysis/swap_probe
./run_all.sh Qwen > logs/run_Qwen.out 2>&1 &
qwen_pid=$!
./run_all.sh AudioFlamingo3 > logs/run_AF3.out 2>&1 &
af3_pid=$!

status=0
wait "$qwen_pid" || status=1
wait "$af3_pid" || status=1
exit "$status"
