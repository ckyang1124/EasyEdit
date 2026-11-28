#!/bin/bash
# Swap-probe inference for DeSTA2.5 (LMT then PCT), about 2 h per method.
# The first run also downloads the missing LLM shards into EasyEdit/.cache.
# Submit from this folder: sbatch run_desta.sbatch
#SBATCH --job-name=swap_probe_desta
#SBATCH --account=mst115094
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --exclude=hgpn05
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --mail-user=b10902133@csie.ntu.edu.tw
#SBATCH --mail-type=END,FAIL

# Record which node and GPU the job got, and stop early if no GPU is visible.
echo "host: $(hostname)  job: $SLURM_JOB_ID"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=$SLURM_JOB_GPUS"
nvidia-smi -L || true
if ! nvidia-smi -L 2>/dev/null | grep -q "^GPU "; then
  echo "No GPU visible to this job; exiting." >&2
  exit 1
fi

cd /work/b10902133/data/lalm-knowledge-editing/EasyEdit/arr_oct_2026_analysis/swap_probe
./run_all.sh DeSTA > logs/run_DeSTA.out 2>&1
