#!/bin/bash
# Runs LMT and PCT swap-probe inference for the given models (default: all).
# DeSTA and Qwen use lalmke-mend (transformers 4.46), AF3 uses lalmke-phi4,
# matching the environments of the paper's original FT runs. Re-running
# resumes from the existing jsonl files.
#
# Usage: ./run_all.sh [DeSTA] [Qwen] [AudioFlamingo3]
set -e
cd "$(dirname "$0")"

ENVS=/work/b10902133/miniconda3/envs
export HF_HOME=/work/b10902133/data/lalm-knowledge-editing/EasyEdit/.cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

models=("$@")
if [ ${#models[@]} -eq 0 ]; then
  models=(DeSTA Qwen AudioFlamingo3)
fi

for model in "${models[@]}"; do
  if [ "$model" = "AudioFlamingo3" ]; then
    py=$ENVS/lalmke-phi4/bin/python
  else
    py=$ENVS/lalmke-mend/bin/python
  fi
  for method in LMT PCT; do
    echo "[$(date '+%F %T')] $model $method"
    $py -u run_swap_probe.py --model "$model" --method "$method" \
      > "logs/${model}_${method}.log" 2>&1
  done
done
echo "[$(date '+%F %T')] done"
