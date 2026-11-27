#!/bin/bash
# Embeds every test clip with each of the three LALM audio encoders.
set -e
cd "$(dirname "$0")"
PY=/work/b10902133/miniconda3/envs/lalmke-phi4/bin/python
for m in DeSTA2.5 Qwen2-Audio AF3; do
  $PY embed_audio.py "$m"
done
