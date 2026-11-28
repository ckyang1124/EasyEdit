"""Shared paths and constants for the swap-probe experiment.

Two swap probes are built for every single-edit test sample:

* ``rel_audio_inter_loc_question``: the reliability audio paired with the
  Inter-Loc question.
* ``inter_loc_audio_rel_question``: the Inter-Loc audio paired with the
  reliability question.

Both are later scored by whether the edited model answers with the edited
reliability answer.
"""

import json
import os
from typing import Any, Dict, List

ROOT = "/work/b10902133/data/lalm-knowledge-editing"
EASYEDIT_DIR = f"{ROOT}/EasyEdit"
HPARAMS_DIR = f"{EASYEDIT_DIR}/hparams/FT"
TEST_META_DIR = f"{ROOT}/dataset/metadata/test"
ORIG_OUTPUT_DIR = f"{EASYEDIT_DIR}/model_outputs/FT"
HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(HERE, "outputs", "raw")

TRACKS = ("Animal", "Emotion", "Language", "Gender")

# Model directory name (as in model_outputs/FT/<method>/<model>) -> yaml stem.
MODELS = {
    "DeSTA": "desta25-audio",
    "Qwen": "qwen2-audio",
    "AudioFlamingo3": "audio-flamingo-3",
}

# Paper name -> yaml suffix, which is also the model_outputs/FT/<dir> name.
METHODS = {
    "LMT": "last_layer",
    "PCT": "connector",
}

REL_AUDIO_INTER_LOC_QUESTION = "rel_audio_inter_loc_question"
INTER_LOC_AUDIO_REL_QUESTION = "inter_loc_audio_rel_question"

# Prompts the edited model answers for every sample, in generation order.
GENERATION_KEYS = (
    "reliability",
    REL_AUDIO_INTER_LOC_QUESTION,
    INTER_LOC_AUDIO_REL_QUESTION,
)


def hparams_path(model: str, method: str) -> str:
    """Returns the original EasyEdit FT yaml for a model and method.

    Args:
      model: Key of ``MODELS``.
      method: Key of ``METHODS``.

    Returns:
      Absolute path of the yaml file used for the paper's FT runs.
    """
    return os.path.join(HPARAMS_DIR,
                        f"{MODELS[model]}_{METHODS[method]}.yaml")


def meta_path(track: str) -> str:
    """Returns the test metadata file used by the paper's FT runs."""
    return os.path.join(TEST_META_DIR,
                        f"{track}_transcriptions_no_label.json")


def inter_loc_indices(track: str) -> List[int]:
    """Finds which ``locality_audio_type_<k>`` is the Inter-Loc probe.

    The Inter-Loc probe is the audio-locality entry from another
    (non-DynamicSuperb) track.

    Args:
      track: One of ``TRACKS``.

    Returns:
      For every test sample, in file order, the index ``k``.

    Raises:
      ValueError: If a sample does not have exactly one Inter-Loc probe.
    """
    with open(meta_path(track), "r") as f:
        data = json.load(f)
    indices = []
    for idx, point in enumerate(data):
        hits = [
            k for k, loc in enumerate(point["locality"]["audio"])
            if loc.get("track", track) != track
            and not loc.get("track", "").startswith("DynamicSuperb")
        ]
        if len(hits) != 1:
            raise ValueError(
                f"{track}[{idx}] has {len(hits)} Inter-Loc probes.")
        indices.append(hits[0])
    return indices


def raw_path(model: str, method: str, track: str) -> str:
    """Returns the jsonl path for raw post-edit generations."""
    return os.path.join(RAW_DIR, model, method, f"{track}.jsonl")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Reads a jsonl file, returning an empty list if it does not exist."""
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]
