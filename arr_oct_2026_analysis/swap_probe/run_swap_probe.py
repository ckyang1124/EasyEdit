"""Runs single FT edits (LMT / PCT) and generates the swap-probe answers.

For each test sample the model is edited on the reliability request with
the original EasyEdit ``apply_ft_to_lalm`` and the original yaml, then the
edited model answers three prompts:

* ``reliability``: the edit prompt itself (sanity / reproduction check).
* ``rel_audio_inter_loc_question``: reliability audio + Inter-Loc question.
* ``inter_loc_audio_rel_question``: Inter-Loc audio + reliability question.

Only post-edit outputs are generated. The loop mirrors the non-IKE branch
of ``LALMEditor.single_edit_dataset``. Model loading mirrors
``LALMEditor.__init__``, which cannot be imported without the full
``easyeditor`` package.

Example:
  python run_swap_probe.py --model Qwen --method PCT --tracks Animal
"""

import argparse
import json
import logging
import os
import time
from typing import Any, Dict, List

import torch

import common
from easyeditor_imports import (DATASET_CLASSES, FTLALMHyperParams,
                                apply_ft_to_lalm, pin_desta_tokenizer)

LOG = logging.getLogger("swap_probe")


def load_model(model: str, cache_dir: str) -> torch.nn.Module:
    """Loads the base model exactly as ``LALMEditor.__init__`` does.

    Args:
      model: Key of ``common.MODELS``.
      cache_dir: Hugging Face cache directory from the yaml.

    Returns:
      The loaded model.
    """
    if model == "Qwen":
        from transformers import Qwen2AudioForConditionalGeneration
        return Qwen2AudioForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-Audio-7B-Instruct", cache_dir=cache_dir,
            device_map="auto", torch_dtype=torch.bfloat16)
    if model == "DeSTA":
        from desta import DeSTA25AudioModel
        return DeSTA25AudioModel.from_pretrained(
            "DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B", cache_dir=cache_dir,
            device_map="auto")
    if model == "AudioFlamingo3":
        from transformers import AudioFlamingo3ForConditionalGeneration
        return AudioFlamingo3ForConditionalGeneration.from_pretrained(
            "nvidia/audio-flamingo-3-hf", cache_dir=cache_dir,
            device_map="auto", torch_dtype=torch.bfloat16)
    raise ValueError(f"Unknown model: {model}")


def build_swap_probe_samples(dataset, track: str) -> List[Dict[str, Any]]:
    """Builds the reliability and the two swap-probe entries per sample.

    Entries are taken from the original dataset object, so audio paths and
    transcriptions are exactly those of the paper's runs. Only the
    question / audio pairing is swapped.

    Args:
      dataset: An instance of an original EasyEdit LALM dataset class.
      track: The track the dataset was built from.

    Returns:
      One dict per sample with keys ``common.GENERATION_KEYS``.
    """
    inter_idx = common.inter_loc_indices(track)
    if len(inter_idx) != len(dataset):
        raise ValueError("Metadata and dataset lengths differ.")
    samples = []
    for item, k in zip(dataset.data, inter_idx):
        rel = item["reliability"]
        inter = item[f"locality_audio_type_{k}"]
        samples.append({
            "reliability": rel,
            common.REL_AUDIO_INTER_LOC_QUESTION: {
                "audio_path": rel["audio_path"],
                "question": inter["question"],
                "answer": rel["answer"],
                "transcription": rel["transcription"],
            },
            common.INTER_LOC_AUDIO_REL_QUESTION: {
                "audio_path": inter["audio_path"],
                "question": rel["question"],
                "answer": rel["answer"],
                "transcription": inter["transcription"],
            },
            "_inter_loc": {"key": f"locality_audio_type_{k}", **inter},
        })
    return samples


def edit_and_generate(model, dataset, hparams,
                      sample: Dict[str, Any]) -> Dict[str, str]:
    """Edits on the reliability request and answers every prompt.

    Mirrors the non-IKE branch of ``LALMEditor.single_edit_dataset``.

    Args:
      model: The base model. It is unchanged on return.
      dataset: The original dataset object (tokenization and generation).
      hparams: ``FTLALMHyperParams`` loaded from the original yaml.
      sample: One entry of ``build_swap_probe_samples``.

    Returns:
      Post-edit responses keyed by ``common.GENERATION_KEYS``.
    """
    tokenized_reliability = dataset.process_and_tokenize_batch(
        [sample], key="reliability")
    edited_model, weights_copy = apply_ft_to_lalm(
        requests=tokenized_reliability,
        hparams=hparams,
        model=model,
        copy=True,
        return_orig_weights=True,
    )

    post_edit = {}
    for key in common.GENERATION_KEYS:
        response = dataset.generate_response(edited_model, sample[key])
        post_edit[key] = (response[0] if isinstance(response, list)
                          else response)

    # Restore the original weights, as in single_edit_dataset.
    for name, param in model.named_parameters():
        if name in weights_copy:
            param.data.copy_(weights_copy[name])
    del weights_copy
    del edited_model
    return post_edit


def run_track(model_name: str, method: str, track: str, model, hparams,
              limit: int) -> None:
    """Runs all edits of one track, resuming from an existing jsonl.

    Args:
      model_name: Key of ``common.MODELS``.
      method: Key of ``common.METHODS``.
      track: One of ``common.TRACKS``.
      model: The loaded base model.
      hparams: ``FTLALMHyperParams`` loaded from the original yaml.
      limit: If positive, only the first ``limit`` samples are run.
    """
    dataset = DATASET_CLASSES[model_name](
        common.meta_path(track), config=hparams, testing=True)
    samples = build_swap_probe_samples(dataset, track)
    if limit > 0:
        samples = samples[:limit]

    out_path = common.raw_path(model_name, method, track)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {r["idx"] for r in common.read_jsonl(out_path)}
    LOG.info("%s/%s/%s: %d done, %d to run -> %s", model_name, method,
             track, len(done), len(samples) - len(done), out_path)

    with open(out_path, "a") as writer:
        for idx, sample in enumerate(samples):
            if idx in done:
                continue
            start = time.time()
            post_edit = edit_and_generate(model, dataset, hparams, sample)
            record = {
                "idx": idx,
                "model": model_name,
                "method": method,
                "track": track,
                "original_answer": sample["reliability"]["original_answer"],
                "edited_answer": sample["reliability"]["answer"],
                **{key: sample[key] for key in common.GENERATION_KEYS},
                "inter_loc": sample["_inter_loc"],
                "post_edit": post_edit,
                "seconds": round(time.time() - start, 2),
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.flush()
            LOG.info("%s/%s/%s[%d] %.1fs %s", model_name, method, track,
                     idx, record["seconds"],
                     json.dumps(post_edit, ensure_ascii=False)[:300])


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True,
                        choices=sorted(common.MODELS))
    parser.add_argument("--method", required=True,
                        choices=sorted(common.METHODS))
    parser.add_argument("--tracks", nargs="+", default=list(common.TRACKS),
                        choices=common.TRACKS)
    parser.add_argument("--limit", type=int, default=0,
                        help="Run only the first N samples per track.")
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    hparams = FTLALMHyperParams.from_hparams(
        common.hparams_path(args.model, args.method))
    LOG.info("Hyperparameters (%s): %s",
             common.hparams_path(args.model, args.method), hparams)
    if args.model == "DeSTA":
        pin_desta_tokenizer(hparams.cache_dir)
    model = load_model(args.model, hparams.cache_dir)
    for track in args.tracks:
        run_track(args.model, args.method, track, model, hparams,
                  args.limit)


if __name__ == "__main__":
    main()
