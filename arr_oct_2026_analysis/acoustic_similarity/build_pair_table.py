"""Flattens existing single-edit results into one row per probe.

No editing is re-run. This reads the eval_result_202601 judge files, which
are the files behind paper_utils/csvs/audio_loc_entanglement.csv. Each row is
one (model, method, attribute, edit item) and records:
  * src: the concept of the edited audio (e.g. frog),
  * tgt: the counterfactual edit target (e.g. dog),
  * probe: the concept of the Intra-Loc probe audio (e.g. cow),
  * entangled: the paper's flag. It is set when the Intra-Loc probe is judged
    inconsistent and the post-edit probe output equals the post-edit
    reliability output (i.e. the model answered the probe with the edit target).

Gender is skipped because it has no Intra-Loc probe.

Usage:
  python build_pair_table.py
"""

import json
import os
import re

import pandas as pd

ROOT = "/work/b10902133/data/lalm-knowledge-editing"
RESULTS_DIR = f"{ROOT}/EasyEdit/model_outputs"
META_DIR = f"{ROOT}/dataset/metadata/test"
OUT_PATH = "outputs/pair_table.csv"
METHODS = {
    "FT/last_layer": "LMT",
    "FT/connector": "PCT",
}
MODELS = {"DeSTA": "DeSTA2.5", "Qwen": "Qwen2-Audio", "AudioFlamingo3": "AF3"}
ATTRS = ("Animal", "Emotion", "Language")
NUM_ITEMS = 300
INTRA_LOC_INDEX = 1  # locality_audio_type_1 is the Intra-Loc probe.


def strip_option_label(answer: str) -> str:
    """Removes a leading option tag such as "(b) " from an answer string."""
    return re.sub(r"^\([a-z]\)\s*", "", answer).strip()


def _check(condition: bool, message: str) -> None:
    """Raises ValueError with message if condition is false."""
    if not condition:
        raise ValueError(message)


def build_rows(attr: str, model_dir: str, method_dir: str) -> list[dict]:
    """Builds probe-level rows for one attribute, model and method.

    Args:
      attr: Attribute name, e.g. "Animal".
      model_dir: Model directory name under model_outputs/<method>/.
      method_dir: Method directory name under model_outputs/.

    Returns:
      A list of row dicts, one per edit item.

    Raises:
      ValueError: If the results and metadata are misaligned.
    """
    with open(f"{META_DIR}/{attr}.json") as f:
        meta = json.load(f)
    result_path = (
        f"{RESULTS_DIR}/{method_dir}/{model_dir}/single/eval_result_202601/"
        f"{attr}.json"
    )
    with open(result_path) as f:
        results = json.load(f)["results"]
    _check(len(results) == len(meta) == NUM_ITEMS,
           f"Expected {NUM_ITEMS} items in {result_path}")

    rows = []
    for idx, (record, result) in enumerate(zip(meta, results)):
        probe_meta = record["locality"]["audio"][INTRA_LOC_INDEX]
        probe_key = f"locality_audio_type_{INTRA_LOC_INDEX}"
        edit_path = result["reliability"]["audio_path"]
        probe_path = result[probe_key]["audio_path"]
        _check(os.path.basename(edit_path) == record["file"],
               f"Edit clip mismatch at item {idx} of {result_path}")
        _check(os.path.basename(probe_path) == probe_meta["file"],
               f"Probe clip mismatch at item {idx} of {result_path}")
        _check(probe_meta["track"] == attr,
               f"Intra-Loc probe is not {attr} at item {idx}")

        judge = result["locality_audio_evaluation"]["evaluations"]
        consistent = bool(judge[INTRA_LOC_INDEX]["consistent"])
        post_reliability = result["post_edit"]["reliability"].strip()
        post_probe = result["post_edit"][probe_key].strip()
        tgt = strip_option_label(record["edited_answer"])
        says_tgt = re.search(
            rf"\b{re.escape(tgt.lower())}\b", post_probe.lower()
        )
        rows.append({
            "model": MODELS[model_dir],
            "method": METHODS[method_dir],
            "attr": attr,
            "idx": idx,
            "src": strip_option_label(record["original_answer"]),
            "tgt": tgt,
            "probe": strip_option_label(probe_meta["answer"]),
            "edit_path": edit_path,
            "probe_path": probe_path,
            "consistent": consistent,
            "entangled": not consistent and post_probe == post_reliability,
            "says_tgt": says_tgt is not None,
            "post_probe": post_probe[:200],
            "post_reliability": post_reliability[:200],
        })
    return rows


def main() -> None:
    rows = []
    for attr in ATTRS:
        for model_dir in MODELS:
            for method_dir in METHODS:
                rows.extend(build_rows(attr, model_dir, method_dir))
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"Wrote {table.shape} to {OUT_PATH}")
    print("Fraction probe == src:", (table.probe == table.src).mean())
    print("Fraction probe == tgt:", (table.probe == table.tgt).mean())

    # Sanity check against the paper: entangled / Intra-Loc failures (%).
    failures = table.assign(failed=~table.consistent)
    grouped = failures.groupby(["model", "method"])[["entangled", "failed"]]
    sums = grouped.sum()
    paper_rate = 100 * sums.entangled / sums.failed.clip(lower=1)
    print(paper_rate.unstack().round(2))


if __name__ == "__main__":
    main()
