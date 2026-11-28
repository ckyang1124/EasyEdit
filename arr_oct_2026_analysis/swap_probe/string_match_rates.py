"""Rates of answering the edited reliability answer, by string matching.

For each (model, method, track) and each generated prompt, two rates of
answering ``edited_answer`` are reported:

* ``exact``: the response, lower-cased and stripped of surrounding
  whitespace and punctuation, equals the target.
* ``word``: the target occurs in the response as a whole word
  (case-insensitive), so "male" does not match "female".

``word`` over-counts responses that mention the target without choosing it,
and both miss derived forms (e.g. "anger" for "angry"). Use an LLM judge for
final numbers. Files still being written are read up to the last complete
line. Legacy ``probe_a`` / ``probe_b`` keys are accepted.

Example:
  python string_match_rates.py
"""

import json
import os
import re
import string
from typing import Any, Dict, List

import common

LEGACY_TO_NEW = {
    "probe_a": common.REL_AUDIO_INTER_LOC_QUESTION,
    "probe_b": common.INTER_LOC_AUDIO_REL_QUESTION,
}
SHORT_NAMES = {
    "reliability": "rel",
    common.REL_AUDIO_INTER_LOC_QUESTION: "relAudio+interQ",
    common.INTER_LOC_AUDIO_REL_QUESTION: "interAudio+relQ",
}


def read_complete_records(path: str) -> List[Dict[str, Any]]:
    """Reads a jsonl file, skipping a trailing partially written line."""
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r") as f:
        lines = f.read().split("\n")
    for line in lines:
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if line is not lines[-1]:
                raise
    return records


def post_edit_responses(record: Dict[str, Any]) -> Dict[str, str]:
    """Returns post-edit responses keyed by ``common.GENERATION_KEYS``."""
    return {LEGACY_TO_NEW.get(k, k): v
            for k, v in record["post_edit"].items()}


def is_exact(response: str, target: str) -> bool:
    """Whether the normalized response equals the target."""
    strip_chars = string.whitespace + string.punctuation
    return response.strip(strip_chars).lower() == target.strip().lower()


def has_word(response: str, target: str) -> bool:
    """Whether the target appears in the response as a whole word."""
    pattern = r"(?<![A-Za-z])" + re.escape(target.strip()) + r"(?![A-Za-z])"
    return re.search(pattern, response, flags=re.IGNORECASE) is not None


def main() -> None:
    """Prints per-track and pooled rates for every finished cell."""
    header = f"{'model':<15}{'method':<7}{'track':<10}{'n':>5}"
    for key in common.GENERATION_KEYS:
        name = SHORT_NAMES[key]
        header += f"{name + ' exact':>22}{name + ' word':>21}"
    print(header)

    for model in common.MODELS:
        for method in common.METHODS:
            pooled = []
            for track in list(common.TRACKS) + ["ALL"]:
                if track == "ALL":
                    records = pooled
                else:
                    records = read_complete_records(
                        common.raw_path(model, method, track))
                    pooled.extend(records)
                if not records:
                    continue
                row = f"{model:<15}{method:<7}{track:<10}{len(records):>5}"
                for key in common.GENERATION_KEYS:
                    exact = word = 0
                    for r in records:
                        response = post_edit_responses(r)[key]
                        exact += is_exact(response, r["edited_answer"])
                        word += has_word(response, r["edited_answer"])
                    row += (f"{exact / len(records):>22.1%}"
                            f"{word / len(records):>21.1%}")
                print(row)


if __name__ == "__main__":
    main()
