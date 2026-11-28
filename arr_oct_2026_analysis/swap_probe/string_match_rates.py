"""Rates of the swap probes repeating the post-edit reliability output.

For each (model, method, track) and each swap probe, reports the rate at
which the probe's post-edit response equals the post-edit reliability
response, after lower-casing and stripping surrounding whitespace and
punctuation from both. Files still being written are read up to the last
complete line.

Example:
  python string_match_rates.py                 # pooled (ALL) rows only
  python string_match_rates.py --print_detail  # also per-track rows
"""

import argparse
import json
import os
import string
from typing import Any, Dict, List

import common

SWAP_PROBE_KEYS = (
    common.REL_AUDIO_INTER_LOC_QUESTION,
    common.INTER_LOC_AUDIO_REL_QUESTION,
)
SHORT_NAMES = {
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


def normalize(text: str) -> str:
    """Lower-cases text and strips surrounding whitespace and punctuation."""
    return text.strip(string.whitespace + string.punctuation).lower()


def main() -> None:
    """Prints pooled, and optionally per-track, exact-match rates."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--print_detail",
        action="store_true",
        help="Also print per-track rows.",
    )
    args = parser.parse_args()

    header = f"{'model':<15}{'method':<7}{'track':<10}{'n':>5}"
    for key in SWAP_PROBE_KEYS:
        header += f"{SHORT_NAMES[key]:>18}"
    print(header)

    for model in common.MODELS:
        for method in common.METHODS:
            pooled = []
            for track in list(common.TRACKS) + ["ALL"]:
                if track == "ALL":
                    records = pooled
                else:
                    records = read_complete_records(
                        common.raw_path(model, method, track)
                    )
                    pooled.extend(records)
                if not records or (track != "ALL" and not args.print_detail):
                    continue
                row = f"{model:<15}{method:<7}{track:<10}{len(records):>5}"
                for key in SWAP_PROBE_KEYS:
                    exact = sum(
                        normalize(r["post_edit"][key])
                        == normalize(r["post_edit"]["reliability"])
                        for r in records
                    )
                    row += f"{exact / len(records):>18.1%}"
                print(row)


if __name__ == "__main__":
    main()
