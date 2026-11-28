"""Checks that re-run edits reproduce the paper's post-edit reliability text.

For every finished (model, method, track), the new post-edit reliability
response is compared, by sample index, with the one stored in
``model_outputs/FT/<method_dir>/<model>/single/<track>.json``. Identical
text means the edit (and greedy decoding) was reproduced.

Example:
  python check_reproduction.py
"""

import json
import os

import common


def main() -> None:
    """Prints the exact-match rate per (model, method, track)."""
    print(f"{'model':<15}{'method':<7}{'track':<10}{'n':>5}{'match':>8}")
    for model in common.MODELS:
        for method, method_dir in common.METHODS.items():
            for track in common.TRACKS:
                records = common.read_jsonl(
                    common.raw_path(model, method, track))
                if not records:
                    continue
                orig_path = os.path.join(common.ORIG_OUTPUT_DIR, method_dir,
                                         model, "single", f"{track}.json")
                with open(orig_path, "r") as f:
                    orig = json.load(f)
                mismatches = []
                for r in records:
                    o = orig[r["idx"]]
                    if o["reliability"]["audio_path"] != (
                            r["reliability"]["audio_path"]):
                        raise ValueError(
                            f"Sample order differs at {orig_path}[{r['idx']}]")
                    if (o["post_edit"]["reliability"]
                            != r["post_edit"]["reliability"]):
                        mismatches.append(r["idx"])
                n = len(records)
                rate = 1 - len(mismatches) / n
                print(f"{model:<15}{method:<7}{track:<10}{n:>5}{rate:>8.1%}"
                      + (f"  mismatch idx: {mismatches[:10]}"
                         if mismatches else ""))


if __name__ == "__main__":
    main()
