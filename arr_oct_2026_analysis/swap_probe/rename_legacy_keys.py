"""Renames the legacy swap-probe keys in raw jsonl outputs.

The first Qwen2-Audio and AudioFlamingo3 runs (2026-11-27) wrote the swap
probes under the placeholder keys ``probe_a`` and ``probe_b``. This script
renames them, both at the top level and inside ``post_edit``:

* ``probe_a`` -> ``rel_audio_inter_loc_question``
* ``probe_b`` -> ``inter_loc_audio_rel_question``

Only key names change. Values and record order are kept, and every
renamed file is checked against its original. Files that already use the
new keys are left untouched, so the script is safe to run twice. Do not
run it while ``run_swap_probe.py`` is still appending to a file.

Example:
  python rename_legacy_keys.py
"""

import glob
import json
import os
from typing import Any, Dict

import common

LEGACY_TO_NEW = {
    "probe_a": common.REL_AUDIO_INTER_LOC_QUESTION,
    "probe_b": common.INTER_LOC_AUDIO_REL_QUESTION,
}


def _rename(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Returns a copy of ``mapping`` with legacy keys renamed, order kept.

    Raises:
      ValueError: If a legacy key and its new name are both present.
    """
    for old, new in LEGACY_TO_NEW.items():
        if old in mapping and new in mapping:
            raise ValueError(f"Both {old!r} and {new!r} present.")
    return {LEGACY_TO_NEW.get(k, k): v for k, v in mapping.items()}


def convert_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Renames legacy keys at the top level and inside ``post_edit``."""
    converted = _rename(record)
    converted["post_edit"] = _rename(record["post_edit"])
    return converted


def _check_same_values(old: Dict[str, Any], new: Dict[str, Any]) -> None:
    """Checks that conversion changed key names only.

    Raises:
      ValueError: If any value differs after mapping keys back.
    """
    if convert_record(old) != new:
        raise ValueError("Converted record does not match.")
    for legacy, renamed in LEGACY_TO_NEW.items():
        if old[legacy] != new[renamed] or (
                old["post_edit"][legacy] != new["post_edit"][renamed]):
            raise ValueError(f"Value changed for {legacy!r}.")


def convert_file(path: str) -> int:
    """Converts one jsonl file in place.

    Args:
      path: A raw output jsonl file.

    Returns:
      The number of records renamed (0 if the file was already converted).
    """
    records = common.read_jsonl(path)
    legacy = [r for r in records if any(k in r for k in LEGACY_TO_NEW)]
    if not legacy:
        return 0
    if len(legacy) != len(records):
        raise ValueError(f"{path} mixes legacy and new keys.")

    converted = [convert_record(r) for r in records]
    for old, new in zip(records, converted):
        _check_same_values(old, new)

    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        for record in converted:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if common.read_jsonl(tmp_path) != converted:
        raise ValueError(f"Round trip failed for {tmp_path}.")
    os.replace(tmp_path, path)
    return len(converted)


def main() -> None:
    """Converts every raw output file and prints a summary."""
    paths = sorted(glob.glob(os.path.join(common.RAW_DIR, "*", "*",
                                          "*.jsonl")))
    for path in paths:
        n = convert_file(path)
        status = f"renamed {n} records" if n else "already new keys"
        print(f"{os.path.relpath(path, common.RAW_DIR)}: {status}")


if __name__ == "__main__":
    main()
