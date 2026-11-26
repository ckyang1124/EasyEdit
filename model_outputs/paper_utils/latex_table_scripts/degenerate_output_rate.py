"""Rate of empty / degenerate post-edit outputs per method under single editing.

Answers the reviewer question:
    "Can you give the rate of empty or degenerate outputs per method under
     single editing?"

Degeneration is decided by `check_degeneration` from
model_outputs/check_degeneration_sequential.py, the same function used for
sequential editing, so single and sequential numbers are comparable. It flags
an output containing a substring of >= 3 characters repeated >= 3 times in a
row. Empty outputs are counted separately (`check_degeneration` returns False
for them).

Outputs are read the same way as in the sequential script: from the judge's
evaluation records (`model_response` for reliability / generality /
portability, `new_output` for locality), skipping records marked `skipped`.
Every edit has 10 outputs (9 for Gender): Rel. 1, Gen. 3, Audio Loc. 4 (3),
Text Loc. 1, Port. 1. If a file has no evaluation record for a metric (Qwen
UnKE Emotion has only portability judged), the raw `*_pred` / `*_outputs`
fields are used instead.

The "Unedited" column applies the same checks to the `pre_edit` outputs (the
unedited model on the same inputs), taken from the MEND result files.

Usage (from this directory):
    python degenerate_output_rate.py                      # LaTeX table to stdout
    python degenerate_output_rate.py --breakdown          # add per-metric rows
    python degenerate_output_rate.py --csv ../csvs/degenerate_output_rate.csv
    python degenerate_output_rate.py --examples 5         # print flagged outputs
"""

import argparse
import collections
import csv
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.normpath(os.path.join(SCRIPT_DIR, "..", ".."))  # model_outputs/

sys.path.insert(0, DEFAULT_ROOT)
from check_degeneration_sequential import check_degeneration  # noqa: E402

TRACKS = ["Animal", "Emotion", "Gender", "Language"]

# Unedited model: the pre_edit outputs stored in the MEND result files (the
# pre-edit run was done once and merged into every EasyEdit method's files).
BASELINE = "Unedited"
BASELINE_SOURCE = "MEND"

METHODS_ORDER = [
    "FT (LLM)",
    "FT (Audio)",
    "KE",
    "MEND",
    "UnKE",
    "I-IKE",
    "IE-IKE",
    "WISE",
]

MODELS_ORDER = ["DeSTA2.5", "Qwen2-Audio", "Audio Flamingo 3"]

MODEL_LATEX = {
    "DeSTA2.5": r"\textsc{\bfseries DeSTA2.5-Audio}",
    "Qwen2-Audio": r"\textsc{\bfseries Qwen2-Audio}",
    "Audio Flamingo 3": r"\textsc{\bfseries Audio Flamingo 3}",
}

# Directory name of each model inside the EasyEdit-style output folders.
MODEL_DIR = {"DeSTA2.5": "DeSTA", "Qwen2-Audio": "Qwen", "Audio Flamingo 3": "AudioFlamingo3"}

# Lower-case model tag used in UnKE / WISE file names.
MODEL_TAG = {"DeSTA2.5": "desta", "Qwen2-Audio": "qwen", "Audio Flamingo 3": "af3"}

METRIC_KEYS = ["reliability", "generality", "locality_audio", "locality_text", "portability"]


def candidate_paths(method, model, track):
    """Candidate result files (relative to model_outputs/), first match wins."""
    d, tag = MODEL_DIR[model], MODEL_TAG[model]
    easyedit_dir = {
        "FT (LLM)": "FT/last_layer",
        "FT (Audio)": "FT/connector",
        "KE": "EFK",
        "MEND": "MEND",
        "I-IKE": "IKE_wo_examples",
        "IE-IKE": "IKE",
    }
    if method in easyedit_dir:
        return [f"{easyedit_dir[method]}/{d}/single/eval_result_202601/{track}.json"]
    if method == "UnKE":
        return [
            f"UnKE/evaluated_results_{tag}_{track}_all.json",
            f"UnKE/{tag}/evaluated_results_{tag}_unke_{track}.json",
            # Qwen Emotion has no *_all file; this run holds the same raw
            # generations (only portability was judged).
            f"UnKE/evaluated_results_{tag}_unke_{track}_portability.json",
        ]
    if method == "WISE":
        return [
            f"WISE/{tag}/evaluated_results_wise_{track}_all.json",
            f"WISE/evaluated_results_{tag}_wise_{track}_all.json",
            f"WISE/{tag}/evaluated_results_{tag}_wise_{track}.json",
        ]
    raise ValueError(method)


# --------------------------------------------------------------------------- #
# Output extraction
# --------------------------------------------------------------------------- #
def _keys_for(d, metric):
    return [
        k for k in sorted(d)
        if k == metric or k.startswith(metric + "_type_")
        or (metric == "portability" and k.startswith("portability"))
    ]


def _raw_post_outputs(item, metric):
    """Raw post-edit generations for one metric, or None if not stored."""
    post = item.get("post_edit")
    if isinstance(post, dict):  # EasyEdit runs: FT / KE / MEND / IKE
        keys = _keys_for(post, metric)
        if keys:
            return [post[k] for k in keys]
    # UnKE / WISE runs
    if metric == "reliability" and "reliability_pred" in item:
        return [item["reliability_pred"]]
    if metric == "portability" and "portability_pred" in item:
        return [item["portability_pred"]]
    if metric == "generality" and isinstance(item.get("generality_preds"), list):
        return [g.get("pred") for g in item["generality_preds"]]
    if metric.startswith("locality") and isinstance(item.get(f"{metric}_outputs"), list):
        return [g.get("new_output") for g in item[f"{metric}_outputs"]]
    return None


def extract_outputs(item, use_pre_edit=False):
    """Return {metric: [output strings]} for one edit.

    Post-edit: taken from the evaluation records, as in the sequential script
    (skipped records dropped); raw fields only when a metric has no records.
    Pre-edit: the raw `pre_edit` generations.
    """
    if use_pre_edit:
        pre = item.get("pre_edit")
        if not isinstance(pre, dict):
            return {}
        return {m: [pre[k] for k in _keys_for(pre, m)] for m in METRIC_KEYS}

    out = {}
    for m in METRIC_KEYS:
        ev = item.get(f"{m}_evaluation")
        if isinstance(ev, dict) and ev.get("evaluations"):
            field = "new_output" if m.startswith("locality") else "model_response"
            out[m] = [e.get(field, "") for e in ev["evaluations"] if not e.get("skipped")]
        else:
            raw = _raw_post_outputs(item, m)
            if raw is not None:
                out[m] = raw
    return out


def is_empty(text):
    return not isinstance(text, str) or text.strip() == ""


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def new_counter():
    return {"total": 0, "empty": 0, "degenerate": 0}


def collect(root, n_examples):
    # stats[model][method][metric or "ALL"] -> counter
    stats = {}
    missing = []
    examples = collections.defaultdict(list)
    for model in MODELS_ORDER:
        stats[model] = {}
        for method in [BASELINE] + METHODS_ORDER:
            src = BASELINE_SOURCE if method == BASELINE else method
            per = collections.defaultdict(new_counter)
            found_tracks = 0
            for track in TRACKS:
                path = next(
                    (p for p in candidate_paths(src, model, track) if os.path.isfile(os.path.join(root, p))),
                    None,
                )
                if path is None:
                    missing.append(f"{model} / {method} / {track}")
                    continue
                found_tracks += 1
                with open(os.path.join(root, path), encoding="utf-8") as f:
                    data = json.load(f)
                results = data["results"] if isinstance(data, dict) else data
                for item in results:
                    for metric, outs in extract_outputs(item, method == BASELINE).items():
                        for o in outs:
                            empty = is_empty(o)
                            degen = check_degeneration(o)
                            for key in (metric, "ALL"):
                                per[key]["total"] += 1
                                per[key]["empty"] += empty
                                per[key]["degenerate"] += degen
                            if degen and len(examples[(model, method)]) < n_examples:
                                examples[(model, method)].append((track, metric, o))
            stats[model][method] = dict(per) if found_tracks == len(TRACKS) else None
            if 0 < found_tracks < len(TRACKS):
                print(f"[warn] {model} / {method}: only {found_tracks}/4 tracks found; "
                      "reported as '-'", file=sys.stderr)
    return stats, missing, examples


def pct(counter, field):
    if not counter or counter["total"] == 0:
        return None
    if field == "either":  # empty and degenerate are disjoint
        return 100.0 * (counter["empty"] + counter["degenerate"]) / counter["total"]
    return 100.0 * counter[field] / counter["total"]


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
ROWS = [
    ("Empty (\\%)", "empty", "ALL"),
    ("Degenerate (\\%)", "degenerate", "ALL"),
]

METRIC_LABELS = {
    "reliability": "Rel.",
    "generality": "Gen.",
    "locality_audio": "Audio Loc.",
    "locality_text": "Text Loc.",
    "portability": "Port.",
}


def fmt(v, row_vals):
    """Highlight the highest rate among editing methods in bold."""
    if v is None:
        return "-"
    s = f"{v:.2f}"
    valid = [x for x in row_vals if x is not None]
    if valid and v == max(valid) and v > 0:
        return f"\\textbf{{{s}}}"
    return s


def print_latex(stats, breakdown):
    ncol = len(METHODS_ORDER) + 2
    print(r"\begin{table*}[ht]")
    print(r"\centering")
    print(
        r"\caption{Rate (\%) of empty and degenerate post-edit outputs under single editing, "
        r"over all reliability, generality, locality and portability generations. "
        r"An output is \emph{degenerate} if it contains a substring of at least three characters "
        r"repeated at least three times in a row (the same criterion as for sequential editing). "
        r"\emph{Unedited} is the same model before editing, on the same inputs. "
        r"The highest rate among editing methods is in \textbf{bold}.}"
    )
    print(r"\label{tab:degenerate_rate_single}")
    print(r"\begin{tabular}{lc|" + "c" * len(METHODS_ORDER) + "}")
    print(r"\toprule")
    print(r"\textbf{Rate} & " + " & ".join(rf"\textbf{{{m}}}" for m in [BASELINE] + METHODS_ORDER) + r" \\")
    print(r"\midrule")

    rows = list(ROWS)
    if breakdown:
        rows += [(f"\\quad Degen.\\ -- {METRIC_LABELS[m]}", "degenerate", m) for m in METRIC_KEYS]

    for i, model in enumerate(MODELS_ORDER):
        print("")
        print(rf"\multicolumn{{{ncol}}}{{@{{}}l}}{{{MODEL_LATEX[model]}}} \\")
        for label, field, key in rows:
            def rate(m):
                return pct(stats[model][m].get(key), field) if stats[model][m] else None

            vals = [rate(m) for m in METHODS_ORDER]
            base = rate(BASELINE)
            cells = [label, "-" if base is None else f"{base:.2f}"] + [fmt(v, vals) for v in vals]
            print(" & ".join(cells) + r" \\")
        print(r"\midrule" if i < len(MODELS_ORDER) - 1 else r"\bottomrule")
    print("")
    print(r"\end{tabular}")
    print(r"\end{table*}")


def write_csv(stats, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Method", "Metric", "Total", "Empty", "Degenerate",
                    "Empty (%)", "Degenerate (%)", "Empty or degenerate (%)"])
        for model in MODELS_ORDER:
            for method in [BASELINE] + METHODS_ORDER:
                per = stats[model][method]
                if not per:
                    w.writerow([model, method, "ALL"] + [""] * 6)
                    continue
                for key in ["ALL"] + METRIC_KEYS:
                    c = per.get(key)
                    if not c:
                        continue
                    w.writerow([
                        model, method, key, c["total"], c["empty"], c["degenerate"],
                        f"{pct(c, 'empty'):.2f}", f"{pct(c, 'degenerate'):.2f}",
                        f"{pct(c, 'either'):.2f}",
                    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="model_outputs/ directory")
    ap.add_argument("--csv", help="also write per-model/method/metric counts to this CSV")
    ap.add_argument("--breakdown", action="store_true", help="add per-metric degenerate rows")
    ap.add_argument("--examples", type=int, default=0, help="print up to N degenerate outputs per method (stderr)")
    args = ap.parse_args()

    stats, missing, examples = collect(args.root, args.examples)

    if missing:
        print("[warn] result files not found (shown as '-'):", file=sys.stderr)
        for m in missing:
            print("   ", m, file=sys.stderr)

    if args.examples:
        for (model, method), exs in examples.items():
            print(f"\n=== {model} / {method}", file=sys.stderr)
            for track, metric, o in exs:
                print(f"  {track}/{metric}: {repr(o)[:200]}", file=sys.stderr)

    print_latex(stats, args.breakdown)
    if args.csv:
        write_csv(stats, args.csv)
        print(f"[info] wrote {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
