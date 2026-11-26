"""Single-editing portability with and without the traditional-clothing questions.

Answers the reviewer concern that the Gender portability questions about
traditional clothing (category "cloth" in classified_gender_questions.json)
may raise ethical issues: for every model and method, it reports the overall
portability score and the score after all "cloth" samples are removed.

Scores are computed from the raw judge results in this folder (same files as
paper_utils/latex_table_scripts/degenerate_output_rate.py, i.e.
eval_result_202601 for EasyEdit methods), with the same correctness rule as
calculate_acc_single.py: skipped items are excluded and the score is pooled
over the four tracks (correct / total).

Every original score is checked against the Port column of the paper's main
table (paper_utils/csvs/single_editing_all.csv). A method whose raw files do
not reproduce the paper's number is printed as "--" (and listed on stderr),
because its score without cloth would then come from a different run.

Output is tab-separated, one block per model:
    DeSTA   LMT   KE   ...
    原本的 Portability 分數   ...
    拿掉傳統服飾的 sample 後的 Portability 分數   ...

Usage (from this directory):
    python portability_wo_cloth.py                      # all three models
    python portability_wo_cloth.py --models DeSTA AF    # only these models
    python portability_wo_cloth.py --counts             # also print correct/total to stderr
    python portability_wo_cloth.py --allow-mismatch     # print unverified methods anyway
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))  # model_outputs/
TABLE_SCRIPTS = os.path.join(ROOT, "paper_utils", "latex_table_scripts")
sys.path.insert(0, ROOT)
sys.path.insert(0, TABLE_SCRIPTS)

import analyze_portability_single as aps  # noqa: E402
from calculate_acc_single import portability_is_correct  # noqa: E402
from degenerate_output_rate import TRACKS, candidate_paths  # noqa: E402
from single_main_merged_arr import GROUPS, load_data  # noqa: E402

CLASSIFICATION_DIR = os.path.normpath(
    os.path.join(
        ROOT, "..", "..", "our_knowledge_editing", "portability", "audio", "classified_question"
    )
)
PAPER_CSV = os.path.join(ROOT, "paper_utils", "csvs", "single_editing_all.csv")
EXCLUDED_TRACK = "Gender"
EXCLUDED_TYPE = "cloth"

# Table method name -> name used in degenerate_output_rate.candidate_paths
METHOD_KEY = {"LMT": "FT (LLM)", "PCT": "FT (Audio)"}
METHODS = [m for _, ms in GROUPS for m in ms]

# Display name (used on the command line and in the output) -> CSV model key
MODELS = {
    "DeSTA": "DeSTA2.5",
    "Qwen": "Qwen2-Audio",
    "AF": "Audio Flamingo 3",
}

ROW_ALL = "原本的 Portability 分數"
ROW_WO = "拿掉傳統服飾的 sample 後的 Portability 分數"

# Qwen + UnKE keeps the portability judgments of some tracks in separate files.
EXTRA_PATHS = {
    ("UnKE", "Qwen2-Audio"): [
        "UnKE/evaluated_results_qwen_unke_{track}_all_portability.json",
        "UnKE/evaluated_results_qwen_{track}_portability.json",
    ],
}


def load_items(method, model, track):
    """Results of the first candidate file that holds portability judgments."""
    rels = candidate_paths(METHOD_KEY.get(method, method), model, track)
    rels += [r.format(track=track) for r in EXTRA_PATHS.get((method, model), [])]
    for rel in rels:
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            items = json.load(f)["results"]
        if all("portability_evaluation" in it for it in items):
            return items
    raise FileNotFoundError(f"No judged portability results for {method} / {model} / {track}")


def question_of(item):
    if "portability_question" in item:
        return item["portability_question"]
    return item["portability_audio"]["question"]


def score(method, model, classifier):
    """{'all': [correct, total], 'wo': [correct, total]} pooled over tracks."""
    res = {"all": [0, 0], "wo": [0, 0]}
    for track in TRACKS:
        items = load_items(method, model, track)
        if len(items) != 300:
            raise ValueError(f"{method}/{model}/{track}: {len(items)} items, expected 300")
        for item in items:
            ok = portability_is_correct(item["portability_evaluation"], track)
            if ok is None:  # skipped by the judge, as in calculate_acc_single.py
                continue
            is_cloth = (
                track == EXCLUDED_TRACK
                and classifier.get_question_type(question_of(item)) == EXCLUDED_TYPE
            )
            keys = ["all"] if is_cloth else ["all", "wo"]
            for k in keys:
                res[k][0] += int(ok)
                res[k][1] += 1
    return res


def pct(c, n):
    return 100.0 * c / n if n else float("nan")


def main(args):
    aps.track = EXCLUDED_TRACK.lower()  # get_question_type reads this filter
    classifier = aps.PortabilityClassification(CLASSIFICATION_DIR)
    paper = load_data(PAPER_CSV)

    for b_idx, disp in enumerate(args.models):
        model = MODELS[disp]
        row_all, row_wo = [], []
        for method in METHODS:
            r = score(method, model, classifier)
            all_score, wo_score = pct(*r["all"]), pct(*r["wo"])
            ref = paper.get(model, {}).get(method, {}).get("Port")
            verified = ref is not None and abs(round(all_score, 2) - ref) <= 0.005
            if not verified:
                print(
                    f"WARNING: {disp} / {method}: raw files give Port {all_score:.2f}, "
                    f"paper table has {ref}; not verified",
                    file=sys.stderr,
                )
            if args.counts:
                print(
                    f"{disp:6s} {method:7s} all {r['all'][0]:4d}/{r['all'][1]:4d} = {all_score:6.2f}"
                    f"   w/o cloth {r['wo'][0]:4d}/{r['wo'][1]:4d} = {wo_score:6.2f}",
                    file=sys.stderr,
                )
            if verified or args.allow_mismatch:
                row_all.append(f"{all_score:.2f}")
                row_wo.append(f"{wo_score:.2f}")
            else:
                row_all.append("--")
                row_wo.append("--")

        if b_idx > 0:
            print()
        print("\t".join([disp] + METHODS))
        print("\t".join([ROW_ALL] + row_all))
        print("\t".join([ROW_WO] + row_wo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS),
        default=list(MODELS),
        help="models to report, in this order (default: DeSTA Qwen AF)",
    )
    parser.add_argument("--counts", action="store_true", help="print correct/total to stderr")
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="print scores whose original value does not match the paper table",
    )
    main(parser.parse_args())
