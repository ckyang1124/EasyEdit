import argparse
import csv
import os

import numpy as np

METHODS = [
    "LMT",  # "FT (LLM)",
    "KE",
    "MEND",
    "UnKE",
    "WISE",
    "I-IKE",
    "IE-IKE",
    "PCT",  # "FT (Audio)",
]

TARGET_MODELS = ["DeSTA2.5", "Qwen2-Audio", "Audio Flamingo 3"]
MODEL_DISPLAY = {
    "DeSTA2.5": "DeSTA",
    "Qwen2-Audio": "Qwen",
    "Audio Flamingo 3": "AF",
}

GEN_TYPE_COLS = [5, 6, 7]
LOC_TYPE_COLS = [9, 10, 11, 12]
ROW_SPECS = [
    ("T-Gen.", "gen", 0),
    ("A-Gen.", "gen", 1),
    ("TA-Gen.", "gen", 2),
    ("Inter-Loc.", "loc", 0),
    ("Intra-Loc.", "loc", 1),
    ("Tgt-Loc.", "loc", 2),
    ("Cap-Loc", "loc", 3),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a Generality/Locality breakdown LaTeX table with per-method "
            "minimum cells highlighted."
        )
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__), "../csvs/single_editing_all.csv"
        ),
        help="Path to single_editing_all.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional output .tex file path. If empty, print to stdout.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=TARGET_MODELS + ["all"],
        help="Use one model or all models as table sections.",
    )
    parser.add_argument(
        "--caption",
        type=str,
        default=(
            "Breakdown of generality and audio locality evaluations across methods and models (\\%). The minimum (most challenging) scores within generality and audio locality types for each model-method pair are highlighted."
        ),
        help="LaTeX table caption.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="tab:gen_loc_breakdown_transpose",
        help="LaTeX label for the table.",
    )
    parser.add_argument(
        "--model_as_row",
        action="store_true",
        help=(
            "Render model name as a standalone row block instead of occupying a "
            "dedicated Model column."
        ),
    )
    return parser.parse_args()


def parse_float(value):
    text = str(value).strip()
    if not text or text.upper() == "N/A":
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def read_table(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    data = {
        model: {
            method: {"gen": [np.nan] * 3, "loc": [np.nan] * 4} for method in METHODS
        }
        for model in TARGET_MODELS
    }

    current_model = None

    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    for row in rows[2:]:
        if not row or len(row) < 13:
            continue

        model_name = row[0].strip()
        if model_name:
            current_model = model_name

        if current_model not in TARGET_MODELS:
            continue

        method_name = row[1].strip()
        if method_name == "FT (LLM)":
            method_name = "LMT"
        elif method_name == "FT (Audio)":
            method_name = "PCT"
        attr = row[2].strip()

        if attr != "ALL" or method_name not in METHODS:
            continue

        for i, col_idx in enumerate(GEN_TYPE_COLS):
            if col_idx < len(row):
                data[current_model][method_name]["gen"][i] = parse_float(row[col_idx])

        for i, col_idx in enumerate(LOC_TYPE_COLS):
            if col_idx < len(row):
                data[current_model][method_name]["loc"][i] = parse_float(row[col_idx])

    return data


def compute_min_mask(values):
    arr = np.asarray(values, dtype=float)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return [False] * len(values)

    min_val = float(np.min(arr[valid]))
    max_val = float(np.max(arr[valid]))
    if np.isclose(min_val, max_val, atol=1e-9, rtol=1e-9):
        return [False] * len(values)

    mask = np.isfinite(arr) & np.isclose(arr, min_val, atol=1e-9, rtol=1e-9)
    return mask.tolist()


def build_min_masks(data, models_to_use):
    masks = {}
    for model in models_to_use:
        masks[model] = {}
        for method in METHODS:
            gen_values = [
                data[model][method][source][metric_idx]
                for _, source, metric_idx in ROW_SPECS[:3]
            ]
            loc_values = [
                data[model][method][source][metric_idx]
                for _, source, metric_idx in ROW_SPECS[3:]
            ]
            masks[model][method] = {
                "gen": compute_min_mask(gen_values),
                "loc": compute_min_mask(loc_values),
            }
    return masks


def format_method_header(method):
    return rf"\textbf{{{method}}}"


def format_value(value):
    if not np.isfinite(value):
        return "--"
    return f"{value:.2f}"


def format_cell(value, highlight):
    text = format_value(value)
    if text == "--":
        return text
    if highlight:
        return rf"\cellcolor{{red!15}} {text}"
    return text


def build_latex_table(data, masks, models_to_use, caption, label, model_as_row=False):
    if len(models_to_use) == 1:
        col_def = "lcccccccc"
    else:
        col_def = "l|" + "|".join(["cccccccc"] * len(models_to_use))

    method_headers = " & ".join(format_method_header(method) for method in METHODS)
    model_headers = " & ".join(
        rf"\multicolumn{{8}}{{c}}{{\textbf{{{MODEL_DISPLAY.get(model, model)}}}}}"
        for model in models_to_use
    )
    method_groups = " & ".join(method_headers for _ in models_to_use)

    lines = []
    lines.append(
        "% Requires: \\usepackage{booktabs,multirow} and \\usepackage[table]{xcolor}"
    )
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(rf"\begin{{tabular}}{{{col_def}}}")
    lines.append(r"\toprule")
    lines.append(rf"\multirow{{2}}{{*}}{{\textbf{{Metric}}}} & {model_headers} \\")
    lines.append(rf" & {method_groups} \\")
    lines.append(r"\midrule")

    for row_idx, (row_label, source, metric_idx) in enumerate(ROW_SPECS):
        row_cells = [rf"\textbf{{{row_label}}}"]

        for model in models_to_use:
            for method in METHODS:
                value = data[model][method][source][metric_idx]
                if row_idx < 3:
                    highlight = masks[model][method]["gen"][row_idx]
                else:
                    highlight = masks[model][method]["loc"][row_idx - 3]
                row_cells.append(format_cell(value, highlight))

        lines.append(" & ".join(row_cells) + r" \\")

        if row_idx == 2:
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


def main():
    args = parse_args()
    data = read_table(args.csv_path)
    models_to_use = TARGET_MODELS if args.model == "all" else [args.model]
    masks = build_min_masks(data, models_to_use)

    latex_text = build_latex_table(
        data=data,
        masks=masks,
        models_to_use=models_to_use,
        caption=args.caption,
        label=args.label,
        model_as_row=args.model_as_row,
    )

    if args.output:
        output_path = os.path.abspath(args.output)
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(latex_text)
            f.write("\n")
        print(f"LaTeX table saved to {output_path}")
    else:
        print(latex_text)


if __name__ == "__main__":
    main()
