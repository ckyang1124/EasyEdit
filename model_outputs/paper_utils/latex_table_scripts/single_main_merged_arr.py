import csv
import math
import os
from argparse import ArgumentParser

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Table columns -> CSV column index (0-based) for the "ALL" attribute rows.
COLUMNS = [
    ("Rel", 3),
    ("GenAvg", 4),
    ("T", 5),
    ("A", 6),
    ("TA", 7),
    ("LocAvg", 8),
    ("Inter", 9),
    ("Intra", 10),
    ("Tgt", 11),
    ("Cap", 12),
    ("Text", 13),
    ("Port", 14),
    ("ES", 15),
]

# Columns printed in the table, in order. "GenAvg" and "LocAvg" are the
# Generality and Audio Locality averages taken directly from the CSV.
TABLE_COLS = [
    "Rel",
    "T",
    "A",
    "TA",
    "GenAvg",
    "Inter",
    "Intra",
    "Tgt",
    "Cap",
    "LocAvg",
    "Text",
    "Port",
    "ES",
]

# (Locus label, methods) in display order
GROUPS = [
    ("Backbone", ["LMT", "KE", "MEND", "UnKE", "WISE"]),
    ("Connector", ["PCT"]),
    ("In-context", ["I-IKE", "IE-IKE"]),
]

METHOD_ALIASES = {"FT (LLM)": "LMT", "FT (Audio)": "PCT"}

# (CSV model key, display name)
MODELS = [
    ("DeSTA2.5", "DeSTA"),
    ("Qwen2-Audio", "Qwen"),
    ("Audio Flamingo 3", "AF"),
]

# Within each row, the lowest cell of each group (the most challenging type)
# is highlighted. Ties are all highlighted.
HARD_GROUPS = [["T", "A", "TA"], ["Inter", "Intra", "Tgt", "Cap"]]

NUM_COLS = 2 + len(TABLE_COLS)

# Per-model sample sizes (n, n_intra), counted the way calculate_acc_single.py
# does (skipped items excluded, summed over the four categories). Every metric
# has n samples except Intra, which has fewer because Gender has no such type.
# With pre-edit correctness, only items the pre-edit model got right are kept.
SAMPLE_SIZES = {
    False: {
        "DeSTA2.5": (1200, 900),
        "Qwen2-Audio": (1200, 900),
        "Audio Flamingo 3": (1200, 900),
    },
    True: {
        "DeSTA2.5": (904, 637),
        "Qwen2-Audio": (984, 711),
        "Audio Flamingo 3": (989, 754),
    },
}

Z = 1.96  # 95% confidence

# Edit Score is the harmonic mean of Rel, GenAvg, the mean of these five
# locality types, and Port.
ES_LOC_COLS = ["Inter", "Intra", "Tgt", "Cap", "Text"]


def parse_float(value):
    try:
        return float(value)
    except ValueError:
        return None


def load_data(csv_path):
    data = {}
    current_model = None
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    for row in rows[2:]:
        if not row or len(row) < 3:
            continue
        if row[0].strip():
            current_model = row[0].strip()
            data.setdefault(current_model, {})
        if row[2].strip() != "ALL":
            continue

        method = METHOD_ALIASES.get(row[1].strip(), row[1].strip())
        data[current_model][method] = {
            col: parse_float(row[idx]) if idx < len(row) else None
            for col, idx in COLUMNS
        }
    return data


def top_two(values):
    """Best and second-best distinct values (ties share a rank)."""
    distinct = sorted({v for v in values if v is not None}, reverse=True)
    best = distinct[0] if distinct else None
    second = distinct[1] if len(distinct) > 1 else None
    return best, second


def hardest_cols(method_data):
    """Columns holding the lowest value within each group, for one row."""
    hard = set()
    for group in HARD_GROUPS:
        vals = {c: method_data.get(c) for c in group if method_data.get(c) is not None}
        if vals:
            low = min(vals.values())
            hard |= {c for c, v in vals.items() if v == low}
    return hard


def format_cell(value, best, second, hard=False):
    if value is None:
        return "-"
    text = f"{value:.2f}"
    if value == best:
        text = f"\\best{{{text}}}"
    elif value == second:
        text = f"\\second{{{text}}}"
    return f"\\cellcolor{{hard}}{text}" if hard else text


def sample_size(model_key, col, pre_edit):
    n, n_intra = SAMPLE_SIZES[pre_edit][model_key]
    if col == "Intra":
        return n_intra
    if col == "GenAvg":
        return 3 * n
    if col == "LocAvg":
        return 3 * n + n_intra
    return n


def wilson_ci(value, n):
    """95% Wilson score interval (in %) for a proportion given in %."""
    p = min(max(value / 100.0, 0.0), 1.0)
    denom = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / denom
    spread = (Z / denom) * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    return (center - spread) * 100.0, (center + spread) * 100.0


def es_ci(method_data, model_key, pre_edit):
    """95% delta-method interval (in %) for Edit Score.

    ES = 4 / (1/Rel + 1/Gen + 1/Loc + 1/Port). Each input has a binomial
    variance p(1-p)/n (Loc is the mean of five types, so its variance is the
    sum of their variances / 25); the inputs are treated as independent and
    propagated with dES/dx_i = ES^2 / (4 x_i^2).
    """
    cols = ["Rel", "GenAvg", "Port"] + ES_LOC_COLS
    if method_data.get("ES") is None or any(method_data.get(c) is None for c in cols):
        return None
    es = method_data["ES"] / 100.0
    p = {c: method_data[c] / 100.0 for c in cols}

    def var(c):
        return p[c] * (1 - p[c]) / sample_size(model_key, c, pre_edit)

    loc = sum(p[c] for c in ES_LOC_COLS) / len(ES_LOC_COLS)
    xs = [p["Rel"], p["GenAvg"], loc, p["Port"]]
    variances = [
        var("Rel"),
        var("GenAvg"),
        sum(var(c) for c in ES_LOC_COLS) / len(ES_LOC_COLS) ** 2,
        var("Port"),
    ]
    if min(xs) <= 0:
        return None
    se = math.sqrt(
        sum((es**2 / (4 * x**2)) ** 2 * v for x, v in zip(xs, variances))
    )
    return max(0.0, es * 100 - Z * se * 100), min(100.0, es * 100 + Z * se * 100)


def compute_ci(model_key, col, method_data, pre_edit):
    value = method_data.get(col)
    if value is None:
        return None
    if col == "ES":
        return es_ci(method_data, model_key, pre_edit)
    return wilson_ci(value, sample_size(model_key, col, pre_edit))


def format_ci_cell(value, ci):
    if value is None:
        return "-"
    text = f"{value:.2f}"
    if ci is None:
        return text
    lower, upper = ci
    return (
        f"\\makecell{{{text} \\\\[-4pt] "
        f"{{\\fontsize{{5}}{{5.5}}\\selectfont [{lower:.2f}, {upper:.2f}]}}}}"
    )


def main(args):
    csv_path = args.csv or os.path.join(
        SCRIPT_DIR,
        "..",
        "csvs",
        (
            "single_editing_all_pre_edit_correct.csv"
            if args.pre_edit_correctness
            else "single_editing_all.csv"
        ),
    )
    data = load_data(csv_path)

    all_methods = [m for _, methods in GROUPS for m in methods]

    if args.ci:
        print(r"% Preamble: \usepackage{booktabs,multirow,makecell,graphicx}")
    else:
        print(r"% Preamble: \usepackage{booktabs,multirow,colortbl,xcolor,graphicx}")
        print(r"\definecolor{hard}{RGB}{252,222,222}")
        print(r"\newcommand{\best}[1]{\textbf{#1}}")
        print(r"\newcommand{\second}[1]{\underline{#1}}")
    print()
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\setlength{\tabcolsep}{3pt}")
    print(r"\resizebox{\textwidth}{!}{%")
    print(r"\begin{tabular}{llccccccccccccc}")
    print(r"\toprule")
    print(
        r"\multirow{2.5}{*}{\textbf{Locus}} & \multirow{2.5}{*}{\textbf{Method}} & \multirow{2.5}{*}{\textbf{\footnotesize Reliability}} "
        r"& \multicolumn{4}{c}{\textbf{Generality}} & \multicolumn{5}{c}{\textbf{Audio Locality}} "
        r"& \multirow{2.5}{*}{\textbf{\shortstack[c]{\footnotesize Text\\Locality}}} "
        r"& \multirow{2.5}{*}{\textbf{\footnotesize Portability}} & \multirow{2.5}{*}{\textbf{\shortstack[c]{\footnotesize Edit\\Score}}} \\"
    )
    print(r"\cmidrule(lr){4-7}\cmidrule(lr){8-12}")
    print(
        r" & & & \textbf{T} & \textbf{A} & \textbf{TA} & \textbf{Avg.} "
        r"& \textbf{Inter} & \textbf{Intra} & \textbf{Tgt} & \textbf{Cap} & \textbf{Avg.} & & & \\"
    )

    for model_key, display in MODELS:
        if model_key not in data:
            continue
        model_data = data[model_key]

        print(r"\midrule")
        print(rf"\multicolumn{{{NUM_COLS}}}{{l}}{{\textit{{{display}}}}} \\")

        # Rank per column within this model block.
        ranks = {}
        for col in TABLE_COLS:
            vals = [model_data.get(m, {}).get(col) for m in all_methods]
            ranks[col] = top_two(vals)

        for g_idx, (locus, methods) in enumerate(GROUPS):
            if g_idx > 0:
                print(rf"\cmidrule(lr){{1-{NUM_COLS}}}")
            for m_idx, method in enumerate(methods):
                if m_idx == 0:
                    if len(methods) > 1:
                        first = rf"\multirow{{{len(methods)}}}{{*}}{{{locus}}}"
                    else:
                        first = locus
                else:
                    first = ""

                cells = [first, method]
                hard_cols = hardest_cols(model_data.get(method, {}))
                for col in TABLE_COLS:
                    val = model_data.get(method, {}).get(col)
                    if args.ci:
                        ci = compute_ci(
                            model_key,
                            col,
                            model_data.get(method, {}),
                            args.pre_edit_correctness,
                        )
                        cells.append(format_ci_cell(val, ci))
                        continue
                    best, second = ranks[col]
                    cells.append(
                        format_cell(
                            val,
                            best,
                            second,
                            hard=col in hard_cols,
                        )
                    )
                line = " & ".join(cells) + r" \\"
                print(line)

    print(r"\bottomrule")
    print(r"\end{tabular}%")
    print(r"}")

    intro = r"\caption{Performance comparison (\%) of the editing methods on the three models"
    abbreviations = (
        r"Avg. is the sample-weighted average over all types. "
    )
    ci_notes = (
        r"Each value is reported as mean across all test samples with a 95\% confidence interval shown as [lower, upper]."
    )
    highlight_notes = (
        r"For each model and metric, the best and second-best results are highlighted in \textbf{bold} and \underline{underlined}, respectively. "
        r"\colorbox{hard}{Shaded} cells mark the lowest (most challenging) type within generality and audio locality for each model-method pair."
    )
    if args.pre_edit_correctness:
        # A single table: with --ci the intervals are printed inside the cells
        # (no highlighting); without it, the plain table.
        label = "tab:single_pre_edit_correct"
        caption = (
            intro
            + ", only considering samples with pre-edit correctness. "
            + abbreviations
            + (ci_notes if args.ci else highlight_notes)
            + "}"
        )
    elif args.ci:
        label = "tab:single_main_ci"
        caption = (
            r"\caption{Results of Table~\ref{tab:single_main} with 95\% confidence intervals. "
            + abbreviations
            + ci_notes
            + "}"
        )
    else:
        label = "tab:single_main"
        caption = (
            intro
            + ". "
            + abbreviations
            + highlight_notes
            + r" 95\% confidence intervals are in Table~\ref{tab:single_main_ci}.}"
        )
    print(caption)
    print(rf"\label{{{label}}}")
    print(r"\end{table*}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate merged-array LaTeX main table")
    parser.add_argument("--csv", default=None, help="Override input CSV path")
    parser.add_argument(
        "--pre-edit-correctness",
        action="store_true",
        help="Use CSV with pre-edit correctness filtering",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Print the 95%% confidence interval table instead of the main table",
    )
    main(parser.parse_args())
