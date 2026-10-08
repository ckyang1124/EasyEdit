import csv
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
    ("Backbone", ["KE", "MEND", "UnKE", "WISE", "LMT"]),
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

# (method, column) cells that are 100 by construction: shown with a dagger
# and excluded from ranking.
DAGGER_CELLS = {("PCT", "Text")}

NUM_COLS = 2 + len(TABLE_COLS)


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


def format_cell(value, best, second, dagger=False, hard=False):
    if value is None:
        return "-"
    text = f"{value:.2f}"
    if dagger:
        text = f"{text}$^\\dagger$"
    elif value == best:
        text = f"\\best{{{text}}}"
    elif value == second:
        text = f"\\second{{{text}}}"
    return f"\\cellcolor{{hard}}{text}" if hard else text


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

    print(r"% Preamble: \usepackage{booktabs,multirow,colortbl,xcolor}")
    print(r"\definecolor{hard}{RGB}{252,222,222}")
    print(r"\newcommand{\best}[1]{\textbf{#1}}")
    print(r"\newcommand{\second}[1]{\underline{#1}}")
    print()
    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\setlength{\tabcolsep}{3pt}")
    print(r"\begin{tabular}{llccccccccccccc}")
    print(r"\toprule")
    print(
        r"\multirow{2.5}{*}{Locus} & \multirow{2.5}{*}{Method} & \multirow{2.5}{*}{Rel.} "
        r"& \multicolumn{4}{c}{Generality} & \multicolumn{5}{c}{Audio Locality} "
        r"& \multirow{2.5}{*}{\shortstack{Text\\Loc.}} "
        r"& \multirow{2.5}{*}{Port.} & \multirow{2.5}{*}{ES} \\"
    )
    print(r"\cmidrule(lr){4-7}\cmidrule(lr){8-12}")
    print(r" & & & T & A & TA & Avg. & Inter & Intra & Tgt & Cap & Avg. & & & \\")

    for model_key, display in MODELS:
        if model_key not in data:
            continue
        model_data = data[model_key]

        print(r"\midrule")
        print(rf"\multicolumn{{{NUM_COLS}}}{{l}}{{\textit{{{display}}}}} \\")

        # Rank per column within this model block (dagger cells excluded).
        ranks = {}
        for col in TABLE_COLS:
            vals = [
                model_data.get(m, {}).get(col)
                for m in all_methods
                if (m, col) not in DAGGER_CELLS
            ]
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
                    best, second = ranks[col]
                    cells.append(
                        format_cell(
                            val,
                            best,
                            second,
                            dagger=(method, col) in DAGGER_CELLS,
                            hard=col in hard_cols,
                        )
                    )
                line = " & ".join(cells) + r" \\"
                print(line)

    print(r"\bottomrule")
    print(r"\end{tabular}")
    caption = (
        r"\caption{Single-editing results (\%) of the editing methods on the three models"
        + (
            ", only on samples with pre-edit correctness"
            if args.pre_edit_correctness
            else ""
        )
        + r". Avg. indicates the average performance across all types of the corresponding metric. "
        r"For each model and metric, the best and second-best results are highlighted in \textbf{bold} and \underline{underlined}, respectively. "
        r"Shaded cells mark the lowest (most challenging) type within generality and audio locality for each model-method pair. "
        r"$^\dagger$100 by construction, as text-only inputs bypass the connector; excluded from ranking. "
        r"95\% confidence intervals are in Table~\ref{tab:single_main_ci}.}"
    )
    print(caption)
    print(r"\label{tab:single_main}")
    print(r"\end{table*}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate merged-array LaTeX main table")
    parser.add_argument("--csv", default=None, help="Override input CSV path")
    parser.add_argument(
        "--pre-edit-correctness",
        action="store_true",
        help="Use CSV with pre-edit correctness filtering",
    )
    main(parser.parse_args())
