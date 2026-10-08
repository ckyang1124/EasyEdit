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
    "T", "A", "TA", "GenAvg",
    "Inter", "Intra", "Tgt", "Cap", "LocAvg",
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


def format_cell(value, best, second, dagger=False):
    if value is None:
        return "-"
    text = f"{value:.2f}"
    if dagger:
        return f"{text}$^\\dagger$"
    if value == best:
        return f"\\best{{{text}}}"
    if value == second:
        return f"\\second{{{text}}}"
    return text


def main(args):
    csv_path = args.csv or os.path.join(
        SCRIPT_DIR,
        "..",
        "csvs",
        "single_editing_all_pre_edit_correct.csv"
        if args.pre_edit_correctness
        else "single_editing_all.csv",
    )
    data = load_data(csv_path)

    all_methods = [m for _, methods in GROUPS for m in methods]

    print(r"% Preamble: \usepackage{booktabs,multirow}")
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
        r"\multirow{2}{*}{Locus} & \multirow{2}{*}{Method} & \multirow{2}{*}{Rel.} "
        r"& \multicolumn{4}{c}{Generality} & \multicolumn{5}{c}{Audio Locality} "
        r"& \multirow{2}{*}{\shortstack{Text\\Loc.}} "
        r"& \multirow{2}{*}{Port.} & \multirow{2}{*}{ES} \\"
    )
    print(r"\cmidrule(lr){4-7}\cmidrule(lr){8-12}")
    print(
        r" & & & T & A & TA & Avg. & Inter & Intra & Tgt & Cap & Avg. & & & \\"
    )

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
                for col in TABLE_COLS:
                    val = model_data.get(method, {}).get(col)
                    best, second = ranks[col]
                    cells.append(
                        format_cell(
                            val, best, second, dagger=(method, col) in DAGGER_CELLS
                        )
                    )
                line = " & ".join(cells) + r" \\"
                print(line)

    print(r"\bottomrule")
    print(r"\end{tabular}")
    caption = (
        r"\caption{Single-editing results (\%, $\uparrow$)"
        + (", only on samples with pre-edit correctness" if args.pre_edit_correctness else "")
        + r", grouped by the component each method edits. "
        r"Each block is one testbed LALM; compare methods within a block. "
        r"\textbf{Rel.}: reliability. "
        r"\textbf{Generality}: paraphrased question (T), another recording of the source concept (A), or both (TA). "
        r"\textbf{Audio Locality}: rate of outputs unchanged from the pre-edit model on audio of other categories (Inter), "
        r"other concepts in the same category (Intra, excluding speaker), the target concept (Tgt), "
        r"and general auditory tasks (Cap). "
        r"\textbf{Text Loc.}: the same rate on text-only MMLU. "
        r"\textbf{Avg.}: average across all evaluation types and test samples in its group. "
        r"\textbf{Port.}: portability. "
        r"\textbf{ES}: Edit Score, the harmonic mean of Rel., Generality Avg., "
        r"locality (unweighted mean of the four audio types and Text Loc.), and Port. "
        r"\textbf{Bold} and \underline{underline} mark the best and second best within a block. "
        r"$^\dagger$100 by construction, since text-only inputs bypass the connector; excluded from ranking. "
        r"Every 95\% CI (bootstrap over editing instances) lies within $X$ points of its estimate; "
        r"full intervals are in Table~\ref{tab:ci}.}"
    )
    print(caption)
    print(r"\label{tab:main}")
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
