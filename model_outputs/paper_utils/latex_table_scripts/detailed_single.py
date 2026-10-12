import sys
import pandas as pd
import os

from single_main_merged_arr import GROUPS, METHOD_ALIASES, MODELS


def format_value(val):
    if pd.isna(val) or val == "":
        return ""
    s = str(val).strip()
    if s == "N/A":
        return "-"
    # Try to float conversion for consistent formatting
    try:
        f = float(s)
        return "{:.2f}".format(f)
    except ValueError:
        return s


def main():
    if len(sys.argv) != 2:
        print("Usage: python detailed_single.py <model_name>")
        sys.exit(1)

    # Accept either the CSV name or the short display name, case-insensitively
    model_lookup = {}
    for csv_name, display in MODELS:
        model_lookup[csv_name.lower()] = csv_name
        model_lookup[display.lower()] = csv_name
    model_name = model_lookup.get(sys.argv[1].strip().lower(), sys.argv[1])

    # Path to CSV
    # Assuming script is in EasyEdit/model_outputs/paper_utils/latex_table_scripts/
    # And csv is in EasyEdit/model_outputs/paper_utils/csvs/
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.normpath(
        os.path.join(base_dir, "../csvs/single_editing_all.csv")
    )

    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        sys.exit(1)

    # Read CSV
    # The csv structure is a bit complex with headers.
    # Row 0: Headers 1
    # Row 1: Headers 2
    # Row 2+: Data
    # We load with header=None to handle manually
    df = pd.read_csv(csv_path, header=None)

    # Fill forward the Model column (Column 0)
    df[0] = df[0].ffill()
    # Fill forward the Method column (Column 1)
    df[1] = df[1].ffill()

    # Filter by model
    # Note: Column 0 contains model names like "DeSTA2.5", "Qwen2-Audio", etc.
    model_data = df[df[0] == model_name]

    if model_data.empty:
        # If no strict match, try fuzzy or stripping?
        # But user asks for args which is model name.
        print(f"No data found for model '{model_name}'")
        sys.exit(1)

    # Attributes in CSV order, with the name shown in the table
    attributes_order = ["ALL", "Animal", "Emotion", "Gender", "Language"]
    attribute_labels = {
        "ALL": "All",
        "Animal": "Bioacoustic",
        "Emotion": "Paralinguistic",
        "Gender": "Speaker Characteristics",
        "Language": "Linguistic",
    }

    # CSV column index (0-based) for each table column, in display order:
    # Rel, Gen (T, A, TA, Avg), Audio Loc (Inter, Intra, Tgt, Cap, Avg),
    # Text Loc, Port, Edit Score
    value_cols = [3, 5, 6, 7, 4, 9, 10, 11, 12, 8, 13, 14, 15]
    num_cols = 3 + len(value_cols)

    # Create a dictionary for quick lookup:  (method, attribute) -> [values...]
    lookup = {}
    for _, row in model_data.iterrows():
        method = METHOD_ALIASES.get(str(row[1]).strip(), str(row[1]).strip())
        attr = str(row[2]).strip()

        # Extract values
        vals = []
        for idx in value_cols:
            val = row[idx]

            # Special handling for Gender Audio Loc Type 2 (Column 10)
            if attr == "Gender" and idx == 10:
                vals.append("-")
            else:
                vals.append(format_value(val))

        lookup[(method, attr)] = vals

    # Header of Latex Table
    # Identify label name
    label_names = {
        "DeSTA2.5": "desta25",
        "Qwen2-Audio": "qwen2",
        "Audio Flamingo 3": "af3",
    }
    clean_name = label_names.get(
        model_name, model_name.lower().replace(" ", "").replace(".", "").replace("-", "")
    )

    print(r"\begin{table*}[th]")
    print(r"\setlength{\tabcolsep}{3pt}")
    print(r"\centering")
    print(r"\resizebox{\textwidth}{!}{%")
    print(r"    \begin{tabular}{lll" + "c" * len(value_cols) + "}")
    print(r"    \toprule")
    print(
        r"    \multirow{2.5}{*}{\textbf{Locus}} & \multirow{2.5}{*}{\textbf{Method}} & \multirow{2.5}{*}{\textbf{Category}} "
        r"& \multirow{2.5}{*}{\textbf{\footnotesize Reliability}} "
        r"& \multicolumn{4}{c}{\textbf{Generality}} & \multicolumn{5}{c}{\textbf{Audio Locality}} "
        r"& \multirow{2.5}{*}{\textbf{\shortstack[c]{\footnotesize Text\\Locality}}} "
        r"& \multirow{2.5}{*}{\textbf{\footnotesize Portability}} "
        r"& \multirow{2.5}{*}{\textbf{\shortstack[c]{\footnotesize Edit\\Score}}} \\"
    )
    print(r"    \cmidrule(lr){5-8}\cmidrule(lr){9-13}")
    print(
        r"     & & & & \textbf{T} & \textbf{A} & \textbf{TA} & \textbf{Avg.} "
        r"& \textbf{Inter} & \textbf{Intra} & \textbf{Tgt} & \textbf{Cap} & \textbf{Avg.} & & & \\"
    )
    print(r"    \midrule")

    for g_idx, (locus, methods) in enumerate(GROUPS):
        if g_idx > 0:
            print(rf"    \cmidrule(lr){{1-{num_cols}}}")

        locus_rows = len(methods) * len(attributes_order)
        for m_idx, method in enumerate(methods):
            if m_idx > 0:
                print(rf"    \cmidrule(lr){{2-{num_cols}}}")

            for a_idx, attr in enumerate(attributes_order):
                # Default empty values if missing
                vals = lookup.get((method, attr), [""] * len(value_cols))

                first = rf"\multirow{{{locus_rows}}}{{*}}{{{locus}}}" if m_idx == 0 and a_idx == 0 else ""
                second = rf"\multirow{{{len(attributes_order)}}}{{*}}{{{method}}}" if a_idx == 0 else ""

                print(
                    f"    {first} & {second} & {attribute_labels[attr]} & "
                    + " & ".join(vals)
                    + r" \\"
                )

                # Separate the "all" row from the per-attribute rows
                if attr == "ALL":
                    print(rf"    \cmidrule(lr){{3-{num_cols}}}")

    print(r"    \bottomrule")
    print(r"    \end{tabular}%")
    print(r"}")
    print(
        r"\caption{Detailed results (\%) of each editing method on "
        + dict(MODELS).get(model_name, model_name)
        + r" under single editing, broken down by concept category. "
        r"For generality and audio locality, Avg.\ denotes the average across all types of the corresponding metric. "
        r"Intra-Loc.\ is not applicable (--) to Speaker Characteristics, which contains only two concepts.}"
    )
    print(r"\label{tab:" + clean_name + r"-main}")
    print(r"\end{table*}")


if __name__ == "__main__":
    main()
