import sys
import csv
import os
import re

from single_main_merged_arr import GROUPS, MODELS


def get_value(cell):
    # Extract the number before ' ('
    match = re.match(r"([\d\.]+)\s*\(", cell)
    if match:
        return match.group(1)
    if cell.strip() == "":
        return "-"
    return cell.strip()


def main():
    if len(sys.argv) < 2:
        print("Usage: python detailed_seq.py <model_name>")
        sys.exit(1)

    # Accept either the CSV name or the short display name, case-insensitively
    model_lookup = {}
    for csv_name, display in MODELS:
        model_lookup[csv_name.lower()] = csv_name
        model_lookup[display.lower()] = csv_name
    model_name = model_lookup.get(sys.argv[1].strip().lower(), sys.argv[1])

    # Path to csv
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "../csvs/seqential_editing_all.csv")

    data = {}  # Method -> Gap -> {Metric: Value}

    # Metrics indices in the CSV (based on analysis)
    # 3: Rel
    # 4: Gen (Avg)
    # 8: Audio Loc (Avg)
    # 13: Text Loc
    # 14: Port

    current_model = None
    current_method = None

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)

            for i in range(2, len(rows)):
                row = rows[i]
                if len(row) < 3:
                    continue

                model_col = row[0].strip()
                method_col = row[1].strip()
                gap_col = row[2].strip()

                if model_col:
                    current_model = model_col

                if method_col:
                    current_method = method_col
                    if current_method == "FT (LLM)":
                        current_method = "LMT"
                    elif current_method == "FT (Audio)":
                        current_method = "PCT"

                if current_model != model_name:
                    continue

                if not gap_col.isdigit():
                    continue

                gap = int(gap_col)

                if current_method not in data:
                    data[current_method] = {}

                try:
                    rel = get_value(row[3])
                    gen = get_value(row[4])
                    audio_loc = get_value(row[8])
                    text_loc = get_value(row[13])
                    port = get_value(row[14])

                    data[current_method][gap] = {
                        "reliablity": rel,
                        "generality": gen,
                        "audio_locality": audio_loc,
                        "text_locality": text_loc,
                        "portability": port,
                    }
                except IndexError:
                    pass
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        sys.exit(1)

    # Generate Latex
    model_name_mapping = dict(MODELS)
    if model_name not in model_name_mapping:
        raise ValueError(f"Unknown model name: {model_name}")
    label_names = {
        "DeSTA2.5": "desta",
        "Qwen2-Audio": "qwen2",
        "Audio Flamingo 3": "af3",
    }
    num_cols = 8

    print(r"\begin{table*}[th]")
    print(r"\centering")
    print(r"\resizebox{0.9\textwidth}{!}{%")
    print(r"\setlength{\tabcolsep}{3pt}")
    print(r"    \begin{tabularx}{\textwidth}{llcYYYYY}")
    print(r"    \toprule")
    # Two header rows: single-line headers span both, the two-line ones are split
    print(
        r"    \multirow{2}{*}{\textbf{Locus}} & \multirow{2}{*}{\textbf{Method}} & \textbf{Evaluation} "
        r"& \multirow{2}{*}{\textbf{Reliability}} & \multirow{2}{*}{\textbf{Generality}} "
        r"& \textbf{Audio} & \textbf{Text} & \multirow{2}{*}{\textbf{Portability}} \\"
    )
    print(r"     & & \textbf{Offset} & & & \textbf{Locality} & \textbf{Locality} & \\ \midrule")

    # Only print the methods that have data, grouped by locus
    groups_to_print = []
    for locus, methods in GROUPS:
        present = [m for m in methods if m in data]
        if present:
            groups_to_print.append((locus, present))

    for g_idx, (locus, methods) in enumerate(groups_to_print):
        if g_idx > 0:
            print(rf"    \cmidrule(lr){{1-{num_cols}}}")

        locus_rows = sum(len(data[m]) for m in methods)
        for m_idx, method in enumerate(methods):
            if m_idx > 0:
                print(rf"    \cmidrule(lr){{2-{num_cols}}}")

            gaps = sorted(data[method].keys())
            for idx, gap in enumerate(gaps):
                vals = data[method][gap]
                first = (
                    rf"\multirow{{{locus_rows}}}{{*}}{{{locus}}}"
                    if m_idx == 0 and idx == 0
                    else ""
                )
                second = rf"\multirow{{{len(gaps)}}}{{*}}{{{method}}}" if idx == 0 else ""
                print(
                    f"    {first} & {second} & {gap} & {vals['reliablity']} & {vals['generality']} "
                    f"& {vals['audio_locality']} & {vals['text_locality']} & {vals['portability']} \\\\"
                )

    print(r"    \bottomrule")
    print(r"    \end{tabularx}%")
    print(r"}")
    print(
        f"\\caption{{Original result of the four metrics of different editing methods on {model_name_mapping[model_name]} under sequential editing. For generality and audio locality, we present the averaged results. (\\%)}}"
    )
    print(f"\\label{{tab:{label_names[model_name]}_detailed_seq}}")
    print(r"\end{table*}")


if __name__ == "__main__":
    main()
