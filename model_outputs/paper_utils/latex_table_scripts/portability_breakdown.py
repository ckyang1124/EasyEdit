import sys
import csv
import os

from single_main_merged_arr import GROUPS


def get_value(cell):
    if cell.strip() == "" or cell.strip() == "#DIV/0!":
        return "0.00"
    try:
        f = float(cell.strip())
        return f"{f:.2f}"
    except ValueError:
        return cell.strip()


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "../csvs/portability_breakdown.csv")

    models_to_process = ["DeSTA2.5", "Qwen2-Audio", "Audio Flamingo 3"]
    model_labels = {
        "DeSTA2.5": "DeSTA",
        "Qwen2-Audio": "Qwen",
        "Audio Flamingo 3": "AF",
    }

    # Read data
    raw_data = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            raw_data = list(reader)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {csv_path}")
        sys.exit(1)

    # Parse rows into a dictionary mapping model -> method -> { col_idx: value }
    data = {}
    current_model = None

    for i in range(2, len(raw_data)):
        row = raw_data[i]
        if not row or len(row) < 2:
            continue

        model_name = row[0].strip()
        method_name = row[1].strip()

        if method_name == "FT (LLM)":
            method_name = "LMT"
        elif method_name == "FT (Audio)":
            method_name = "PCT"

        if model_name:
            current_model = model_name

        if current_model not in data:
            data[current_model] = {}

        data[current_model][method_name] = {}
        for j in range(2, len(row)):
            data[current_model][method_name][j] = get_value(row[j])

    categories = [
        {
            "label": "Socio-Cultural Context",
            "tab_label": "socio_cultural",
            "columns": [
                (14, "History (Speaker)"),
                (15, "Celebrity"),
                (16, "Cloth"),
                (17, "Title"),
                (20, "City"),
                (21, "Dish"),
                (22, "History (Linguistic)"),
                (24, "Literary"),
                (25, "Official Language"),
            ],
        },
        {
            "label": "Behavioral \\& Expressive States",
            "tab_label": "behavioral",
            "columns": [
                (10, "Descriptive Sentence"),
                (11, "Facial Expression"),
                (12, "Scenario"),
                (13, "Social Interaction"),
                (18, "Vocal"),
                (2, "Behavior"),
                (9, "Vocalization"),
            ],
        },
        {
            "label": "Inherent \\& Biological Attributes",
            "tab_label": "inherent",
            "columns": [
                (4, "Diet"),
                (5, "Family"),
                (6, "Locomotion"),
                (7, "Physical"),
                (8, "Reproduction"),
                (23, "Language Family"),
            ],
        },
        {
            "label": "Associated Artifacts \\& Systems",
            "tab_label": "artifacts",
            "columns": [
                (19, "ISO"),
                (26, "Test"),
                (27, "Translation"),
                (3, "Care Item"),
            ],
        },
    ]

    # Header names shown in the table when they differ from the CSV column names
    display_names = {
        "Vocalization": "Vocal (Bioacoustic)",
        "Vocal": "Vocal (Speaker)",
    }

    # Validate columns
    headers = raw_data[1] if len(raw_data) > 1 else []
    for cat in categories:
        for col_idx, expected_name in cat["columns"]:
            actual_name = headers[col_idx].strip() if col_idx < len(headers) else ""
            # Handle cases like "History (Speaker)" where CSV only has "History"
            expected_base = expected_name.split(" (")[0].lower()
            if actual_name.lower() != expected_base:
                print(
                    f"Error: Column mismatch at index {col_idx}. Expected '{expected_base}' but found '{actual_name}'.",
                    file=sys.stderr,
                )
                sys.exit(1)

    is_first = True
    for cat in categories:
        if not is_first:
            print("-" * 80)
        is_first = False

        num_data_cols = len(cat["columns"])

        print(r"\begin{table*}[th]")
        print(r"\centering")
        print(r"\resizebox{\textwidth}{!}{%")

        num_cols = 2 + num_data_cols
        col_def = "ll" + "c" * num_data_cols
        print(f"\\begin{{tabular}}{{{col_def}}}")
        print(r"\toprule")

        header_str = r"\textbf{Locus} & \textbf{Method}"
        for col_idx, col_name in cat["columns"]:
            # Rename only when printing, after the CSV column check above
            col_name = display_names.get(col_name, col_name)
            header_str += f" & \\textbf{{\\makecell{{{col_name.replace(' ', r' \\ ', 1)}}}}}"
        header_str += r" \\ \midrule"
        print(header_str)
        print("")

        for m_idx, model in enumerate(models_to_process):
            if model not in data:
                continue

            model_disp = model_labels.get(model, model)
            if m_idx > 0:
                print(r"\midrule")
            print(f"\\multicolumn{{{num_cols}}}{{l}}{{\\textit{{{model_disp}}}}} \\\\")

            for g_idx, (locus, methods) in enumerate(GROUPS):
                if g_idx > 0:
                    print(f"\\cmidrule(lr){{1-{num_cols}}}")
                for idx, method in enumerate(methods):
                    vals = []
                    for col_idx, _ in cat["columns"]:
                        if method in data[model] and col_idx in data[model][method]:
                            vals.append(data[model][method][col_idx])
                        else:
                            vals.append("0.00")

                    if idx == 0 and len(methods) > 1:
                        locus_label = f"\\multirow{{{len(methods)}}}{{*}}{{{locus}}}"
                    elif idx == 0:
                        locus_label = locus
                    else:
                        locus_label = ""

                    row_str = f"{locus_label} & {method}"
                    for v in vals:
                        row_str += f" & {v}"
                    row_str += " \\\\"
                    print(row_str)

        print(r" \bottomrule")
        print(r"\end{tabular}%")
        print("}")
        print("")
        print(
            f"\\caption{{Breakdown of portability performance across different knowledge categories for the \\textit{{{cat['label']}}} category. (\\%)}}"
        )
        print(f"\\label{{tab:port_{cat['tab_label']}}}")
        print(r"\end{table*}")


if __name__ == "__main__":
    main()
