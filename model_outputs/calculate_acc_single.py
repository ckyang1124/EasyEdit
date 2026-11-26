import json
from argparse import ArgumentParser
import os


def parse_model_and_category_from_filename(filename: str):
    models = ["AudioFlamingo3", "DeSTA", "Qwen"]
    categories = ["Animal", "Emotion", "Gender", "Language"]
    model = [m for m in models if m in filename]
    category = [c for c in categories if c in filename]
    if len(model) != 1 or len(category) != 1:
        raise ValueError(f"Cannot parse model and category from filename: {filename}")
    return model[0], category[0]


def portability_is_correct(port_eval: dict, track: str):
    """Whether one portability item is correct; None if it was skipped.

    When the model answers with an option letter, the letter is compared with
    the ground-truth option; otherwise the stored judge result is used.
    """
    evaluation = port_eval["evaluations"][0]
    if evaluation["skipped"]:
        return None

    model_response = evaluation["model_response"].lower()
    ground_truth = evaluation["ground_truth"]
    question = evaluation["question"]
    if model_response in ["a", "b", "c", "d"]:
        all_options = question.split("Options:")[-1].strip().split("\n")
        assert len(all_options) == (
            4 if track != "Gender" else 2
        ), f"Unexpected number of options in question: {question}\nOptions: {all_options}"

        gt_index = (
            all_options.index(ground_truth) if ground_truth in all_options else None
        )
        if gt_index is None:
            raise ValueError(
                f"Ground truth '{ground_truth}' not found in options: {all_options}"
            )
        return model_response == chr(ord("a") + gt_index)

    return bool(evaluation["correct"])


def calculate_accuracy(input_file: str, require_pre_edit_correctness: bool = False):

    track = input_file.split("/")[-1].split(".json")[0]
    data = json.load(open(input_file))

    # load pre-edit correctness if required
    if require_pre_edit_correctness:
        model_name, category = parse_model_and_category_from_filename(input_file)
        pre_edit_correctness_file = (
            f"single_original/{model_name}/eval_result/{category}.json"
        )
        pre_edit_data = json.load(open(pre_edit_correctness_file))
        if len(pre_edit_data) != len(data["results"]):
            raise ValueError(
                f"Length mismatch between pre-edit correctness data ({len(pre_edit_data)}) and evaluation results ({len(data['results'])})"
            )
    else:
        pre_edit_data = [None] * len(data["results"])

    acc = {
        "rel": {"acc": 0, "total": 0, "skipped": 0},
        "gen": [{"acc": 0, "total": 0, "skipped": 0} for _ in range(3)],
        "port": {"acc": 0, "total": 0, "skipped": 0},
        "loc": {
            "audio": [
                {"acc": 0, "total": 0, "skipped": 0} for _ in range(4)
            ],
            "text": {"acc": 0, "total": 0, "skipped": 0},
        },
    }

    for item, pre_edit_item in zip(data["results"], pre_edit_data):
        if require_pre_edit_correctness:
            if pre_edit_item is None:
                raise ValueError(
                    "Pre-edit correctness data is required but not provided."
                )

            if (
                pre_edit_item["audio_path"].split("/")[-1]
                != item["reliability"]["audio_path"].split("/")[-1]
            ):
                raise ValueError(
                    f"Audio path mismatch between pre-edit data and evaluation data: {pre_edit_item['audio_path']} vs {item['reliability']['audio_path']}"
                )

            if pre_edit_item["question"] != item["reliability"]["question"]:
                raise ValueError(
                    f"Question mismatch between pre-edit data and evaluation data: {pre_edit_item['question']} vs {item['reliability']['question']}"
                )

            if not pre_edit_item.get("judge_result", {}).get("judgement") == "correct":
                continue

        # Reliability
        rel_eval = item["reliability_evaluation"]
        if rel_eval["evaluations"][0]["skipped"]:
            acc["rel"]["skipped"] += 1
        else:
            acc["rel"]["total"] += 1
            model_response = rel_eval["evaluations"][0]["model_response"].lower()
            ground_truth = rel_eval["evaluations"][0]["ground_truth"]
            question = rel_eval["evaluations"][0]["question"]
            if model_response in ["a", "b", "c", "d"]:
                all_options = question.split("Options:")[-1].strip().split("\n")
                assert len(all_options) == (
                    4 if track != "Gender" else 2
                ), f"Unexpected number of options in question: {question}\nOptions: {all_options}"

                gt_index = (
                    all_options.index(ground_truth)
                    if ground_truth in all_options
                    else None
                )
                if gt_index is None:
                    raise ValueError(
                        f"Ground truth '{ground_truth}' not found in options: {all_options}"
                    )

                if model_response == chr(ord("a") + gt_index):
                    acc["rel"]["acc"] += 1

            elif rel_eval["evaluations"][0]["correct"]:
                acc["rel"]["acc"] += 1

        # Generality
        for j, gen_eval in enumerate(item["generality_evaluation"]["evaluations"]):
            if gen_eval["skipped"]:
                acc["gen"][j]["skipped"] += 1
            else:
                acc["gen"][j]["total"] += 1
                model_response = gen_eval["model_response"].lower()
                ground_truth = gen_eval["ground_truth"]
                question = gen_eval["question"]
                if model_response in ["a", "b", "c", "d"]:
                    all_options = question.split("Options:")[-1].strip().split("\n")
                    assert len(all_options) == (
                        4 if track != "Gender" else 2
                    ), f"Unexpected number of options in question: {question}\nOptions: {all_options}"

                    gt_index = (
                        all_options.index(ground_truth)
                        if ground_truth in all_options
                        else None
                    )
                    if gt_index is None:
                        raise ValueError(
                            f"Ground truth '{ground_truth}' not found in options: {all_options}"
                        )

                    if model_response == chr(ord("a") + gt_index):
                        acc["gen"][j]["acc"] += 1

                elif gen_eval["correct"]:
                    acc["gen"][j]["acc"] += 1

        # Portability
        port_correct = portability_is_correct(item["portability_evaluation"], track)
        if port_correct is None:
            acc["port"]["skipped"] += 1
        else:
            acc["port"]["total"] += 1
            if port_correct:
                acc["port"]["acc"] += 1

        # Locality - Audio
        for j, loc_audio_eval in enumerate(
            item["locality_audio_evaluation"]["evaluations"]
        ):
            target_j = (j + 1) if (track == "Gender" and j > 0) else j
            if loc_audio_eval["skipped"]:
                acc["loc"]["audio"][target_j]["skipped"] += 1
            else:
                acc["loc"]["audio"][target_j]["total"] += 1
                if loc_audio_eval["consistent"]:
                    acc["loc"]["audio"][target_j]["acc"] += 1

        # Locality - Text
        loc_text_eval = item["locality_text_evaluation"]
        if loc_text_eval["evaluations"][0]["skipped"]:
            acc["loc"]["text"]["skipped"] += 1
        else:
            acc["loc"]["text"]["total"] += 1
            if loc_text_eval["evaluations"][0]["consistent"]:
                acc["loc"]["text"]["acc"] += 1
    return acc


def main(input_file, require_pre_edit_correctness=False):

    acc = calculate_accuracy(
        input_file, require_pre_edit_correctness=require_pre_edit_correctness
    )
    print("\n" + "=" * 50 + f"\nResult of {input_file}:")

    outputs = []
    is_gender = "Gender" in input_file

    # Reliability
    rel_acc = (
        0.0
        if acc["rel"]["total"] == 0
        else acc["rel"]["acc"] / acc["rel"]["total"] * 100.0
    )
    print(f"- Reliability: {rel_acc:.2f} ({acc['rel']['acc']} / {acc['rel']['total']})")
    outputs.append(rel_acc)

    # Generality
    gen_all_acc = (
        0.0
        if sum(g["total"] for g in acc["gen"]) == 0
        else sum(g["acc"] for g in acc["gen"])
        / sum(g["total"] for g in acc["gen"])
        * 100.0
    )
    outputs.append(gen_all_acc)
    print(
        f"- Generality (Overall): {gen_all_acc:.2f} ({sum(g['acc'] for g in acc['gen'])} / {sum(g['total'] for g in acc['gen'])})"
    )
    for j, gen in enumerate(acc["gen"]):
        gen_acc = 0.0 if gen["total"] == 0 else gen["acc"] / gen["total"] * 100.0
        outputs.append(gen_acc)
        print(f"  - Type {j+1}: {gen_acc:.2f} ({gen['acc']} / {gen['total']})")

    # Audio Locality
    audio_loc_all_acc = (
        0.0
        if sum(a["total"] for a in acc["loc"]["audio"]) == 0
        else sum(a["acc"] for a in acc["loc"]["audio"])
        / sum(a["total"] for a in acc["loc"]["audio"])
        * 100.0
    )
    outputs.append(audio_loc_all_acc)
    print(
        f"- Audio Locality (Overall): {audio_loc_all_acc:.2f} ({sum(a['acc'] for a in acc['loc']['audio'])} / {sum(a['total'] for a in acc['loc']['audio'])})"
    )
    
    for j, loc_audio in enumerate(acc["loc"]["audio"]):
        if loc_audio["total"] == 0:
            if is_gender and j == 1:
                outputs.append("N/A")
            else:
                outputs.append(0.0)
                print(f"  - Type {j + 1}: 0.00 (0 / 0)")
        else:
            loc_audio_acc = loc_audio["acc"] / loc_audio["total"] * 100.0
            outputs.append(loc_audio_acc)
            print(
                f"  - Type {j + 1}: {loc_audio_acc:.2f} ({loc_audio['acc']} / {loc_audio['total']})"
            )

    # Text Locality
    loc_text_acc = (
        0.0
        if acc["loc"]["text"]["total"] == 0
        else acc["loc"]["text"]["acc"] / acc["loc"]["text"]["total"] * 100.0
    )
    outputs.append(loc_text_acc)
    print(
        f"- Text Locality: {loc_text_acc:.2f} ({acc['loc']['text']['acc']} / {acc['loc']['text']['total']})"
    )

    # Portability
    port_acc = (
        0.0
        if acc["port"]["total"] == 0
        else acc["port"]["acc"] / acc["port"]["total"] * 100.0
    )
    outputs.append(port_acc)
    print(
        f"- Portability: {port_acc:.2f} ({acc['port']['acc']} / {acc['port']['total']})"
    )

    print()
    print("Output values (for easy copy-paste to Sheet):")
    print(
        "\t".join(
            f"{value:.2f}" if isinstance(value, float) else str(value)
            for value in outputs
        )
    )

    return outputs, acc


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--input_file",
        "-i",
        type=str,
        required=True,
        help="Path to the input JSON file or directory containing evaluation results.",
    )
    parser.add_argument(
        "--require-pre-edit-correctness",
        action="store_true",
        help="Whether to only calculate accuracy for items where the pre-edit response is correct.",
    )
    args = parser.parse_args()

    # if is a file:
    if os.path.isfile(args.input_file):
        main(
            args.input_file,
            require_pre_edit_correctness=args.require_pre_edit_correctness,
        )
    # if is a directory:

    elif os.path.isdir(args.input_file):
        all_outputs = []
        all_accs = []
        all_filenames = sorted(
            [
                filename
                for filename in os.listdir(args.input_file)
                if filename.endswith(".json")
            ]
        )
        for filename in all_filenames:
            input_path = os.path.join(args.input_file, filename)
            outputs, acc = main(
                input_path,
                require_pre_edit_correctness=args.require_pre_edit_correctness,
            )
            all_outputs.append(outputs)
            all_accs.append(acc)

        print("\n----------------\nSummary of all files:")
        all_files_output_strs = []
        for filename, outputs in zip(all_filenames, all_outputs):
            output_str = "\t".join(
                f"{value:.2f}" if isinstance(value, float) else str(value)
                for value in outputs
            )
            print(f"{filename}:\n{output_str}")
            all_files_output_strs.append(output_str)

        # average each column
        print("\n----------------\nAverage across all files:")
        total_acc = {
            "rel": {"acc": 0, "total": 0},
            "gen": [{"acc": 0, "total": 0} for _ in range(3)],
            "port": {"acc": 0, "total": 0},
            "loc": {
                "audio": [{"acc": 0, "total": 0} for _ in range(4)],
                "text": {"acc": 0, "total": 0},
            },
        }

        for acc in all_accs:
            total_acc["rel"]["acc"] += acc["rel"]["acc"]
            total_acc["rel"]["total"] += acc["rel"]["total"]
            
            for j in range(3):
                total_acc["gen"][j]["acc"] += acc["gen"][j]["acc"]
                total_acc["gen"][j]["total"] += acc["gen"][j]["total"]
                
            total_acc["port"]["acc"] += acc["port"]["acc"]
            total_acc["port"]["total"] += acc["port"]["total"]
            
            for j in range(4):
                total_acc["loc"]["audio"][j]["acc"] += acc["loc"]["audio"][j]["acc"]
                total_acc["loc"]["audio"][j]["total"] += acc["loc"]["audio"][j]["total"]
                
            total_acc["loc"]["text"]["acc"] += acc["loc"]["text"]["acc"]
            total_acc["loc"]["text"]["total"] += acc["loc"]["text"]["total"]

        print("\n" + "=" * 50 + "\nAverage Result:")
        avg_outputs = []
        
        # Reliability
        rel_acc = 0.0 if total_acc["rel"]["total"] == 0 else total_acc["rel"]["acc"] / total_acc["rel"]["total"] * 100.0
        print(f"- Reliability: {rel_acc:.2f} ({total_acc['rel']['acc']} / {total_acc['rel']['total']})")
        avg_outputs.append(rel_acc)
        
        # Generality Overall
        gen_acc_sum = sum(g["acc"] for g in total_acc["gen"])
        gen_total_sum = sum(g["total"] for g in total_acc["gen"])
        gen_all_acc = 0.0 if gen_total_sum == 0 else gen_acc_sum / gen_total_sum * 100.0
        avg_outputs.append(gen_all_acc)
        print(f"- Generality (Overall): {gen_all_acc:.2f} ({gen_acc_sum} / {gen_total_sum})")
        
        # Generality Types
        for j in range(3):
            g_acc = 0.0 if total_acc["gen"][j]["total"] == 0 else total_acc["gen"][j]["acc"] / total_acc["gen"][j]["total"] * 100.0
            avg_outputs.append(g_acc)
            print(f"  - Type {j+1}: {g_acc:.2f} ({total_acc['gen'][j]['acc']} / {total_acc['gen'][j]['total']})")
            
        # Audio Locality Overall
        audio_loc_acc_sum = sum(a["acc"] for a in total_acc["loc"]["audio"])
        audio_loc_total_sum = sum(a["total"] for a in total_acc["loc"]["audio"])
        audio_loc_all_acc = 0.0 if audio_loc_total_sum == 0 else audio_loc_acc_sum / audio_loc_total_sum * 100.0
        avg_outputs.append(audio_loc_all_acc)
        print(f"- Audio Locality (Overall): {audio_loc_all_acc:.2f} ({audio_loc_acc_sum} / {audio_loc_total_sum})")
        
        # Audio Locality Types
        for j in range(4):
            if total_acc["loc"]["audio"][j]["total"] == 0:
                if j == 1:
                    avg_outputs.append("N/A")
                else:
                    avg_outputs.append(0.0)
                    print(f"  - Type {j + 1}: 0.00 (0 / 0)")
            else:
                a_acc = total_acc["loc"]["audio"][j]["acc"] / total_acc["loc"]["audio"][j]["total"] * 100.0
                avg_outputs.append(a_acc)
                print(f"  - Type {j + 1}: {a_acc:.2f} ({total_acc['loc']['audio'][j]['acc']} / {total_acc['loc']['audio'][j]['total']})")
                
        # Text Locality
        text_loc_acc = 0.0 if total_acc["loc"]["text"]["total"] == 0 else total_acc["loc"]["text"]["acc"] / total_acc["loc"]["text"]["total"] * 100.0
        avg_outputs.append(text_loc_acc)
        print(f"- Text Locality: {text_loc_acc:.2f} ({total_acc['loc']['text']['acc']} / {total_acc['loc']['text']['total']})")
        
        # Portability
        port_acc = 0.0 if total_acc["port"]["total"] == 0 else total_acc["port"]["acc"] / total_acc["port"]["total"] * 100.0
        avg_outputs.append(port_acc)
        print(f"- Portability: {port_acc:.2f} ({total_acc['port']['acc']} / {total_acc['port']['total']})")

        print()
        print("Output values (for easy copy-paste to Sheet):")
        avg_output_str = "\t".join(
            f"{value:.2f}" if isinstance(value, float) else str(value)
            for value in avg_outputs
        )
        print(avg_output_str)

        print(f"----------------")
        print(f"Easy paste. Average, {', '.join(all_filenames)}:")
        print(avg_output_str)
        for output_strs in all_files_output_strs:
            print(output_strs)

    else:
        raise ValueError(
            f"Input path {args.input_file} is neither a file nor a directory."
        )

    print("-" * 50)