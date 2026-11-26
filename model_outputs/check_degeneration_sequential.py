#!/usr/bin/env python3
"""
Check for degenerate (repetitive pattern) outputs in evaluated results.
Follows the same calculation method as compute_sequential_gap_scores.py
"""

import json
import re
import argparse
from typing import Any, Dict, List
from collections import defaultdict


def check_degeneration(text: str, min_repeat_length: int = 3, min_repeats: int = 3) -> bool:
    """
    Check if a string contains repetitive patterns indicating model degeneration.
    """
    if not text or not isinstance(text, str):
        return False

    text = text.strip()
    if len(text) < min_repeat_length * min_repeats:
        return False

    pattern = rf"(.{{{min_repeat_length},}}?)\1{{{min_repeats - 1},}}"
    return bool(re.search(pattern, text, re.DOTALL | re.IGNORECASE))


def load_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_counts_for_step(cumulative_step_items: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Compute per-edit item counts for a given step (same as compute_sequential_gap_scores.py)."""
    s = len(cumulative_step_items)
    rel_avail: List[bool] = [False] * s
    port_avail: List[bool] = [False] * s
    gen_counts: List[int] = [0] * s
    loc_a_counts: List[int] = [0] * s
    loc_t_counts: List[int] = [0] * s

    for i in range(s):
        res = cumulative_step_items[i] or {}

        # Reliability availability
        rel_avail[i] = bool(res.get('reliability_pred'))

        # Portability availability
        port_avail[i] = bool(res.get('portability_pred'))

        # Generality item counts
        preds = res.get('generality_preds', []) or []
        gen_counts[i] = len(preds)

        # Locality counts
        loc_a_counts[i] = len(res.get('locality_audio_outputs', []) or [])
        loc_t_counts[i] = len(res.get('locality_text_outputs', []) or [])

    return {
        'rel_avail': rel_avail,
        'port_avail': port_avail,
        'gen_counts': gen_counts,
        'loc_a_counts': loc_a_counts,
        'loc_t_counts': loc_t_counts,
    }


def cumsum(arr: List[int]) -> List[int]:
    total = 0
    out: List[int] = []
    for v in arr:
        total += int(v)
        out.append(total)
    return out


def analyze_sequential_results(
    evaluated_file: str,
    raw_results_file: str,
    max_gap: int = 5,
    first_n_base_edits: int = 5,
) -> Dict[str, Any]:
    """
    Analyze sequential evaluation results for degeneration.
    Follows the exact same method as compute_sequential_gap_scores.py
    """

    evaluated = load_json(evaluated_file)
    raw = load_json(raw_results_file)

    # Build raw grouped by group_index
    raw_grouped: Dict[int, List[Dict[str, Any]]] = {}
    for step in raw.get('results', []):
        gi = int(step.get('group_index', 0))
        raw_grouped.setdefault(gi, []).append(step)
    for gi in raw_grouped:
        raw_grouped[gi].sort(key=lambda s: s.get('num_edits_applied', s.get('edit_index_in_group', 0) + 1))

    # Prepare per-gap accumulators
    gaps = list(range(0, max_gap + 1))
    acc: Dict[int, Dict[str, Dict[str, int]]] = {
        k: {
            'reliability': {'total': 0, 'degenerate': 0},
            'generality': {'total': 0, 'degenerate': 0},
            'portability': {'total': 0, 'degenerate': 0},
            'locality_audio': {'total': 0, 'degenerate': 0},
            'locality_text': {'total': 0, 'degenerate': 0},
        }
        for k in gaps
    }

    # Map evaluated groups by group_index
    evaluated_groups = evaluated.get('groups', []) or []
    eval_by_gi: Dict[int, Dict[str, Any]] = {int(g.get('group_index', idx)): g for idx, g in enumerate(evaluated_groups)}

    group_size = 10  # Default group size

    for gi, eval_group in eval_by_gi.items():
        steps_eval = eval_group.get('steps', []) or []
        raw_steps = raw_grouped.get(gi, [])[:group_size]

        S = min(len(steps_eval), len(raw_steps))
        if S == 0:
            continue

        for s_idx in range(S):
            eval_details = steps_eval[s_idx].get('details', {}) or {}
            raw_step = raw_steps[s_idx]
            cumulative_items: List[Dict[str, Any]] = raw_step.get('cumulative_evaluations', []) or []

            counts = compute_counts_for_step(cumulative_items)

            # Fetch evaluated arrays for this step
            rel_evals = eval_details.get('reliability', []) or []
            gen_evals = eval_details.get('generality', []) or []
            port_evals = eval_details.get('portability', []) or []
            loc_a_evals = eval_details.get('locality_audio', []) or []
            loc_t_evals = eval_details.get('locality_text', []) or []

            # Precompute cumulative sums for index mapping
            rel_pos = cumsum(counts['rel_avail'])
            port_pos = cumsum(counts['port_avail'])
            gen_pos = cumsum(counts['gen_counts'])
            loc_a_pos = cumsum(counts['loc_a_counts'])
            loc_t_pos = cumsum(counts['loc_t_counts'])

            s = s_idx + 1
            # Iterate edits e_i within this step but restrict to the first N base edits
            for i_idx in range(min(s, first_n_base_edits)):
                k = s - (i_idx + 1)  # gap
                if k < 0 or k > max_gap:
                    continue

                # Reliability
                if counts['rel_avail'][i_idx]:
                    j = rel_pos[i_idx] - 1
                    if 0 <= j < len(rel_evals):
                        item = rel_evals[j]
                        if not item.get('skipped'):
                            acc[k]['reliability']['total'] += 1
                            response = item.get('model_response', '')
                            if check_degeneration(response):
                                acc[k]['reliability']['degenerate'] += 1

                # Portability
                if counts['port_avail'][i_idx]:
                    j = port_pos[i_idx] - 1
                    if 0 <= j < len(port_evals):
                        item = port_evals[j]
                        if not item.get('skipped'):
                            acc[k]['portability']['total'] += 1
                            response = item.get('model_response', '')
                            if check_degeneration(response):
                                acc[k]['portability']['degenerate'] += 1

                # Generality
                gcount = counts['gen_counts'][i_idx]
                if gcount > 0:
                    j_end = gen_pos[i_idx]
                    j_start = j_end - gcount
                    j_start = max(0, j_start)
                    j_end = min(len(gen_evals), j_end)
                    if j_start < j_end:
                        seg = gen_evals[j_start:j_end]
                        for it in seg:
                            if it.get('skipped'):
                                continue
                            acc[k]['generality']['total'] += 1
                            response = it.get('model_response', '')
                            if check_degeneration(response):
                                acc[k]['generality']['degenerate'] += 1

                # Locality audio
                acount = counts['loc_a_counts'][i_idx]
                if acount > 0:
                    j_end = loc_a_pos[i_idx]
                    j_start = j_end - acount
                    j_start = max(0, j_start)
                    j_end = min(len(loc_a_evals), j_end)
                    if j_start < j_end:
                        seg = loc_a_evals[j_start:j_end]
                        for it in seg:
                            if it.get('skipped'):
                                continue
                            acc[k]['locality_audio']['total'] += 1
                            new_output = it.get('new_output', '')
                            if check_degeneration(new_output):
                                acc[k]['locality_audio']['degenerate'] += 1

                # Locality text
                tcount = counts['loc_t_counts'][i_idx]
                if tcount > 0:
                    j_end = loc_t_pos[i_idx]
                    j_start = j_end - tcount
                    j_start = max(0, j_start)
                    j_end = min(len(loc_t_evals), j_end)
                    if j_start < j_end:
                        seg = loc_t_evals[j_start:j_end]
                        for it in seg:
                            if it.get('skipped'):
                                continue
                            acc[k]['locality_text']['total'] += 1
                            new_output = it.get('new_output', '')
                            if check_degeneration(new_output):
                                acc[k]['locality_text']['degenerate'] += 1

    return {'per_gap': acc}


def print_report(stats: Dict[str, Any], max_gap: int = 5) -> None:
    """Print a formatted report of degeneration statistics."""

    print("\n" + "=" * 60)
    print(f"DEGENERATION ANALYSIS REPORT (Gap 0-{max_gap})")
    print("=" * 60)

    per_gap = stats['per_gap']
    metrics = ['reliability', 'generality', 'portability', 'locality_audio', 'locality_text']

    # Sum up gap 0 to max_gap
    summed: Dict[str, Dict[str, int]] = {m: {'total': 0, 'degenerate': 0} for m in metrics}

    for gap in range(0, max_gap + 1):
        if gap in per_gap:
            gap_data = per_gap[gap]
            for m in metrics:
                summed[m]['total'] += gap_data[m]['total']
                summed[m]['degenerate'] += gap_data[m]['degenerate']

    print(f"\n--- Summed Statistics (Gap 0-{max_gap}) ---")
    for metric in metrics:
        total = summed[metric]['total']
        degen = summed[metric]['degenerate']
        rate = (degen / total * 100) if total > 0 else 0
        print(f"{metric:20s}: {degen:5d} / {total:5d} ({rate:5.2f}% degenerate)")

    # Overall statistics
    overall_total = sum(summed[m]['total'] for m in metrics)
    overall_degen = sum(summed[m]['degenerate'] for m in metrics)
    overall_rate = (overall_degen / overall_total * 100) if overall_total > 0 else 0
    print("-" * 50)
    print(f"{'OVERALL':20s}: {overall_degen:5d} / {overall_total:5d} ({overall_rate:5.2f}% degenerate)")


def main():
    parser = argparse.ArgumentParser(description="Check for degenerate outputs in sequential evaluated results")
    parser.add_argument("--evaluated_file", "-e", type=str, required=False, default="./results_eval/evaluated_results_sequential_af3_wise.json",
                       help="Path to evaluated results JSON file (from llm_evaluator_sequential.py)")
    parser.add_argument("--raw_results_file", "-r", type=str, required=False, default="results/unke_af3_sequential_edit_results_20260127_064757.json",
                       help="Path to raw sequential results JSON file")
    parser.add_argument("--max_gap", type=int, default=5,
                       help="Maximum gap to consider (default: 5)")
    parser.add_argument("--first_n_base_edits", type=int, default=5,
                       help="Only consider first N base edits per group (default: 5)")
    parser.add_argument("--output_file", "-o", type=str, default=None,
                       help="Optional path to save analysis results as JSON")
    args = parser.parse_args()

    print(f"Loading evaluated results from {args.evaluated_file}...")
    print(f"Loading raw results from {args.raw_results_file}...")

    stats = analyze_sequential_results(
        args.evaluated_file,
        args.raw_results_file,
        max_gap=args.max_gap,
        first_n_base_edits=args.first_n_base_edits,
    )

    print_report(stats, max_gap=args.max_gap)

    if args.output_file:
        with open(args.output_file, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"\nSaved analysis to {args.output_file}")


if __name__ == "__main__":
    main()
