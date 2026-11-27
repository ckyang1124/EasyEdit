# Does acoustic similarity predict Intra-Loc entanglement? (ARR Oct 2026 rebuttal)

Intra-Loc entanglement means that, after an edit, the model answers a probe
of another concept in the same category with the edit target (e.g. edit
cow→cat, probe frog, model answers "cat"). For every edit instance, we test whether the acoustic similarity
between the edited (reliability) clip and its Intra-Loc probe clip predicts
entanglement. No editing is re-run; everything comes from the existing
`model_outputs/*/single/eval_result_202601` files.

## Pipeline

```bash
PY=/work/b10902133/miniconda3/envs/lalmke-phi4/bin/python
$PY build_pair_table.py                  # one row per probe; reproduces audio_loc_entanglement.csv (LMT/PCT, 6/6 cells)
./run_embed.sh                           # each LALM's own audio encoder, 1,139 clips (≈5 min on 1×H100)
$PY analyze_entanglement_vs_acoustic.py  # -> outputs/auc_summary.csv
```

* Similarity is the **raw cosine** (no centring) between the reliability-clip
  and Intra-Loc-clip embeddings, each mean-pooled over the clip's valid frames.
  * DeSTA2.5: Whisper-large-v3 run exactly as DeSTA2.5 does (30 s window, no
    mask), using the four layers its connector reads (7, 15, 23, 31, before
    the final layer norm). Each layer is L2-normalised and concatenated, so
    the similarity is the mean of the four per-layer cosines.
  * Qwen2-Audio / AF3: last hidden state of their own audio towers, with the
    same padding mask as at inference. Both were checked to be identical
    (max abs diff 0) to the audio-tower output inside the model's own forward;
    DeSTA2.5's four layers were checked against HF Whisper's hidden states.
* Outcome is the paper's entangled flag (Intra-Loc judged inconsistent **and**
  output == edited reliability output), over all 300 probes per attribute.
* **AUC** = P(similarity of a random entangled probe > that of a random
  non-entangled probe). 0.5 means no relation; > 0.5 means acoustically
  closer probes are entangled more often.
* "ALL" is stratified: probes are only compared within the same attribute.
  The 95% CI comes from a within-attribute bootstrap (2,000 resamples), and p
  from a within-attribute label permutation (2,000), two-sided around 0.5.
* Methods: LMT (backbone, last LLM layer) and PCT (audio-side connector).
  Gender has no Intra-Loc probe.

## Results

| Model | Method | Animal | Emotion | Language | ALL [95% CI] |
|---|---|---|---|---|---|
| DeSTA2.5 | LMT | 0.53 | 0.48 | 0.52 | 0.52 [0.47, 0.56] |
| Qwen2-Audio | LMT | 0.53 | 0.46 | 0.46 | 0.48 [0.43, 0.54] |
| AF3 | LMT | 0.46 | 0.46 | 0.49 | 0.47 [0.42, 0.51] |
| DeSTA2.5 | PCT | **0.59** | **0.70** | 0.56 | **0.63 [0.58, 0.68]** |
| Qwen2-Audio | PCT | n/a¹ | **0.71** | **0.78** | **0.74 [0.69, 0.80]** |
| AF3 | PCT | n/a¹ | **0.65** | **0.60** | **0.61 [0.55, 0.67]** |

Bold: p < 0.05. ¹ Only 1 (Qwen) or 2 (AF3) entangled probes, too few for an AUC.
Full numbers, including n_entangled, CI and p for every cell, are in
`outputs/auc_summary.csv`.

## Reading

* **LMT (backbone):** AUC ≈ 0.5 in every model and attribute, and every CI
  contains 0.5. Whether a probe is entangled does not depend on how similar
  it sounds to the edited clip, which fits category-level association. This
  holds although the fraction of entangled probes among all Intra-Loc probes
  differs widely (AF3 27%, DeSTA 82%, Qwen 89%), so it is not just a ceiling
  effect. Note: the paper's Intra-Loc entanglement rate divides by Intra-Loc
  failures instead (LMT: 90.04 / 97.89 / 99.75).
* **PCT (audio-side):** AUC 0.61–0.74 in all three models (CI excludes 0.5).
  So this measure does detect acoustic spillover when it exists. That makes
  the null result for LMT informative rather than a failure to measure.
* **Caveats.** A flat relation could still come from an edit strong enough to
  overwrite the whole category, so present this as supporting, not decisive,
  evidence. UnKE, WISE, KE and MEND are not included.

## Files

* `outputs/pair_table.csv`: one row per probe (model, method, attr, src, tgt,
  probe, clip paths, entangled flag).
* `outputs/emb/<model>.npz`: clip embeddings (not in git; regenerate with
  `./run_embed.sh`).
* `outputs/auc_summary.csv`: AUC, 95% CI and p for every cell.
