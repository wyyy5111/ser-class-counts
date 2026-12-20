# Results and analysis map

The CSVs contain model evaluation summaries. Each fold is an ordinal outer test split within a corpus, with no lookup table to original speaker identifiers. The main analysis comprises 10 BodEMODB and 4 CASIA speakers. Each contributes 50 complete six-take prompts. The separate EMO-DB assessment uses 10 speakers. The statistical unit is a held-out speaker.

| Material | Summary inputs | What to check |
|---|---|---|
| Acoustic scoring | acoustic.csv, layer_probe.csv | Fold means, standard deviations, individual layers and concatenation |
| Decision rules | decoding.csv, center.csv, by_head.csv | Independent, speaker-wide, sentence-level and centered scores |
| Matched partitions | controls.csv, matched.csv | Group-size comparisons for the resampled head and the two non-resampled heads |
| Pairwise analysis | ordering.csv, transitions.csv | Reference ordering, exact prompts and paired gains or losses |
| Stress tests | subsets.csv, relax.csv, negative.csv | Missing renditions, repeated-label penalty and random regrouping |

All means are unweighted across speakers. Recall and accuracy use percentages except for the fractions in layer_probe.csv. In decoding.csv, fixed and broken count recordings corrected or newly misclassified by prompt assignment relative to independent prediction. In ordering.csv, all_pairs counts prompts with all 15 reference margins positive. In transitions.csv, the two models share exactly the same held-out utterances. Deltas count correct classifications gained after adding the moment branch.

## Configuration names

- token_transformer uses Whisper alone.
- fused_all combines the two encoders with temporal and moment branches.
- fused_all_nostats omits the moment branch.
- fused_all_nocmvn bypasses the temporal normalization gate.
- fused_all_warp adds training-time temporal resampling to fused_all.

## Implementation

1. [Training](training/README.md) creates a local manifest, frozen features and saved scores for each held-out group. Seed 0 is used for the fitted head.
2. [Reanalysis](analysis/reanalyse.py) checks split membership and metrics. It runs the exact and penalized decoders in [decisions.py](analysis/decisions.py) on saved scores.
3. [Group controls](analysis/group_controls.py) keeps complete prompts together in the primary matched partitions. The separate retrospective different-sentence diagnostic uses labels to build balanced groups. It cannot estimate recognition performance with unknown labels.
4. [Pair analysis](analysis/ordering.py) uses labels only after forming groups and decoding. [Summarization](analysis/summarize.py) retains fold and corpus metrics. [Paired contrasts](analysis/contrasts.py) uses the same held-out units for both models.
5. [Plotting](analysis/figures.py) draws the architecture and all result panels. Figure 1 uses a schematic permutation. Figure 4 shows observed speaker ranges, without inferential intervals.
