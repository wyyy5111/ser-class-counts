# Class Counts Can Reverse Model Rankings in Speech Emotion Recognition

If a speaker reads one sentence in six emotional conditions, a classifier can use the fact that each label occurs once. Would the same acoustic model win if it had to label the recordings one at a time?

The experiment keeps acoustic scores fixed within each model and compares three decisions. Independent classification processes one recording at a time. Speaker assignment uses a quota of 50 for each emotion across 300 recordings. Prompt assignment uses a quota of one per emotion within each sentence. All test speakers are held out.

## Run the checks

Use Python 3.13. The numerical checks use only NumPy, SciPy, the included summaries and simulated inputs. The full analysis environment also supports plotting. From the repository root run

~~~sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r analysis/requirements.txt
.venv/bin/python reproduce.py
~~~

Alternatively run `uv run --python 3.13 --with-requirements analysis/requirements.txt python reproduce.py`. On Windows the virtual environment interpreter is `.venv\Scripts\python.exe`. Run without the -O flag so that mathematical checks are active.

The first test uses two invented score matrices with three classes. A gets two correct in isolation and one under assignment. B gets one in isolation and all three under assignment. Further tests compare exact and penalized assignment with exhaustive search, and check invariance to shared class offsets on synthetic data. These examples exercise the decoder independently of the empirical results.

## Check the main comparison

The script reads [the fold summaries](results/decoding.csv) and [matched block results](results/matched.csv), aligns the two models by held-out speaker, and subtracts temporal-only UAR from UAR with the moment branch. UAR is unweighted average recall. Both models in this ablation were trained without temporal resampling.

| CASIA decision | Without moments (%) | With moments (%) | Difference (pp) | Speakers improving |
|---|---:|---:|---:|---:|
| Independent | 59.50 | 53.83 | −5.67 | 0/4 |
| 50 prompts | 67.17 | 71.25 | +4.08 | 3/4 |
| 10 prompts | 67.75 | 70.88 | +3.12 | 3/4 |
| 5 prompts | 68.32 | 71.74 | +3.41 | 4/4 |
| 1 prompt | 77.33 | 83.92 | +6.58 | 4/4 |

Differences use unrounded values. Intermediate block sizes use 100 matched partitions per speaker. The script prints every size for both corpora, checks pair and prompt transitions and ends with a PASS message. The 100 partitions measure variation in grouping of the same recordings. They do not add 100 independent samples.

## Figures and full analysis

Run `.venv/bin/python analysis/figures.py` to write five vector PDFs and editable SVGs under `rendered/`. The script uses regular Times New Roman. Set `TIMES_TTF` to its local TTF file if needed. The numerical checks work without this typeface.

[Training and data access](training/README.md) describes how to obtain the three corpora and model files, train the acoustic heads, and compute new tables. [Results and analysis map](RESULTS.md) connects the article to each CSV. The public summaries support a check of the reported contrasts. Independent reruns of feature extraction, training and individual assignments require separate corpus access. No recordings, file identifiers, speaker names, per-recording labels, local score files or weights are included.
