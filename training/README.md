# Reproduce the acoustic models

The included summaries support direct checks of the decision comparisons. These instructions start from the original speech. The heads were fitted with seed 0. Floating-point kernels, model revisions and corpus releases may change the resulting scores.

## Local inputs

Use a new working directory outside the repository. Set SERLOSO_ROOT to that directory. Use only recordings and weights that you are entitled to access. Put the files below directly under that directory. Preserve case and the original WAV stems. Each corpus folder must contain only the analysis subset.

| Folder | Layout and inclusion |
|---|---|
| BodEMODB | One level of speaker folders with 3,000 WAV files in total. Each stem contains the speaker number and sex, sentence number and the two-letter emotion code. See the [corpus description](https://doi.org/10.1016/j.knosys.2024.112499) and request access from the originating group. |
| CASIA | Four speaker folders, each with angry, fear, happy, neutral, sad and surprise subfolders. Retain only 201.wav through 250.wav in each. The [resource record](https://shachi.org/resources/27) identifies the source corpus. |
| EmoDB | One subfolder for each of anger, boredom, disgust, fear, happiness, neutral and sadness with the original [EMO-DB](https://zenodo.org/records/7447302) filenames. Expect 535 files. |
| Whisper Large-v3 | Complete local checkpoint and processor files for [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3). |
| models/wavlm-large | Complete checkpoint and feature extractor for [WavLM Large](https://huggingface.co/microsoft/wavlm-large). |

The canonical label maps are in `serloso/config.py` and the filename parsers in `serloso/manifest.py`. Use the complete 535-recording EMO-DB sample with the original file stems. Construct speaker folds from those stems. The fixed split distributed by some providers is not used here.

## Run from this directory

Use a fresh Python environment with a PyTorch build suitable for your hardware. The manifest script writes to the outputs folder under the chosen root. Use a fresh root to prevent reuse of caches from other extraction or split settings. The environment in this folder lists training dependencies. The pinned packages in `../analysis/requirements.txt` apply to numerical analysis.

```sh
export SERLOSO_ROOT="/path/to/licensed/working-directory"
export PYTHONPATH="$PWD"
python -m pip install -r requirements.txt
python -m serloso.manifest
python scripts/extract_features.py --batch-size 1
python scripts/extract_wavlm.py --batch-size 1
python scripts/layer_probe.py --datasets EmoDB
python scripts/run_all.py --exps fused_all_warp --datasets BodEMODB CASIA EmoDB --epochs 100 --seeds 0
python scripts/run_all.py --exps fused_all token_transformer fused_all_nostats fused_all_nocmvn --datasets BodEMODB CASIA --epochs 100 --seeds 0
```

Expect 4,735 distinct recordings, including 4,200 in the two parallel corpora. There are 80 configuration/fold combinations. Feature extraction uses batch size 1. The EMO-DB ridge probe is separate from the neural heads. Use a fresh output directory for that probe because it appends to an existing file.

## From local model outputs to the figures

Return to the repository root in a shell with SERLOSO_ROOT set and the analysis environment activated. Choose fresh, empty destinations for these steps.

~~~sh
python analysis/reanalyse.py --outputs "$SERLOSO_ROOT/outputs" --dest "$SERLOSO_ROOT/tables"
python analysis/summarize.py --tables "$SERLOSO_ROOT/tables" --probe "$SERLOSO_ROOT/outputs/tables/layer_probe.csv" --dest "$SERLOSO_ROOT/summaries"
SER_RESULTS="$SERLOSO_ROOT/summaries" SER_ARTWORK="$SERLOSO_ROOT/figures" python analysis/figures.py
~~~

The reference files under results remain unchanged. The first analysis command checks held-out identifiers, fitting and validation sets, the recorded metrics and exact assignment. Repeated partitions preserve complete prompts and pair both models by matching the original test order and the random seed within each fold. The separate negative control shuffles individual recordings.

The EMO-DB public record is [Berlin EmoDB, Burkhardt et al.](https://doi.org/10.5281/zenodo.7447302). The corpus collection is described in [A Database of German Emotional Speech](https://doi.org/10.21437/Interspeech.2005-446).
