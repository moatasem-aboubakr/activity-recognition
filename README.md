# Smartphone activity recognition

DSAI 308 · Moatasem Elgharbawy · 202400993

A 2.56-second waist-mounted phone recording maps to walking, going upstairs, going downstairs, sitting, standing or lying. The study excludes transitions.

[Report](output/pdf/report.pdf) · [Slides](output/pdf/slides.pdf) · [Individual contribution](CONTRIBUTION.md)

| Model | Parameters | Test macro F1 (%) | Forward time (ms) |
|---|---:|---:|---:|
| Logistic regression | 114 | 95.33 | 0.152 |
| LSTM | 40,134 | 99.44 ± 0.06 | 0.404 |
| GRU | 41,622 | 99.28 ± 0.53 | 0.440 |
| TCN | 39,750 | 99.27 ± 0.36 | 0.840 |

The LSTM led on validation. Neural results show the mean and sample SD across seeds 17, 42 and 73. The five test participants contributed 1,751 overlapping windows. Timings average batch-one medians on an RTX 5090 Laptop GPU. The deterministic baseline includes feature extraction.

## Install and demonstrate

Use 64-bit Python 3.13 in a virtual environment. For CUDA 12.8, install the GPU wheel before the remaining packages. Skip the first command for a default PyTorch installation.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python predict.py sample.csv
python predict.py sample.csv --model LSTM --seed 17
```

The included checkpoints run offline on CPU. All three predict **walking** for the example. Replace `sample.csv` with 128 rows at 50 Hz, no header, in order `ax,ay,az,gx,gy,gz`. Use g and rad/s. The softmax score is uncalibrated.

## Reproduce

Run these commands from the repository root. The separate working directory preserves the submitted results. Training and evaluation refuse to overwrite a completed test run.

```sh
mkdir reproduction
cd reproduction
python ../prepare.py
python ../train.py
python ../evaluate.py
python ../audit.py
python ../figures.py
```

- Preparation verifies the UCI archive and windows training and validation users separately. Split seed 308 gives 21/4/5 people. If needed, place the original ZIP at `data/hapt.zip` in the run directory.
- Training uses CUDA when available. Each input variant receives six settings per model, two shorter lengths, a pooling ablation and a noise experiment, each with three seeds. Selection uses validation macro F1 only. The two variants share raw measurements and differ in the internal motion transform.
- Evaluation verifies the selected weights, fits the baseline, then processes the test users. The audit checks intervals, split overlap, scaler statistics, budgets, checkpoints and metrics. Hardware and library changes can affect scores and timings.

To check the submitted results without retraining, run `python audit.py` from the root. It downloads data when needed. See [runs](results/motion/runs.csv), [selection](results/selection.json), [per-seed scores](results/test.json) and [predictions](results/predictions.csv). Class indices follow the order above, starting at zero.

## Data

J. Reyes-Ortiz, D. Anguita, L. Oneto and X. Parra, [UCI HAPT](https://doi.org/10.24432/C54G7M), 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only raw signals and annotations are used. The demo CSV is a reformatted excerpt from validation user 3, experiment 5, zero-based start 8687. The full archive stays local.
