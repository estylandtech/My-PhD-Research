# Benchmark leakage and spelling robustness in Twi text classification

Code, settings and stored predictions for the paper by C. Y. Azameti and P. K. Mensah.

## Setup

Python 3.13. The versions in `requirements.txt` are the ones used in the paper.

    python -m venv venv
    venv/bin/pip install -r requirements.txt      # Windows: venv\Scripts\pip

Run the commands below from this folder with that environment's Python.

## Steps

| Step | Command | Result |
|---|---|---|
| 1. Data (optional, `data.csv` is included) | `git clone https://github.com/afrisenti-semeval/afrisent-semeval-2023` then `python prepare_data.py afrisent-semeval-2023/data/twi data.csv` | `data.csv`, 4,818 tweets |
| 2. Audit (Section 5.1) | `python audit.py data.csv` | duplicate, overlap, label-conflict and spelling counts |
| 3. Experiments (optional, `out/` is included; about 20 min on 2 cores) | `python run_experiments.py data.csv out` | test predictions for every condition and corruption draw |
| 4. Tables 3 to 10 | `python make_tables.py` | all reported scores, intervals and Holm-adjusted p values |
| 5. Figures 1 to 3 | `python make_figures.py` | `figs/Fig1.png` to `figs/Fig3.png` |

To check a rerun, compare the output of step 4 with `expected_tables.txt`. Only training times should differ.

## Files

- `robust_lib.py`: data loader, corruption functions, classifiers (word, character, BPE, chi-squared control, genetic algorithm)
- `run_experiments.py`: all experiments, including mitigations and the four rules for conflicting labels
- `analyse.py`: crossed bootstrap over test tweets and corruption draws
- `out/predictions_*.npz`: arrays of shape (fitted models or draws) x (test tweets), keyed `classifier|corruption|severity`

## Settings

- 200 corruption draws per condition. Draw r uses the generator seed 1000 * r + int(100 * severity).
- Deterministic classifiers have one fitted model for all draws. The genetic algorithm and noise augmentation have five (seeds 0 to 4); draw r is scored by model r mod 5.
- The linear SVM uses `random_state=0`, because the solver shuffles the data. Two full reruns gave identical predictions.
- Bootstrap: 5,000 replicates, seeds fixed in `analyse.py`.
- Labels: 0 positive, 1 neutral, 2 negative.

## Data licence

`data.csv` is the Twi part of AfriSenti (Muhammad et al., 2023, doi:10.18653/v1/2023.emnlp-main.862), CC BY 4.0,
reformatted into one file.
