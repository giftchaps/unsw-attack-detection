# Network attack detection on UNSW-NB15

CSCI 6660 Artificial Intelligence · Term project · University of New Haven, Fall 2026

**Team:** Gift Chapfuradombo (individual project)

**Video demo:** https://youtu.be/gaI7rd9uGEY?si=fAnYg4rDGEGEj3W-

**Slides:** [Final presentation (PDF)](UNSW-NB15-Final-Presentation.pdf)

## Problem and objectives

A network intrusion detection system watches network traffic and flags attacks. This project builds one with machine learning: each network connection (a "flow") is classified as normal traffic or as one of nine attack types, using the public UNSW-NB15 dataset.

The difficulty is class imbalance. The training set has 40,000 Generic attacks but only 130 Worms, so a model can score high accuracy while missing rare attacks entirely. The objectives were:

1. Build a reproducible pipeline that trains and compares models on the official UNSW-NB15 split.
2. Report results for normal-vs-attack and for all 10 classes on the official test set, against a baseline.
3. Show which attack types each model misses, and report which model wins and why.

The main metric is **macro-F1**, which weights all 10 classes equally, together with recall for each class.

## AI techniques and where they are implemented

| Technique | What it does | Code |
|---|---|---|
| Majority-class baseline | Always predicts the most common training class (Normal); the floor every model must beat | `src/models.py` (`MajorityClass`) |
| Logistic regression | Multinomial (softmax) linear classifier with L2 regularization | `src/models.py` (`train_logreg`) |
| Neural network | Multilayer perceptron, 128 → 64 hidden units, ReLU, dropout 0.2, Adam (lr 0.001), batch 512, early stopping on validation macro-F1 (patience 5), PyTorch | `src/models.py` (`MLP`, `train_mlp`) |
| Random forest | 150 decision trees, at least 3 flows per leaf, √features per split; added after instructor feedback on the proposal | `src/models.py` (`train_rf`) |
| Class weighting | Square root of "balanced" class weights in every model's loss, so mistakes on rare attacks cost more; chosen on validation data over no weights and full balanced weights | `src/data.py` (`class_weights`) |
| Alert threshold | Optional decision rule: raise an alert only when P(attack) = 1 − P(Normal) ≥ t; t is the highest value that still catches 95% of attacks on validation data | `src/decision.py`, `src/threshold.py` |
| Repeatability | All three models retrained with 5 seeds (42–46); mean ± standard deviation reported | `src/seeds.py` |

Preprocessing (`src/data.py`): the official training and test files are used as given and never mixed. 10% of the training file (stratified) is held out as validation data for early stopping and for choosing the threshold, so the test set is used only once, for the final results. `id` is dropped; `proto`, `service` and `state` are one-hot encoded (values unseen in training map to "other"); skewed non-negative counts get `log1p`; everything is standardized. All of this is fitted on training data only.

Evaluation (`src/metrics.py`): macro-F1, accuracy, recall per class, a confusion matrix, and two binary rates that treat every attack type as "attack": detection rate (attacks flagged) and false-alarm rate (normal flows flagged).

## Installation

Requires Python 3.10 or later.

```powershell
git clone <this repository's URL>
cd unsw-attack-detection
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then download the two dataset files into `data/` as described in [data/README.md](data/README.md): `UNSW_NB15_training-set.csv` (175,341 rows) and `UNSW_NB15_testing-set.csv` (82,332 rows).

## Usage

Run these from the project folder, with the virtual environment active:

```powershell
python -m src.train         # trains all models, writes results/metrics.json (about 2 minutes)
python -m src.threshold     # alert-threshold analysis, writes results/thresholds.json (seconds)
python -m src.seeds         # 5 repeat runs, writes results/seeds.json (10-15 minutes)
streamlit run app.py        # opens the dashboard in your browser
```

`python -m src.train --models rf` (or `logreg`, `mlp`) trains only the models named.

The dashboard has three tabs:

| Tab | What it shows |
|---|---|
| Live traffic replay | Streams the test flows through all three models, one at a time. The table shows each flow's true class, the model's decision, its confidence and the result (caught, missed, false alarm, wrong type). Counters, recall per class, and a table of flows where the models disagree update live. "Rare-attack spotlight" puts a rare attack in every 4th flow; the sidebar switches the model on screen and turns the alert threshold on. |
| Training | The neural network's validation macro-F1 and loss by epoch, with logistic regression and the random forest as reference lines. |
| Results | Test-set results table, recall per class, confusion matrix, alert-threshold trade-off, and results over 5 seeds. |

## Results

All results are on the official test set (82,332 flows), which no model saw during training or tuning.

| Model | Macro-F1 | Accuracy | Detection rate | False-alarm rate | Training time |
|---|---|---|---|---|---|
| Majority class (baseline) | 0.062 | 44.9% | 0.0% | 0.0% | – |
| Logistic regression | 0.429 | 68.1% | 98.7% | 40.6% | 53 s |
| Neural network | 0.457 | 69.8% | 99.6% | 40.0% | 18 s |
| **Random forest** | **0.502** | **71.7%** | 99.1% | **33.7%** | 7 s |

Recall per class (share of each class labeled correctly):

| Class | Logistic regression | Neural network | Random forest |
|---|---|---|---|
| Normal | 59% | 60% | 66% |
| Generic | 96% | 96% | 96% |
| Exploits | 56% | 63% | 67% |
| Fuzzers | 70% | 71% | 65% |
| DoS | 56% | 63% | 38% |
| Reconnaissance | 77% | 81% | 83% |
| Analysis | 52% | 0% | 1% |
| Backdoor | 0% | 4% | 14% |
| Shellcode | 44% | 72% | 90% |
| Worms | 16% | 16% | 52% |

**Alert threshold** (chosen on validation data, applied to the test set):

| Model | Threshold | Detection rate | False-alarm rate |
|---|---|---|---|
| Logistic regression | 0.77 | 98.7% → 93.7% | 40.6% → 26.8% |
| Neural network | 0.73 | 99.6% → 95.8% | 40.0% → 25.1% |
| Random forest | 0.75 | 99.1% → 96.1% | 33.7% → 15.8% |

**Repeatability** (5 seeds, mean ± standard deviation of macro-F1): random forest 0.499 ± 0.002, neural network 0.466 ± 0.007, logistic regression 0.429 ± 0.002. The random forest had the best macro-F1 in all 5 runs.

### Discussion

- **Which model wins, and why.** The random forest wins on macro-F1 in every run. Its advantage comes from the rare attacks: it finds 90% of Shellcode and 52% of Worms, against 72%/16% for the neural network and 44%/16% for logistic regression. Tree splits on sharp cut-offs in individual features (TTL values, byte counts) suit these tabular flow features, and averaging 150 trees keeps the result stable. The neural network beats logistic regression, so non-linear models help, but the trees use these features best.
- **No model is best everywhere.** The neural network is best on DoS (63% against 38% for the random forest), and only logistic regression identifies Analysis (52%).
- **High detection hides a false-alarm problem.** Every model flags about 99% of attacks, but also 34–41% of normal traffic. The confusion matrix shows why: 29% of normal flows are labeled Fuzzers by logistic regression, because the two look alike in these features. The alert threshold halves the random forest's false alarms (to 15.8%) while it still catches 96% of attacks.

### Limitations

- **Rare classes overlap.** Analysis and Backdoor are rarely identified by any model; logistic regression labels 60% of Backdoor flows as Analysis, and the random forest labels most of both as DoS. More data or different features would be needed to separate them.
- **Train/test difference.** The official UNSW-NB15 training and test files have somewhat different class distributions. For example, logistic regression flags 19% of normal flows on validation data but 41% on the test set, so test scores are lower than validation scores. This is a known property of the dataset and is reported rather than tuned away.
- **Supervised only.** The models learn the nine attack types they were shown; a new kind of attack would likely be missed. Anomaly detection would be needed for that.
- **Not deployable as is.** Even the best setting flags 16% of normal traffic, too many for a real security team.

## Project layout

```
app.py              Streamlit dashboard
requirements.txt    Python dependencies
src/config.py       paths, class list, model settings
src/data.py         loading, preprocessing, class weights
src/models.py       baseline, logistic regression, neural network, random forest
src/metrics.py      macro-F1, recall per class, detection and false-alarm rates
src/decision.py     most-likely-class and alert-threshold decision rules
src/train.py        trains the models, writes results/metrics.json
src/threshold.py    threshold analysis, writes results/thresholds.json
src/seeds.py        repeat runs, writes results/seeds.json
data/               dataset CSVs go here (not committed; see data/README.md)
artifacts/          trained models (created by training, not committed)
results/            metrics.json, thresholds.json, seeds.json
UNSW-NB15-Final-Presentation.pdf  final presentation slides
```

## Credits

- **Dataset:** UNSW-NB15, by the UNSW Canberra Cyber Range Lab. N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," Military Communications and Information Systems Conference (MilCIS), IEEE, 2015.
- **Libraries:** NumPy, pandas, scikit-learn, PyTorch, joblib, Streamlit, Altair.
- **Feedback:** the random forest comparison was added on the course instructor's suggestion.
