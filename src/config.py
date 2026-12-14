"""Paths and settings shared by training, evaluation and the dashboard."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"   # trained models, preprocessor, training history
RESULTS_DIR = ROOT / "results"       # metrics and charts for the README and video

TRAIN_CSV = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV = DATA_DIR / "UNSW_NB15_testing-set.csv"

SEED = 42
VAL_FRACTION = 0.10          # held out from the training set for tuning / early stopping

# Columns in the official partitioned CSVs
ID_COL = "id"
LABEL_COL = "label"          # 0 = normal, 1 = attack
CLASS_COL = "attack_cat"     # Normal + 9 attack categories
CATEGORICAL_COLS = ["proto", "service", "state"]
MAX_CATEGORIES = 30          # rarer protocol values are grouped into "other"

# Fixed class order, used everywhere (most common first; the last four are the rare ones)
CLASSES = [
    "Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
    "Analysis", "Backdoor", "Shellcode", "Worms",
]
RARE_CLASSES = ["Analysis", "Backdoor", "Shellcode", "Worms"]
NORMAL = "Normal"

# Neural network settings
MLP_HIDDEN = (128, 64)
MLP_DROPOUT = 0.2
MLP_LR = 1e-3
MLP_BATCH = 512
MLP_MAX_EPOCHS = 40
MLP_PATIENCE = 5             # stop after this many epochs without a better validation macro-F1

# Alert threshold: raise an alert only when P(attack) = 1 - P(Normal) is at least this high.
# The recommended threshold is picked on VALIDATION data: the highest one that still catches
# at least TARGET_DETECTION of attacks (so the fewest false alarms at that detection level).
TARGET_DETECTION = 0.95
THRESHOLD_GRID = [round(0.05 + 0.01 * i, 2) for i in range(95)]   # 0.05 ... 0.99

# Repeatability: retrain with these seeds (validation split + network initialization change)
REPEAT_SEEDS = [42, 43, 44, 45, 46]

# Random forest settings (added after instructor feedback: tree ensembles are often strongest on tabular flows)
RF_TREES = 150
RF_MIN_LEAF = 3              # keeps the saved model a manageable size without hurting accuracy much

MODEL_NAMES = {
    "majority": "Majority class",
    "logreg": "Logistic regression",
    "mlp": "Neural network",
    "rf": "Random forest",
}
TRAINED_MODELS = ["logreg", "mlp", "rf"]   # display order everywhere
