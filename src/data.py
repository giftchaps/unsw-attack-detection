"""Load the official UNSW-NB15 split and turn it into model-ready numbers.

Rules that keep the evaluation honest:
- The official training and test files are used as they are (never reshuffled together).
- Everything the preprocessor learns (categories, means, scales) comes from training data only.
- Category values that appear only in the test set are mapped to "other".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import config as C


def load_csv(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path.name}. Download the UNSW-NB15 partitioned CSVs and put them in "
            f"{path.parent} (see data/README.md)."
        )
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    # Some copies of the dataset have stray spaces or "Backdoors" instead of "Backdoor"
    df[C.CLASS_COL] = (
        df[C.CLASS_COL].fillna(C.NORMAL).astype(str).str.strip().replace({"Backdoors": "Backdoor", "": C.NORMAL})
    )
    for col in C.CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip()
    return df


def load_official_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = load_csv(C.TRAIN_CSV), load_csv(C.TEST_CSV)
    unknown = set(train[C.CLASS_COL]) | set(test[C.CLASS_COL])
    unknown -= set(C.CLASSES)
    if unknown:
        raise ValueError(f"Unexpected attack categories in the data: {sorted(unknown)}")
    if len(train) < len(test):
        print(
            f"Warning: the training file has fewer rows ({len(train):,}) than the test file ({len(test):,}). "
            "Some mirrors swap the two names; the official training set has 175,341 rows."
        )
    return train, test


class Preprocessor:
    """One-hot encodes protocol/service/state, log-scales skewed counts, standardizes."""

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        drop = {C.ID_COL, C.LABEL_COL, C.CLASS_COL}
        self.numeric_cols = [c for c in df.columns if c not in drop and c not in C.CATEGORICAL_COLS]
        self.categories = {}
        for col in C.CATEGORICAL_COLS:
            top = df[col].value_counts().index[: C.MAX_CATEGORIES].tolist()
            self.categories[col] = top + ["other"]
        num = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        # Columns that are never negative and very skewed (bytes, packets, loads) get log1p
        self.log_cols = [c for c in self.numeric_cols if num[c].min() >= 0 and num[c].max() > 100]
        self.scaler = StandardScaler().fit(self._numeric(df))
        self.feature_names = self.numeric_cols + [
            f"{col}={v}" for col in C.CATEGORICAL_COLS for v in self.categories[col]
        ]
        return self

    def _numeric(self, df: pd.DataFrame) -> np.ndarray:
        num = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        for c in self.log_cols:
            num[c] = np.log1p(num[c].clip(lower=0))
        return num.to_numpy(dtype=np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = [self.scaler.transform(self._numeric(df)).astype(np.float32)]
        for col in C.CATEGORICAL_COLS:
            known = self.categories[col]
            values = df[col].where(df[col].isin(known), "other")
            onehot = np.zeros((len(df), len(known)), dtype=np.float32)
            onehot[np.arange(len(df)), values.map({v: i for i, v in enumerate(known)}).to_numpy()] = 1.0
            parts.append(onehot)
        return np.hstack(parts)


def encode_labels(df: pd.DataFrame) -> np.ndarray:
    lookup = {name: i for i, name in enumerate(C.CLASSES)}
    return df[C.CLASS_COL].map(lookup).to_numpy(dtype=np.int64)


def prepare(seed: int = C.SEED):
    """Returns everything training needs: features and labels for train / validation / test.
    The seed only changes which 10% of the training file is held out for validation."""
    train_df, test_df = load_official_split()
    fit_df, val_df = train_test_split(
        train_df, test_size=C.VAL_FRACTION, random_state=seed, stratify=train_df[C.CLASS_COL]
    )
    pre = Preprocessor().fit(fit_df)
    return {
        "pre": pre,
        "X_train": pre.transform(fit_df), "y_train": encode_labels(fit_df),
        "X_val": pre.transform(val_df), "y_val": encode_labels(val_df),
        "X_test": pre.transform(test_df), "y_test": encode_labels(test_df),
        "test_df": test_df.reset_index(drop=True),
        "train_counts": train_df[C.CLASS_COL].value_counts().reindex(C.CLASSES, fill_value=0),
    }


def class_weights(y: np.ndarray) -> np.ndarray:
    """Square root of 'balanced' weights: rare classes count more, but not so much that
    the models start flagging lots of normal traffic to catch 130 Worms records."""
    counts = np.bincount(y, minlength=len(C.CLASSES)).astype(float)
    counts[counts == 0] = 1.0
    balanced = len(y) / (len(C.CLASSES) * counts)
    w = np.sqrt(balanced)
    return w / w.mean()
