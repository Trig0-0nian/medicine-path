"""Data loading, patient-level splitting, and model evaluation helpers."""

import io
import json
import math
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
DEFAULT_DATA_PATH = Path("data/raw/diabetic_data.csv")
RANDOM_SEED = 42
TEST_SIZE = 0.25
IDENTIFIER_COLUMNS = {"encounter_id", "patient_nbr"}
CATEGORICAL_COLUMNS = {
    "race",
    "gender",
    "age",
    "weight",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "diag_1",
    "diag_2",
    "diag_3",
    "max_glu_serum",
    "A1Cresult",
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
    "change",
    "diabetesMed",
}


def load_dataset(
    data_path: str | Path | None = None, download: bool = False
) -> pd.DataFrame:
    """Load a local CSV, or explicitly download and read the UCI archive."""
    if data_path is not None:
        path = Path(data_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset CSV not found: {path}")
        return pd.read_csv(path, na_values=["?"], low_memory=False)

    if not download:
        raise ValueError("Provide --data PATH or explicitly request --download.")

    destination = DEFAULT_DATA_PATH
    if destination.is_file():
        return pd.read_csv(destination, na_values=["?"], low_memory=False)

    request = urllib.request.Request(
        DATASET_URL, headers={"User-Agent": "medicine-path-readmission-research/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            archive_bytes = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"Unable to download the UCI dataset from {DATASET_URL}: {error}") from error

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            members = [
                member for member in archive.namelist()
                if Path(member).name.lower() == "diabetic_data.csv"
            ]
            if len(members) != 1:
                raise ValueError(
                    "Expected one diabetic_data.csv in the UCI archive, "
                    f"found {len(members)}."
                )
            csv_bytes = archive.read(members[0])
    except (zipfile.BadZipFile, KeyError) as error:
        raise ValueError("The downloaded UCI file was not a readable dataset archive.") from error

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(csv_bytes)
    return pd.read_csv(io.BytesIO(csv_bytes), na_values=["?"], low_memory=False)


def prepare_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return model features, the 30-day label, and patient groups."""
    required = {"readmitted", "patient_nbr"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    labels = data["readmitted"].astype("string")
    keep = labels.isin(["<30", ">30", "NO"]) & data["patient_nbr"].notna()
    frame = data.loc[keep].copy()
    labels = labels.loc[keep]
    groups = frame["patient_nbr"].astype("string")
    y = (labels == "<30").astype("int8")

    excluded = IDENTIFIER_COLUMNS | {"readmitted"}
    features = frame.drop(columns=[column for column in excluded if column in frame.columns])
    categorical = CATEGORICAL_COLUMNS.intersection(features.columns)
    for column in categorical:
        features[column] = features[column].astype("string").fillna("Unknown").astype(str)
    for column in features.columns.difference(categorical):
        features[column] = pd.to_numeric(features[column], errors="coerce")

    if features.empty:
        raise ValueError("Dataset contains no usable feature columns.")
    if y.nunique() != 2:
        raise ValueError("Dataset must contain both <30 and non-<30 readmission outcomes.")
    return features, y, groups


def split_patient_groups(
    features: pd.DataFrame, labels: pd.Series, groups: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Create one deterministic holdout with no patient overlap."""
    if groups.nunique() < 2:
        raise ValueError("At least two unique patients are required for a grouped holdout.")
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    train_indices, test_indices = next(splitter.split(features, labels, groups))
    if labels.iloc[train_indices].nunique() != 2 or labels.iloc[test_indices].nunique() != 2:
        raise ValueError(
            "The patient-level split must contain both target classes in train and test; "
            "check the dataset and patient distribution."
        )
    return train_indices, test_indices


def build_model(features: pd.DataFrame) -> Pipeline:
    """Build the fixed preprocessing and logistic-regression pipeline."""
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [column for column in features.columns if column not in numeric_columns]
    transformers = []
    if numeric_columns:
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric, numeric_columns))
    if categorical_columns:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist", min_frequency=25
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical, categorical_columns))

    preprocessing = ColumnTransformer(transformers, remainder="drop")
    return Pipeline(
        [
            ("preprocess", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000, solver="liblinear", random_state=RANDOM_SEED
                ),
            ),
        ]
    )


def top_fraction_recall(
    labels: pd.Series | np.ndarray, scores: np.ndarray, fraction: float = 0.10
) -> dict:
    """Measure positive cases found in the highest-scored ceil(fraction * n) rows."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be greater than 0 and at most 1.")
    y = np.asarray(labels, dtype=int)
    score_array = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(score_array):
        raise ValueError("Labels and scores must have the same non-zero length.")
    if not np.isfinite(score_array).all():
        raise ValueError("Scores must all be finite.")
    positives = int(y.sum())
    if positives == 0:
        raise ValueError("Recall is undefined when there are no positive cases.")
    count = max(1, math.ceil(len(y) * fraction))
    selected = np.argsort(-score_array, kind="stable")[:count]
    found = int(y[selected].sum())
    return {
        "fraction_prioritized": fraction,
        "n_prioritized": count,
        "positive_cases_found": found,
        "positive_cases_total": positives,
        "recall": found / positives,
    }


def utilization_baseline(features: pd.DataFrame) -> np.ndarray:
    """Rank by a fixed, transparent sum of prior healthcare utilization."""
    score = np.zeros(len(features), dtype=float)
    for column, weight in (
        ("number_inpatient", 1.0),
        ("number_emergency", 0.5),
        ("number_outpatient", 0.1),
    ):
        if column in features.columns:
            values = pd.to_numeric(features[column], errors="coerce").fillna(0)
            score += values.to_numpy(dtype=float) * weight
    return score


def evaluate(data: pd.DataFrame) -> dict:
    """Fit on patient-level training groups and evaluate one untouched holdout."""
    features, labels, groups = prepare_features(data)
    train_indices, test_indices = split_patient_groups(features, labels, groups)
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = labels.iloc[train_indices], labels.iloc[test_indices]
    model = build_model(x_train)
    model.fit(x_train, y_train)
    model_scores = model.predict_proba(x_test)[:, 1]
    baseline_scores = utilization_baseline(x_test)

    return {
        "dataset": "UCI Diabetes 130-US Hospitals for Years 1999-2008",
        "seed": RANDOM_SEED,
        "test_size_fraction_of_patients": TEST_SIZE,
        "n_rows": len(features),
        "n_unique_patients": int(groups.nunique()),
        "n_train_rows": len(train_indices),
        "n_test_rows": len(test_indices),
        "n_train_patients": int(groups.iloc[train_indices].nunique()),
        "n_test_patients": int(groups.iloc[test_indices].nunique()),
        "positive_test_rows": int(y_test.sum()),
        "target": 'readmitted == "<30"',
        "model": {
            "name": "LogisticRegression",
            "configuration": "median imputation + standard scaling for numeric; "
            "constant imputation + one-hot encoding (min_frequency=25) for categorical; "
            "unweighted L2 liblinear logistic regression (C=1.0, max_iter=1000, "
            "random_state=42)",
            "top_10_percent_recall": top_fraction_recall(y_test, model_scores),
            "brier_score": float(brier_score_loss(y_test, model_scores)),
            "roc_auc": float(roc_auc_score(y_test, model_scores)),
        },
        "baseline": {
            "name": "Prior-utilization ranking",
            "score": "number_inpatient + 0.5*number_emergency + 0.1*number_outpatient",
            "top_10_percent_recall": top_fraction_recall(y_test, baseline_scores),
            "brier_score": None,
            "roc_auc": None,
        },
        "notes": [
            "All encounters for each patient are confined to one split.",
            "Top-decile recall selects ceil(0.10 * number of test encounters), "
            "then divides positives selected by all positive test encounters.",
            "The baseline is a ranking score, not a probability estimator.",
            "Retrospective prediction metrics do not estimate the effect of follow-up calls.",
        ],
    }


def write_results(results: dict, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
