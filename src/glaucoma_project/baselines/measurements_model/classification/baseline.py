"""measurement_baseline classifier: logistic regression on the cup-to-disc ratios."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from glaucoma_project.shared.evaluation.classification import evaluate, youden_threshold

DEVELOPMENT_SPLITS = ("train", "validation")


@dataclass
class BaselineResult:
    model: Pipeline             # fitted on all development photos
    threshold: float            # Youden cutoff on the out-of-fold scores
    best_c: float
    cv_auc: pd.Series           # cross-validated AUC for each C
    development: pd.DataFrame   # out-of-fold metrics with intervals
    out_of_fold_score: np.ndarray
    labels: pd.Series


def make_model(c=1.0):
    """Fill missing ratios with the median, standardise, then logistic regression."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=1000))


def labelled(table):
    """Rows that have a 0/1 label (PAPILA's 'suspect' eyes have none)."""
    return table.dropna(subset=["binary_label"])


def development_data(measurements, source):
    """Labelled train and validation photos, measured from "predicted" or "expert" masks."""
    keep = (measurements.source == source) & measurements.split.isin(DEVELOPMENT_SPLITS)
    return labelled(measurements[keep]).reset_index(drop=True)


def grouped_folds(data, folds, seed):
    """Cross-validation folds where photos of the same group (patient, duplicate or possible
    patient, see effective_splits.py) are never split between training and testing."""
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return list(cv.split(data, data["binary_label"], data["analysis_group"]))


def cross_validated_auc(model, data, features, folds, seed):
    scores = cross_val_score(model, data[features], data["binary_label"],
                             cv=grouped_folds(data, folds, seed), scoring="roc_auc")
    return scores.mean()


def run_baseline(measurements, source, config):
    """Pick C by grouped cross-validation, pick the cutoff from the out-of-fold scores, then fit
    the final model on all development photos.

    We use train and validation together because validation alone has only 27 glaucoma cases.
    Test photos are never used here.
    """
    features = config["features"]
    folds = config["cv_folds"]
    seed = config["seed"]
    data = development_data(measurements, source)
    y = data["binary_label"]

    cv_auc = pd.Series({c: cross_validated_auc(make_model(c), data, features, folds, seed) for c in config["c_grid"]})
    best_c = float(cv_auc.idxmax())
    score = cross_val_predict(make_model(best_c), data[features], y, cv=grouped_folds(data, folds, seed),
                              method="predict_proba")[:, 1]
    threshold = youden_threshold(y.to_numpy(), score)
    table = evaluate(y, score, threshold, config["n_bootstrap"], seed)
    model = make_model(best_c).fit(data[features], y)
    return BaselineResult(model, threshold, best_c, cv_auc, table, score, y)


def ablation(measurements, source, config, best_c):
    """Cross-validated AUC of the baseline next to two variants: adding the areas, and a
    non-linear model."""
    data = development_data(measurements, source)
    ratios = config["features"]
    with_areas = ratios + ["disc_area", "cup_area"]
    folds = config["cv_folds"]
    seed = config["seed"]
    boosting = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, random_state=seed)
    return pd.Series({
        "logistic regression (ratios)": cross_validated_auc(make_model(best_c), data, ratios, folds, seed),
        "logistic regression (ratios + areas)": cross_validated_auc(make_model(best_c), data, with_areas, folds, seed),
        "gradient boosting (ratios)": cross_validated_auc(boosting, data, ratios, folds, seed),
    })
