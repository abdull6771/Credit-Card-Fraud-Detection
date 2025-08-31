import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Feature engineering for the Kaggle credit card dataset:
      - Adds Hour-of-day from `Time` (seconds since first transaction).
      - Adds log(Amount + 1) to tame heavy tails.
      - Optionally drops `Time` and/or raw `Amount`.
    """
    def __init__(self, add_hour: bool = True, log_amount: bool = True, drop_time: bool = True, drop_amount: bool = False):
        self.add_hour = add_hour
        self.log_amount = log_amount
        self.drop_time = drop_time
        self.drop_amount = drop_amount
        self.feature_names_in_ = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
        else:
            self.feature_names_in_ = None
        return self

    def transform(self, X):
        X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if "Time" in X_df.columns and self.add_hour:
            X_df["Hour"] = (X_df["Time"] / 3600.0) % 24.0
        if "Amount" in X_df.columns and self.log_amount:
            X_df["LogAmount"] = np.log1p(X_df["Amount"])
        if "Time" in X_df.columns and self.drop_time:
            X_df = X_df.drop(columns=["Time"])
        if "Amount" in X_df.columns and self.drop_amount:
            X_df = X_df.drop(columns=["Amount"])
        return X_df


def build_pipeline(model, use_smote: bool = True, random_state: int = 42) -> Pipeline:
    steps = [
        ("feat", FeatureEngineer(add_hour=True, log_amount=True, drop_time=True, drop_amount=False)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
        return ImbPipeline(steps=steps + [("model", model)])
    else:
        return Pipeline(steps=steps + [("model", model)])


def threshold_from_target_recall(y_true: np.ndarray, y_scores: np.ndarray, target_recall: float = 0.90) -> float:
    """
    Find the smallest threshold that achieves at least target_recall on y_true/y_scores (validation or train set).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    # thresholds array has length n_thresholds; precision/recall have length n_thresholds+1
    # We pair recall[1:], thresholds[:] for valid mapping
    candidates = thresholds[recall[1:] >= target_recall]
    if len(candidates) == 0:
        # fallback: pick threshold that maximizes F1
        f1s = (2 * precision[1:] * recall[1:]) / (precision[1:] + recall[1:] + 1e-12)
        best_ix = np.nanargmax(f1s)
        return thresholds[best_ix]
    else:
        return np.min(candidates)


@dataclass
class EvalResult:
    name: str
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    threshold: float


def evaluate_on_test(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    tune_threshold: bool = True,
    target_recall: float = 0.90,
) -> Tuple[EvalResult, Dict[str, Any]]:
    """
    Fit pipeline on training data, optionally tune threshold to hit target recall, then evaluate on test.
    Returns EvalResult and artifacts for plotting.
    """
    pipeline.fit(X_train, y_train)
    # Prefer predict_proba if available; else decision_function; else predict
    if hasattr(pipeline, "predict_proba"):
        y_scores = pipeline.predict_proba(X_test)[:, 1]
        y_scores_train = pipeline.predict_proba(X_train)[:, 1]
    elif hasattr(pipeline, "decision_function"):
        y_scores = pipeline.decision_function(X_test)
        y_scores_train = pipeline.decision_function(X_train)
    else:
        y_pred = pipeline.predict(X_test)
        y_scores = y_pred.astype(float)
        y_scores_train = pipeline.predict(X_train).astype(float)

    threshold = 0.5
    if tune_threshold:
        threshold = threshold_from_target_recall(y_train.values, y_scores_train, target_recall=target_recall)

    y_pred = (y_scores >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_scores),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    return (
        EvalResult(name=name, threshold=float(threshold), **metrics),
        {
            "y_true": y_test.values,
            "y_scores": y_scores,
            "y_pred": y_pred,
        },
    )


def plot_roc(y_true: np.ndarray, y_scores: np.ndarray, label: str, save_path: Optional[str] = None, show: bool = True):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    plt.figure()
    plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
    if show:
        plt.show()
    plt.close()


def plot_pr(y_true: np.ndarray, y_scores: np.ndarray, label: str, save_path: Optional[str] = None, show: bool = True):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = np.trapz(precision[::-1], recall[::-1])  # simple area approx (not sklearn AP)
    plt.figure()
    plt.plot(recall, precision, label=f"{label} (area≈{ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="upper right")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
    if show:
        plt.show()
    plt.close()


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, label: str, save_path: Optional[str] = None, show: bool = True):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix: {label}")
    plt.xticks([0,1], ["Pred 0", "Pred 1"])
    plt.yticks([0,1], ["True 0", "True 1"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, int(v), ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=200)
    if show:
        plt.show()
    plt.close()
