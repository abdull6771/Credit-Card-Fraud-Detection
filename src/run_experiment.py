import argparse
import time
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src.config import Columns, ALL_FEATURES
from src.utils import (
    build_pipeline,
    evaluate_on_test,
    plot_roc, plot_pr, plot_confusion,
)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Keep only known columns if present
    cols = [c for c in ALL_FEATURES + [Columns().target] if c in df.columns]
    missing = set([Columns().target]) - set(df.columns)
    if missing:
        raise ValueError(f"Target column missing: {missing}")
    return df[cols]


def main(args):
    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {data_path}")
    df = load_data(data_path)
    target = Columns().target

    X = df.drop(columns=[target])
    y = df[target]

    print("Class distribution:")
    print(y.value_counts(normalize=True))

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    # Models to compare
    models = []
    models.append(("LogReg", LogisticRegression(max_iter=1000)))
    models.append(("RandomForest", RandomForestClassifier(n_estimators=300, random_state=args.seed, n_jobs=-1)))
    models.append(("MLP", MLPClassifier(hidden_layer_sizes=(64,32), activation="relu", max_iter=50, random_state=args.seed)))
    if HAS_XGB:
        models.append(("XGBoost", XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=args.seed, n_jobs=-1, eval_metric="logloss"
        )))

    results = []
    for name, model in models:
        print(f"\n=== Training {name} ===")
        pipe = build_pipeline(model, use_smote=args.smote, random_state=args.seed)

        # Optional: quick CV ROC-AUC estimate (on train folds only)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        try:
            scores = cross_val_score(pipe, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1)
            print(f"CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
        except Exception as e:
            print(f"CV failed for {name}: {e}")

        # Fit and evaluate on held-out test set
        eval_res, artifacts = evaluate_on_test(
            name=name,
            pipeline=pipe,
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            tune_threshold=args.tune_threshold,
            target_recall=args.target_recall
        )
        results.append(eval_res.__dict__)

        # Save figures
        plot_roc(artifacts["y_true"], artifacts["y_scores"], label=name, save_path=str(fig_dir / f"roc_{name}.png"))
        plot_pr(artifacts["y_true"], artifacts["y_scores"], label=name, save_path=str(fig_dir / f"pr_{name}.png"))
        plot_confusion(artifacts["y_true"], artifacts["y_pred"], label=name, save_path=str(fig_dir / f"cm_{name}.png"))

    res_df = pd.DataFrame(results).sort_values(by="roc_auc", ascending=False)
    res_df.to_csv(out_dir / "results.csv", index=False)
    print("\nFinal test results:")
    print(res_df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True, help="Path to creditcard.csv")
    parser.add_argument("--out-dir", type=str, default=".", help="Directory to write results.csv")
    parser.add_argument("--fig-dir", type=str, default="figures", help="Directory to save figures")
    parser.add_argument("--smote", action="store_true", help="Enable SMOTE in the training pipeline")
    parser.add_argument("--tune-threshold", action="store_true", help="Tune decision threshold to target recall")
    parser.add_argument("--target-recall", type=float, default=0.90, help="Recall target for threshold tuning")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args)
