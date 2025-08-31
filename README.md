# Credit Card Fraud Detection — Research & Reproducible Notebook

This repository contains a reproducible research workflow for detecting credit card fraud using the well-known Kaggle credit card fraud dataset. It includes a Jupyter notebook for interactive exploration and analysis, a small experimental runner (`src/run_experiment.py`) for scripted experiments, reusable utilities under `src/`, and example figures and artifacts saved to `figures/` and `artifacts/`.

## Table of contents

- Project summary
- Quick start (installation)
- Usage (notebook & CLI)
- Workflow & modeling details
- Code examples
- Visualizations produced
- Dataset & preprocessing
- Evaluation metrics
- Reproducibility & environment
- Troubleshooting
- Future improvements

## Project summary

This project demonstrates a practical pipeline for credit card fraud detection with an emphasis on:

- clear, reproducible experiments (notebook + CLI runner)
- safe preprocessing and feature engineering
- handling severe class imbalance (SMOTE inside the training pipeline)
- model comparison (Logistic Regression, Random Forest, MLP, optional XGBoost)
- decision-threshold tuning to meet business recall targets
- simple explainability (coefs / SHAP) and bootstrapped confidence intervals for metrics

The interactive notebook is `notebooks/credit_card_fraud_detection_research.ipynb`. The main CLI runner is `src/run_experiment.py`.

## Quick start (installation)

Requirements

- Python 3.8+ (3.9/3.10 recommended)
- A virtual environment (venv / conda)

Install dependencies from `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate   # zsh / bash
pip install -r requirements.txt
pip install jupyterlab notebook    # optional: for running notebooks
# Optional: install SHAP if you plan to run explainability cells
pip install shap
```

If you see import errors for `src` when running the notebook, either open the notebook and run the top cell that inserts the project root into `sys.path` (the repository already contains a robust helper cell), or run experiments via the CLI (which imports `src` directly when your working directory is the repository root).

## Usage

1. Interactive notebook (recommended for exploration)

- Open `notebooks/credit_card_fraud_detection_research.ipynb` in Jupyter Lab or Notebook and run cells in order. The notebook contains a small helper cell at the top that ensures the repository root is added to `sys.path` so `import src` works. It also sets `%matplotlib inline` so plots display.

2. Command-line runner

The script `src/run_experiment.py` offers a reproducible CLI for training and saving figures + results.

Run a full experiment with SMOTE and threshold tuning:

```bash
python src/run_experiment.py \
	--data-path data/creditcard.csv \
	--out-dir results \
	--fig-dir figures \
	--smote \
	--tune-threshold \
	--target-recall 0.90
```

Outputs

- `results/results.csv` — test metrics per model
- `figures/roc_<model>.png`, `figures/pr_<model>.png`, `figures/cm_<model>.png`

## Workflow & modeling details

High-level pipeline used by both the notebook and the CLI runner:

1. Load the dataset from `data/creditcard.csv`.
2. Feature engineering (in `src/utils.FeatureEngineer`):
   - Derive `Hour` from `Time` (seconds → hours of day).
   - Add `LogAmount = log1p(Amount)` to tame heavy tails.
   - Optionally drop raw `Time` to avoid leakage.
3. Preprocessing pipeline (`src/utils.build_pipeline`):
   - Feature engineering → median imputation → standard scaling.
   - Optional SMOTE oversampling applied inside the training pipeline (to avoid leakage).
   - Model (Logistic Regression / Random Forest / MLP / optional XGBoost).
4. Optional threshold tuning: tune decision threshold on the training data to achieve a target recall (business-driven).
5. Evaluate on a held-out test set and save ROC, PR, and confusion matrix plots.

Design notes

- SMOTE is applied as part of the training pipeline to avoid leaking information from the test set into the resampling step.
- Threshold tuning is done using precision-recall curve information computed on training data to choose the smallest threshold that achieves a requested recall.

## Models compared

- Logistic Regression (baseline, interpretable)
- Random Forest (strong non-linear baseline)
- MLP (shallow neural network)
- XGBoost (if `xgboost` is installed; optional)

## Code snippets

Build and run a pipeline programmatically (example from `src/utils.py`):

```python
from sklearn.linear_model import LogisticRegression
from src.utils import build_pipeline

model = LogisticRegression(max_iter=1000)
pipeline = build_pipeline(model, use_smote=True, random_state=42)
pipeline.fit(X_train, y_train)
probs = pipeline.predict_proba(X_test)[:, 1]
```

Evaluate and tune a decision threshold (excerpt):

```python
from src.utils import evaluate_on_test

eval_res, artifacts = evaluate_on_test(
		name='LogReg',
		pipeline=pipeline,
		X_train=X_train, y_train=y_train,
		X_test=X_test, y_test=y_test,
		tune_threshold=True,
		target_recall=0.90
)
print(eval_res)
```

Notebook helper: if you still see `ModuleNotFoundError: No module named 'src'` at the top of the notebook, run the helper cell included at the top which does a robust parent-directory scan and inserts the repo root into `sys.path`:

```python
import sys
from pathlib import Path
project_root = Path.cwd()
while project_root != project_root.parent:
		if (project_root / 'src').exists():
				sys.path.insert(0, str(project_root))
				break
		project_root = project_root.parent
```

## Visualizations produced

The code automatically saves common evaluation figures into the `figures/` directory (or the directory you pass to `--fig-dir`):

- `roc_<model>.png` — ROC curve and AUC
- `pr_<model>.png` — Precision-Recall curve (useful under class imbalance)
- `cm_<model>.png` — Confusion matrix (after thresholding)

The notebook also generates additional exploratory figures in `notebooks/figures/` such as:

- `class_counts.png` — class distribution bar chart
- `hour_hist.png` — distribution of transactions by hour
- `pca2d.png` — PCA 2D projection of the feature space
- `corr_subset.png` — correlation heatmap for a feature subset

When you open those images, look for:
Below are the existing example visualizations generated by the notebook (rendered inline). If you re-run the notebook or `src/run_experiment.py` the images in `notebooks/figures/` will be refreshed.

Class distribution

![Class counts](notebooks/figures/class_counts.png)

Hour-of-day distribution

![Hour histogram](notebooks/figures/calibration.png)

PCA 2D projection

![PCA 2D projection](notebooks/figures/pca2d.png)

Correlation subset heatmap

![Correlation heatmap](notebooks/figures/corr_subset.png)

Threshold/cost sweep (example)

![Threshold cost sweep](notebooks/figures/threshold_cost.png)

SHAP beeswarm / coefficient plot

![SHAP beeswarm](notebooks/figures/shap_beeswarm.png)

- ROC AUC close to 1.0 but beware of class imbalance — ROC alone can be misleading.
- Precision-Recall curves and confusion matrices provide a clearer picture for the rare positive class.

## Dataset & preprocessing

Dataset: `data/creditcard.csv` — the Kaggle credit card fraud dataset.
Key columns:

- `Time`: seconds elapsed since the first transaction in the dataset (used to derive `Hour`).
- `V1`..`V28`: anonymized PCA components provided by the dataset.
- `Amount`: transaction amount (log-transformed into `LogAmount`).
- `Class`: target column (0 = legitimate, 1 = fraud).

Preprocessing performed by the code

- `FeatureEngineer` adds `Hour` and `LogAmount` and drops `Time` by default to reduce leakage risks.
- Missing values are imputed with median via `SimpleImputer`.
- Features are standardized with `StandardScaler`.

## Evaluation metrics

Metrics collected and saved for each model:

- ROC-AUC — area under the ROC curve
- Accuracy, Precision, Recall, F1 — classification metrics at the chosen threshold
- Confusion matrix — raw counts of TP/FP/TN/FN

Important notes on metrics under class imbalance

- Precision and recall are often more informative than accuracy. Use PR curves to inspect trade-offs.
- This project includes optional decision-threshold tuning to satisfy a target recall (for example, 90% recall) and then reports precision at that threshold.

## Reproducibility & environment

- Random seeds: experiments use a `--seed` argument (default 42).
- The notebook contains a reproducibility cell that prints versions for `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `shap` (if available).
- Keep `requirements.txt` up-to-date; the repository already lists core packages. If you install packages in a new environment and see import errors for `imblearn`/`shap`/`xgboost`, install the missing packages explicitly.

## Troubleshooting

- Module import errors in a notebook:
  - Run the top helper cell that adds the project root to `sys.path` (see snippet above).
  - Or run the notebook with the repository root as the working directory.
- Feature name mismatch when calling `predict_proba`:
  - This happens if the model was trained on a different column set than the DataFrame you pass at inference time (for example, `Time` present at inference but dropped during training). The notebook and `src` code defensively drop `Time` before prediction; make sure your inference DataFrame has the same columns in the same order used during training.

## Future improvements

- Add a small helper to align columns automatically before `predict`/`predict_proba` (fill-missing with zeros).
- Add a lightweight package install (editable install via `pip install -e .`) and a `pyproject.toml` so `import src` works without patching `sys.path`.
- Add hyperparameter tuning via `scikit-optimize` or `Optuna` and a reproducible experiment tracking approach (MLflow or Weights & Biases).
- Add more thorough explainability (per-sample SHAP explanations saved as HTML) and model calibration evaluation.

## License & contact

This repository is intended for educational and research use. Adjust the LICENSE file as needed for your project.

If you have questions or want help running the notebook or experiments, open an issue or contact the repository owner.
