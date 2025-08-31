V_COLS = [f'V{i}' for i in range(1,29)]
# src/config.py

"""
Configuration file for dataset column names and feature lists.
Adjust as needed if you add/remove engineered features.
"""

# Original Kaggle credit card fraud dataset columns
RAW_COLUMNS = [
    "Time"
] + [f"V{i}" for i in range(1, 29)] + [
    "Amount", "Class"
]

# Feature-engineered columns
ENGINEERED_COLUMNS = [
    "Hour",       # derived from Time
    "LogAmount",  # log-transformed Amount
]

# All features available for modeling
ALL_FEATURES = [c for c in RAW_COLUMNS if c not in ["Class"]] + ENGINEERED_COLUMNS

# Target column
TARGET = "Class"


class Columns:
    """
    Convenience accessor for dataset column names.
    """
    TIME = "Time"
    AMOUNT = "Amount"
    CLASS = "Class"

    # PCA components
    V = [f"V{i}" for i in range(1, 29)]

    # Engineered
    HOUR = "Hour"
    LOG_AMOUNT = "LogAmount"
    # Backwards-compatible, instance-accessible attributes (lowercase) expected by older notebooks
    # e.g. Columns().target
    target = TARGET
    all_features = ALL_FEATURES
    time = TIME
    amount = AMOUNT
    _v = V
    hour = HOUR
    log_amount = LOG_AMOUNT
