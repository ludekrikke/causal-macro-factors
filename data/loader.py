"""Load and prepare features from the upstream kan-factor-timing project."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import FEATURES_PARQUET, FEATURE_COLS, FACTOR_COLS, OOS_START, OOS_END


def load_features(oos_only: bool = True) -> pd.DataFrame:
    """Return a DataFrame with FEATURE_COLS + FACTOR_COLS, monthly frequency.

    Args:
        oos_only: If True, restrict to the 2000–2024 OOS window used in
                  Projects 2 & 3 so comparisons are apples-to-apples.
                  Set False to use the full 1964–2024 sample for causal
                  discovery (more power, especially for DYNOTEARS).
    """
    df = pd.read_parquet(FEATURES_PARQUET)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    wanted = [c for c in FEATURE_COLS + FACTOR_COLS if c in df.columns]
    missing = set(FEATURE_COLS + FACTOR_COLS) - set(wanted)
    if missing:
        raise KeyError(f"Missing columns in features.parquet: {missing}")

    df = df[wanted].dropna()

    if oos_only:
        df = df.loc[OOS_START:OOS_END]

    return df


def check_stationarity(series: pd.Series, alpha: float = 0.05) -> bool:
    """Return True if the ADF test rejects the unit-root null at `alpha`."""
    result = adfuller(series.dropna(), autolag="AIC")
    return result[1] < alpha  # p-value < alpha → stationary


def make_stationary(df: pd.DataFrame, alpha: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """First-difference any column that fails the ADF stationarity test.

    Returns:
        (df_stationary, report): the (possibly differenced) DataFrame and a
        dict mapping each column name to whether it was differenced.
    """
    report: dict[str, bool] = {}
    out = df.copy()
    for col in df.columns:
        if not check_stationarity(df[col], alpha=alpha):
            out[col] = df[col].diff()
            report[col] = True  # was differenced
        else:
            report[col] = False
    return out.dropna(), report


def stationarity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Run ADF on every column and return a summary DataFrame."""
    rows = []
    for col in df.columns:
        result = adfuller(df[col].dropna(), autolag="AIC")
        rows.append(
            {
                "column": col,
                "adf_stat": round(result[0], 4),
                "p_value": round(result[1], 4),
                "is_stationary": result[1] < 0.05,
                "n_lags_used": result[2],
            }
        )
    return pd.DataFrame(rows).set_index("column")
