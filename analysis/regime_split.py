"""Regime definitions and dataset splitting.

Regime thresholds are identical to those used in Projects 2 & 3 so that
regime-conditional causal graphs can be directly compared with the
regime-conditional IC results from those projects.

Regimes:
  full          — entire OOS sample (300 months, 2000–2024)
  high_credit   — credit_spread >= 200 bps  (73% of OOS sample)
  low_credit    — credit_spread <  200 bps
  inverted      — yield_slope <= 0 bps  (18% of OOS sample)
  high_vol      — realized_vol >= 20%   (18% of OOS sample)

The primary regime of interest (per the collaborator's suggestion) is
high_credit vs low_credit, which maps directly onto the strongest regime
effect found in Project 2 (CfC IC +0.080 in high-credit environments).
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    CREDIT_SPREAD_HIGH_BPS,
    YIELD_SLOPE_INVERTED,
    REALIZED_VOL_HIGH,
)


def split_regimes(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return a dict of labelled subsets based on regime masks.

    The 'full' key always contains the entire input DataFrame.
    High/low credit are always included (primary comparison of interest).
    Inverted-curve and high-vol are also included for completeness.
    """
    masks = {
        "full": pd.Series(True, index=df.index),
        "high_credit": df["credit_spread"] >= CREDIT_SPREAD_HIGH_BPS,
        "low_credit": df["credit_spread"] < CREDIT_SPREAD_HIGH_BPS,
        "inverted_curve": df["yield_slope"] <= YIELD_SLOPE_INVERTED,
        "normal_curve": df["yield_slope"] > YIELD_SLOPE_INVERTED,
        "high_vol": df["realized_vol"] >= REALIZED_VOL_HIGH,
    }

    subsets = {}
    for label, mask in masks.items():
        subset = df[mask]
        if len(subset) < 30:
            print(
                f"  [regime_split] Skipping '{label}' — only {len(subset)} obs "
                f"(minimum 30 required for meaningful causal tests)"
            )
            continue
        subsets[label] = subset

    return subsets


def regime_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Print and return a summary of regime coverage in df."""
    rows = [
        {
            "regime": "full",
            "n_months": len(df),
            "pct_of_total": 100.0,
            "date_range": f"{df.index.min().date()} — {df.index.max().date()}",
        },
        {
            "regime": "high_credit (>=200bps)",
            "n_months": (df["credit_spread"] >= CREDIT_SPREAD_HIGH_BPS).sum(),
            "pct_of_total": round(
                100 * (df["credit_spread"] >= CREDIT_SPREAD_HIGH_BPS).mean(), 1
            ),
            "date_range": "",
        },
        {
            "regime": "low_credit (<200bps)",
            "n_months": (df["credit_spread"] < CREDIT_SPREAD_HIGH_BPS).sum(),
            "pct_of_total": round(
                100 * (df["credit_spread"] < CREDIT_SPREAD_HIGH_BPS).mean(), 1
            ),
            "date_range": "",
        },
        {
            "regime": "inverted_curve (<=0bps)",
            "n_months": (df["yield_slope"] <= YIELD_SLOPE_INVERTED).sum(),
            "pct_of_total": round(
                100 * (df["yield_slope"] <= YIELD_SLOPE_INVERTED).mean(), 1
            ),
            "date_range": "",
        },
        {
            "regime": "high_vol (>=20%)",
            "n_months": (df["realized_vol"] >= REALIZED_VOL_HIGH).sum(),
            "pct_of_total": round(
                100 * (df["realized_vol"] >= REALIZED_VOL_HIGH).mean(), 1
            ),
            "date_range": "",
        },
    ]
    summary = pd.DataFrame(rows).set_index("regime")
    print("\nRegime coverage:")
    print(summary.to_string())
    return summary
