"""Granger causality analysis: 10 macro features → 6 factor returns.

For each (macro_feature, factor) pair, we run the Granger F-test at lags 1–3.
The result is a p-value matrix [n_features × n_factors] for each lag, plus a
minimum-p matrix across all tested lags (the most liberal summary).

Stationarity: the Granger test requires stationarity.  We run ADF on each
series beforehand and first-difference any non-stationary column, recording
which columns were differenced so results can be interpreted correctly.

Outputs saved to evaluation/:
  granger_pvalues_lag{k}.csv   — p-value matrix at lag k
  granger_pvalues_min.csv      — min p-value across lags (most liberal)
  granger_fstats_lag{k}.csv    — F-statistic matrix at lag k
  granger_stationarity.csv     — ADF summary for all 16 series
  granger_edges.csv            — significant edges (p < alpha) with metadata
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EVAL_DIR,
    FEATURE_COLS,
    FACTOR_COLS,
    GRANGER_MAX_LAG,
    GRANGER_ALPHA,
)
from data.loader import load_features, make_stationary, stationarity_summary


def _granger_pvalue(cause: pd.Series, effect: pd.Series, max_lag: int) -> dict:
    """Return p-values and F-stats from Granger test for lags 1..max_lag.

    statsmodels grangercausalitytests runs a single call for all lags up to
    max_lag and returns the test for each lag individually.  We extract the
    F-test ('ssr_ftest') p-value for each lag.
    """
    data = pd.concat([effect, cause], axis=1).dropna()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            results = grangercausalitytests(data, maxlag=max_lag, verbose=False)
    except Exception:
        return {lag: {"p_value": np.nan, "f_stat": np.nan} for lag in range(1, max_lag + 1)}

    out = {}
    for lag in range(1, max_lag + 1):
        f_stat, p_val, df_denom, df_num = results[lag][0]["ssr_ftest"]
        out[lag] = {"p_value": p_val, "f_stat": f_stat}
    return out


def run_granger(
    df: pd.DataFrame,
    max_lag: int = GRANGER_MAX_LAG,
    alpha: float = GRANGER_ALPHA,
    label: str = "full",
) -> dict:
    """Run all 60 Granger tests and return result DataFrames.

    Args:
        df: DataFrame with FEATURE_COLS + FACTOR_COLS, stationary-transformed.
        max_lag: Maximum lag to test (tests 1..max_lag).
        alpha: Significance threshold for edge list.
        label: Identifier for saving (e.g. 'full', 'high_credit', 'low_credit').

    Returns a dict with keys:
        pvalues_by_lag   — dict of lag → DataFrame(features × factors)
        fstats_by_lag    — dict of lag → DataFrame(features × factors)
        pvalues_min      — DataFrame(features × factors), min p across lags
        edges            — DataFrame of significant edges
    """
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Stationarity check and differencing
    stat_report = stationarity_summary(df)
    stat_report.to_csv(EVAL_DIR / f"granger_stationarity_{label}.csv")
    print(f"\n[Granger/{label}] Stationarity check ({len(df)} obs):")
    n_nonstat = (~stat_report["is_stationary"]).sum()
    print(f"  {n_nonstat} non-stationary series -> will be first-differenced")

    df_stat, diff_map = make_stationary(df)

    pvalues_by_lag: dict[int, pd.DataFrame] = {}
    fstats_by_lag: dict[int, pd.DataFrame] = {}

    for lag in range(1, max_lag + 1):
        p_matrix = pd.DataFrame(index=FEATURE_COLS, columns=FACTOR_COLS, dtype=float)
        f_matrix = pd.DataFrame(index=FEATURE_COLS, columns=FACTOR_COLS, dtype=float)

        for feature in FEATURE_COLS:
            if feature not in df_stat.columns:
                continue
            for factor in FACTOR_COLS:
                if factor not in df_stat.columns:
                    continue
                res = _granger_pvalue(df_stat[feature], df_stat[factor], max_lag=lag)
                p_matrix.loc[feature, factor] = res[lag]["p_value"]
                f_matrix.loc[feature, factor] = res[lag]["f_stat"]

        pvalues_by_lag[lag] = p_matrix
        fstats_by_lag[lag] = f_matrix
        p_matrix.to_csv(EVAL_DIR / f"granger_pvalues_lag{lag}_{label}.csv")
        f_matrix.to_csv(EVAL_DIR / f"granger_fstats_lag{lag}_{label}.csv")

    # Minimum p-value across all lags (most liberal summary)
    p_min = pd.concat(pvalues_by_lag.values()).groupby(level=0).min()
    p_min = p_min.reindex(FEATURE_COLS)[FACTOR_COLS]
    p_min.to_csv(EVAL_DIR / f"granger_pvalues_min_{label}.csv")

    # Significant edges
    edge_rows = []
    for feature in FEATURE_COLS:
        for factor in FACTOR_COLS:
            min_p = p_min.loc[feature, factor]
            if np.isnan(min_p):
                continue
            best_lag = min(
                range(1, max_lag + 1),
                key=lambda l: pvalues_by_lag[l].loc[feature, factor],
            )
            edge_rows.append(
                {
                    "cause": feature,
                    "effect": factor,
                    "min_pvalue": round(min_p, 4),
                    "best_lag": best_lag,
                    "f_stat_at_best_lag": round(
                        fstats_by_lag[best_lag].loc[feature, factor], 4
                    ),
                    "significant": min_p < alpha,
                    "differenced_cause": diff_map.get(feature, False),
                    "differenced_effect": diff_map.get(factor, False),
                }
            )
    edges = pd.DataFrame(edge_rows)
    edges = edges.sort_values("min_pvalue")
    edges.to_csv(EVAL_DIR / f"granger_edges_{label}.csv", index=False)

    n_sig = edges["significant"].sum()
    print(f"  Significant edges (p < {alpha}): {n_sig} / 60")

    return {
        "pvalues_by_lag": pvalues_by_lag,
        "fstats_by_lag": fstats_by_lag,
        "pvalues_min": p_min,
        "edges": edges,
        "diff_map": diff_map,
    }


def run_all_granger(oos_only: bool = True) -> dict:
    """Run Granger on the full sample and on each regime subset.

    Returns a dict keyed by label ('full', 'high_credit', 'low_credit', etc.).
    """
    from analysis.regime_split import split_regimes

    df = load_features(oos_only=oos_only)
    regimes = split_regimes(df)

    results = {}
    for label, subset in regimes.items():
        print(f"\n{'='*60}")
        print(f"  Running Granger causality — regime: {label}  ({len(subset)} months)")
        print(f"{'='*60}")
        results[label] = run_granger(subset, label=label)

    return results


if __name__ == "__main__":
    run_all_granger(oos_only=True)
    print("\nGranger analysis complete.  Results in evaluation/")
