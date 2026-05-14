"""Temporal causal graph recovery using VARLiNGAM.

Originally planned as DYNOTEARS (causalnex), but causalnex requires Python < 3.11
and gcastle 1.0.4 dropped DYNOTEARS from its public API.

VARLiNGAM (Vector Autoregressive LiNGAM, Hyvärinen et al. 2010) achieves the
same goal — recovering a directed causal graph over a multivariate time series —
using a different estimator: VAR for the lagged structure + ICA to identify the
contemporaneous causal order.

Key difference from DYNOTEARS:
  - VARLiNGAM assumes linear relationships and non-Gaussian noise (identifies
    causal direction via ICA rather than the NOTEARS acyclicity constraint).
  - For monthly macro data the non-Gaussianity assumption is typically satisfied
    (economic innovations are fat-tailed / skewed).

Direction convention in VARLiNGAM:
  adjacency_matrices_[k][i, j] = coefficient from variable j (at lag k) to i
  i.e. rows = effects, cols = causes  (transpose of standard adjacency notation)

We flip this to the standard (cause, effect) convention in our edge tables.

Implementation: lingam>=1.12 (pip install lingam), Python 3.11+ compatible.

Outputs saved to evaluation/:
  varlingam_edges_{label}.csv      — tidy edge list with weights and lag
  varlingam_adjacency_{label}.csv  — raw B matrices (one block per lag)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EVAL_DIR,
    FEATURE_COLS,
    FACTOR_COLS,
    DYNOTEARS_P,
)
from data.loader import load_features, make_stationary


def _check_lingam() -> bool:
    try:
        import lingam  # noqa: F401
        return True
    except ImportError:
        return False


def _run_varlingam(X: np.ndarray, lags: int) -> list[np.ndarray]:
    """Fit VARLiNGAM and return list of adjacency matrices [B_0, B_1, ..., B_p].

    B_k[i, j] = causal coefficient from variable j (at lag k) to variable i.
    B_0 is the contemporaneous (intra-slice) matrix.
    """
    import lingam
    model = lingam.VARLiNGAM(lags=lags)
    model.fit(X)
    return model.adjacency_matrices_   # length = lags + 1


def _matrices_to_edges(
    adjacency_matrices: list[np.ndarray],
    col_names: list[str],
    threshold: float = 0.01,
) -> pd.DataFrame:
    """Convert VARLiNGAM adjacency matrices to a tidy edge DataFrame.

    Convention: B_k[i, j] ≠ 0 means j (at lag k) causes i (at lag 0).
    We standardise to (cause, effect) notation so downstream code is consistent
    with the Granger output.
    """
    rows = []
    for lag, B in enumerate(adjacency_matrices):
        for tgt_idx in range(B.shape[0]):   # effect variable
            for src_idx in range(B.shape[1]):   # cause variable
                w = B[tgt_idx, src_idx]
                if abs(w) < threshold:
                    continue
                cause = col_names[src_idx]
                effect = col_names[tgt_idx]
                rows.append(
                    {
                        "cause": cause,
                        "cause_lag": lag,
                        "effect": effect,
                        "effect_lag": 0,
                        "weight": round(float(w), 6),
                        "abs_weight": round(abs(float(w)), 6),
                        "edge_type": "intra" if lag == 0 else "inter",
                        "macro_to_factor": (
                            cause in FEATURE_COLS and effect in FACTOR_COLS
                        ),
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values("abs_weight", ascending=False).reset_index(drop=True)


def run_dynotears(
    df: pd.DataFrame,
    p: int = DYNOTEARS_P,
    lambda_w: float = 0.0,   # not used by VARLiNGAM but kept for API compat
    lambda_a: float = 0.0,
    w_threshold: float = 0.01,
    label: str = "full",
) -> dict | None:
    """Fit VARLiNGAM on df and save results.  Public API mirrors the old DYNOTEARS function.

    Returns None (with a helpful message) if lingam is not installed.
    """
    if not _check_lingam():
        print(
            "[VARLiNGAM] lingam not installed.  Run:\n"
            "  pip install lingam\n"
            "Or use --granger-only to skip this stage."
        )
        return None

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n[VARLiNGAM/{label}] Fitting with lags={p}, edge_threshold={w_threshold}")
    print(f"  Dataset: {len(df)} months, {df.shape[1]} series")

    # Stationarity
    df_stat, diff_map = make_stationary(df)
    n_diff = sum(diff_map.values())
    if n_diff:
        diffed = [k for k, v in diff_map.items() if v]
        print(f"  First-differenced {n_diff} series: {diffed}")

    # Normalise (VARLiNGAM is not scale-sensitive, but keeps coefficients comparable)
    df_norm = (df_stat - df_stat.mean()) / df_stat.std()
    col_names = list(df_norm.columns)
    X = df_norm.values  # shape (T, d)

    adjacency_matrices = _run_varlingam(X, lags=p)
    edges = _matrices_to_edges(adjacency_matrices, col_names, threshold=w_threshold)

    # Save adjacency blocks as one stacked CSV with labelled rows
    d = len(col_names)
    block_rows = []
    row_labels = []
    for lag, B in enumerate(adjacency_matrices):
        block_rows.append(B)
        row_labels += [f"{c} (lag{lag})" for c in col_names]
    adj_stacked = np.vstack(block_rows)
    adj_df = pd.DataFrame(adj_stacked, index=row_labels, columns=col_names)
    adj_df.to_csv(EVAL_DIR / f"varlingam_adjacency_{label}.csv")

    edges.to_csv(EVAL_DIR / f"varlingam_edges_{label}.csv", index=False)

    m2f = edges[edges["macro_to_factor"]] if len(edges) else pd.DataFrame()
    print(f"  Total non-zero edges (|w| ≥ {w_threshold}): {len(edges)}")
    print(f"  Macro -> Factor directed edges: {len(m2f)}")
    if len(m2f):
        print(m2f[["cause", "cause_lag", "effect", "weight"]].head(15).to_string(index=False))

    return {
        "adjacency_matrices": adjacency_matrices,
        "col_names": col_names,
        "edges": edges,
        "diff_map": diff_map,
    }


def run_all_dynotears(oos_only: bool = True) -> dict:
    """Fit VARLiNGAM on full sample and each regime subset."""
    from analysis.regime_split import split_regimes

    df = load_features(oos_only=oos_only)
    regimes = split_regimes(df)

    results = {}
    for label, subset in regimes.items():
        print(f"\n{'='*60}")
        print(f"  Running VARLiNGAM — regime: {label}  ({len(subset)} months)")
        print(f"{'='*60}")
        result = run_dynotears(subset, label=label)
        if result is not None:
            results[label] = result

    return results


if __name__ == "__main__":
    run_all_dynotears(oos_only=True)
    print("\nVARLiNGAM analysis complete.  Results in evaluation/")
