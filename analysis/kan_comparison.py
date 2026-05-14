"""Cross-method consistency: Granger / DYNOTEARS vs KAN feature routing.

The core question is whether the directed graph recovered by causal discovery
(Granger, DYNOTEARS) points at the same macro→factor pairs that the AKT
symbolic model from Project 3 learnt to route information through.

If the two independent methods agree, that constitutes cross-method
consistency — a stronger result than either method alone.

Comparison approach:
  1. KAN feature importance matrix (features × factors, L2-norm weights from
     Project 3's feature_importance_table.csv) is used as a proxy for the
     "KAN routing strength" of each pair.

  2. Granger: minimum p-value across lags 1–3 (lower p = stronger evidence
     of Granger causation).  We convert to a z-score (1 - p) to get a
     "Granger strength" aligned in direction with the KAN importance.

  3. DYNOTEARS: absolute weight on the macro→factor inter-slice edges.

  4. We compute Spearman rank-correlation between (KAN importance, Granger
     strength) and (KAN importance, DYNOTEARS strength) across all 60 pairs.
     A high correlation is the "striking cross-method consistency result".

Outputs saved to evaluation/:
  kan_comparison_granger.csv    — 60-row table: pair, KAN weight, Granger p
  kan_comparison_varlingam.csv  — 60-row table: pair, KAN weight, VARLiNGAM weight
  kan_comparison_summary.csv    — Spearman correlations + highlight table
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    EVAL_DIR,
    FEATURE_COLS,
    FACTOR_COLS,
    KAN_FEATURE_IMPORTANCE,
    GRANGER_ALPHA,
)


def load_kan_importance() -> pd.DataFrame:
    """Load KAN feature importance matrix (features × factors) from Project 3."""
    if not KAN_FEATURE_IMPORTANCE.exists():
        raise FileNotFoundError(
            f"KAN feature importance table not found: {KAN_FEATURE_IMPORTANCE}\n"
            "Run Project 3 (kan-factor-timing) first to generate it."
        )
    df = pd.read_csv(KAN_FEATURE_IMPORTANCE, index_col=0)
    # Ensure rows=features, cols=factors
    if set(df.index) & set(FACTOR_COLS) and set(df.columns) & set(FEATURE_COLS):
        df = df.T  # transpose if inverted
    # Reindex to canonical order, fill missing with 0
    df = df.reindex(index=FEATURE_COLS, columns=FACTOR_COLS, fill_value=0.0)
    return df


def _flatten_matrix(mat: pd.DataFrame) -> pd.Series:
    """Flatten a (features × factors) matrix to a 60-element Series."""
    return mat.stack().rename_axis(["feature", "factor"])


def compare_granger(granger_results: dict, label: str = "full") -> pd.DataFrame:
    """Compare KAN importance against Granger p-values.

    granger_results: output of analysis.granger.run_granger for `label`.
    """
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    kan_mat = load_kan_importance()
    p_min = granger_results["pvalues_min"]

    # Build flat comparison table
    rows = []
    for feat in FEATURE_COLS:
        for fac in FACTOR_COLS:
            kan_w = kan_mat.loc[feat, fac] if feat in kan_mat.index else np.nan
            p_val = p_min.loc[feat, fac] if feat in p_min.index else np.nan
            rows.append(
                {
                    "feature": feat,
                    "factor": fac,
                    "kan_importance": round(kan_w, 4),
                    "granger_min_pvalue": round(p_val, 4),
                    "granger_strength": round(1 - p_val, 4) if not np.isnan(p_val) else np.nan,
                    "granger_significant": p_val < GRANGER_ALPHA if not np.isnan(p_val) else False,
                }
            )
    df = pd.DataFrame(rows)
    df = df.sort_values("kan_importance", ascending=False)
    df.to_csv(EVAL_DIR / f"kan_comparison_granger_{label}.csv", index=False)

    # Spearman correlation between KAN importance and Granger strength
    valid = df.dropna(subset=["kan_importance", "granger_strength"])
    rho, p_rho = spearmanr(valid["kan_importance"], valid["granger_strength"])
    print(
        f"\n[KAN vs Granger/{label}]  Spearman rho = {rho:.3f}  (p = {p_rho:.4f})"
    )
    print("  Top-10 KAN-important pairs:")
    print(
        df[["feature", "factor", "kan_importance", "granger_min_pvalue", "granger_significant"]]
        .head(10)
        .to_string(index=False)
    )

    return df, {"spearman_rho": rho, "spearman_p": p_rho}


def compare_dynotears(dynotears_results: dict, label: str = "full") -> pd.DataFrame:
    """Compare KAN importance against VARLiNGAM inter-slice edge weights."""
    if dynotears_results is None:
        print(f"[KAN vs VARLiNGAM/{label}] No VARLiNGAM results available.")
        return None, {}

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    kan_mat = load_kan_importance()
    edges = dynotears_results["edges"]

    # Aggregate absolute weight for each (feature, factor) macro→factor pair
    # across all lags (take max absolute weight if multiple lags present)
    m2f = edges[edges["macro_to_factor"]].copy()
    dyno_mat = pd.DataFrame(0.0, index=FEATURE_COLS, columns=FACTOR_COLS)
    for _, row in m2f.iterrows():
        feat, fac = row["cause"], row["effect"]
        if feat in FEATURE_COLS and fac in FACTOR_COLS:
            dyno_mat.loc[feat, fac] = max(dyno_mat.loc[feat, fac], row["abs_weight"])

    rows = []
    for feat in FEATURE_COLS:
        for fac in FACTOR_COLS:
            kan_w = kan_mat.loc[feat, fac] if feat in kan_mat.index else np.nan
            dyno_w = dyno_mat.loc[feat, fac] if feat in dyno_mat.index else np.nan
            rows.append(
                {
                    "feature": feat,
                    "factor": fac,
                    "kan_importance": round(kan_w, 4),
                    "dynotears_weight": round(dyno_w, 6),
                    "dynotears_has_edge": dyno_w > 0,
                }
            )
    df = pd.DataFrame(rows).sort_values("kan_importance", ascending=False)
    df.to_csv(EVAL_DIR / f"kan_comparison_varlingam_{label}.csv", index=False)

    valid = df.dropna(subset=["kan_importance", "dynotears_weight"])
    rho, p_rho = spearmanr(valid["kan_importance"], valid["dynotears_weight"])
    print(
        f"\n[KAN vs VARLiNGAM/{label}]  Spearman rho = {rho:.3f}  (p = {p_rho:.4f})"
    )

    return df, {"spearman_rho": rho, "spearman_p": p_rho}


def build_consensus_table(
    granger_results: dict,
    dynotears_results: dict | None,
    label: str = "full",
) -> pd.DataFrame:
    """Build a single table flagging pairs supported by ≥2 methods.

    A pair (feature → factor) is 'consensus' if:
      - KAN importance is in the top-third of its factor column, AND
      - Granger p < 0.05, AND/OR DYNOTEARS has a non-zero edge.

    This is the headline 'cross-method consistency' result.
    """
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    kan_mat = load_kan_importance()
    p_min = granger_results["pvalues_min"]

    dyno_mat = pd.DataFrame(0.0, index=FEATURE_COLS, columns=FACTOR_COLS)
    if dynotears_results is not None:
        edges = dynotears_results["edges"]
        for _, row in edges[edges["macro_to_factor"]].iterrows():
            feat, fac = row["cause"], row["effect"]
            if feat in FEATURE_COLS and fac in FACTOR_COLS:
                dyno_mat.loc[feat, fac] = max(
                    dyno_mat.loc[feat, fac], row["abs_weight"]
                )

    rows = []
    for fac in FACTOR_COLS:
        kan_col = kan_mat[fac]
        thresh_33 = kan_col.quantile(0.67)  # top-third = above 67th percentile
        for feat in FEATURE_COLS:
            kan_w = kan_col[feat]
            p_val = p_min.loc[feat, fac] if feat in p_min.index else np.nan
            dyno_w = dyno_mat.loc[feat, fac]

            kan_top = kan_w >= thresh_33
            granger_sig = (not np.isnan(p_val)) and (p_val < GRANGER_ALPHA)
            dyno_sig = dyno_w > 0

            n_methods = sum([kan_top, granger_sig, dyno_sig])
            rows.append(
                {
                    "feature": feat,
                    "factor": fac,
                    "kan_importance": round(kan_w, 4),
                    "kan_top_third": kan_top,
                    "granger_pvalue": round(p_val, 4) if not np.isnan(p_val) else np.nan,
                    "granger_significant": granger_sig,
                    "dynotears_weight": round(dyno_w, 6),
                    "dynotears_edge": dyno_sig,
                    "n_methods_agree": n_methods,
                    "consensus": n_methods >= 2,
                }
            )

    consensus = (
        pd.DataFrame(rows)
        .sort_values(["n_methods_agree", "kan_importance"], ascending=[False, False])
    )
    consensus.to_csv(EVAL_DIR / f"kan_comparison_consensus_{label}.csv", index=False)

    n_consensus = consensus["consensus"].sum()
    print(f"\n[Consensus/{label}]  {n_consensus}/60 pairs confirmed by ≥2 methods:")
    top = consensus[consensus["consensus"]].head(20)
    print(top[["feature", "factor", "kan_importance", "granger_pvalue", "dynotears_weight", "n_methods_agree"]].to_string(index=False))

    return consensus


def run_all_comparison(granger_all: dict, dynotears_all: dict | None) -> pd.DataFrame:
    """Run all comparison analyses and return the full-sample consensus table."""
    summaries = []

    for label in granger_all:
        g_res = granger_all[label]
        d_res = dynotears_all.get(label) if dynotears_all else None

        _, g_stats = compare_granger(g_res, label=label)
        _, d_stats = compare_dynotears(d_res, label=label)
        consensus = build_consensus_table(g_res, d_res, label=label)

        summaries.append(
            {
                "label": label,
                "granger_kan_rho": g_stats.get("spearman_rho", np.nan),
                "granger_kan_p": g_stats.get("spearman_p", np.nan),
                "dynotears_kan_rho": d_stats.get("spearman_rho", np.nan) if d_stats else np.nan,
                "dynotears_kan_p": d_stats.get("spearman_p", np.nan) if d_stats else np.nan,
                "n_consensus_pairs": consensus["consensus"].sum(),
            }
        )

    summary_df = pd.DataFrame(summaries).set_index("label")
    summary_df.to_csv(EVAL_DIR / "kan_comparison_summary.csv")
    print("\n\nCross-method summary:")
    print(summary_df.to_string())
    return summary_df
