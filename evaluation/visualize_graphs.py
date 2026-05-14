"""Visualization for causal discovery results.

Generates:
  1. Granger p-value heatmaps (features × factors, one per lag + min)
  2. DYNOTEARS edge weight heatmap (features × factors)
  3. Directed graph visualizations (networkx + matplotlib)
  4. Cross-method consistency heatmap (consensus table)
  5. Regime-comparison side-by-side heatmaps

All plots saved to evaluation/plots/.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import EVAL_DIR, PLOTS_DIR, FEATURE_COLS, FACTOR_COLS, GRANGER_ALPHA


def _ensure_plots_dir():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Granger heatmaps
# ---------------------------------------------------------------------------

def plot_granger_heatmap(p_matrix: pd.DataFrame, title: str, filename: str):
    """Plot a (features × factors) Granger p-value heatmap.

    Cells are coloured by -log10(p): darker = more significant.
    Cells below GRANGER_ALPHA threshold are annotated with *.
    """
    _ensure_plots_dir()

    fig, ax = plt.subplots(figsize=(10, 8))

    data = p_matrix.reindex(index=FEATURE_COLS, columns=FACTOR_COLS).astype(float)
    log_p = -np.log10(data.clip(lower=1e-6))

    im = ax.imshow(log_p.values, cmap="YlOrRd", aspect="auto", vmin=0, vmax=4)

    ax.set_xticks(range(len(FACTOR_COLS)))
    ax.set_yticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels(FACTOR_COLS, fontsize=11)
    ax.set_yticklabels(FEATURE_COLS, fontsize=11)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()

    # Annotate cells: show p-value and * for significance
    for i, feat in enumerate(FEATURE_COLS):
        for j, fac in enumerate(FACTOR_COLS):
            p = data.loc[feat, fac]
            if np.isnan(p):
                continue
            text = f"{p:.3f}"
            star = "*" if p < GRANGER_ALPHA else ""
            color = "white" if log_p.loc[feat, fac] > 2.5 else "black"
            ax.text(j, i, f"{text}{star}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if star else "normal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("-log₁₀(p-value)", fontsize=10)

    ax.set_title(title, fontsize=13, pad=20)
    plt.tight_layout()
    path = PLOTS_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_all_granger_heatmaps(granger_results: dict):
    """Plot heatmaps for all regimes and lags."""
    for label, res in granger_results.items():
        # Min p across lags
        plot_granger_heatmap(
            res["pvalues_min"],
            title=f"Granger Causality: Macro → Factor  [{label}]\n(min p-value across lags 1–3)",
            filename=f"granger_heatmap_min_{label}.png",
        )
        # Per-lag heatmaps
        for lag, p_mat in res["pvalues_by_lag"].items():
            plot_granger_heatmap(
                p_mat,
                title=f"Granger Causality: Macro → Factor  [{label}, lag {lag}]",
                filename=f"granger_heatmap_lag{lag}_{label}.png",
            )


# ---------------------------------------------------------------------------
# DYNOTEARS heatmap
# ---------------------------------------------------------------------------

def plot_dynotears_heatmap(edges: pd.DataFrame, title: str, filename: str):
    """Plot macro→factor edge weight heatmap from DYNOTEARS."""
    _ensure_plots_dir()

    weight_mat = pd.DataFrame(0.0, index=FEATURE_COLS, columns=FACTOR_COLS)
    m2f = edges[edges["macro_to_factor"]]
    for _, row in m2f.iterrows():
        feat, fac = row["cause"], row["effect"]
        if feat in FEATURE_COLS and fac in FACTOR_COLS:
            weight_mat.loc[feat, fac] = max(
                weight_mat.loc[feat, fac], row["abs_weight"]
            )

    fig, ax = plt.subplots(figsize=(10, 8))
    data = weight_mat.values
    vmax = max(data.max(), 1e-6)

    im = ax.imshow(data, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)

    ax.set_xticks(range(len(FACTOR_COLS)))
    ax.set_yticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels(FACTOR_COLS, fontsize=11)
    ax.set_yticklabels(FEATURE_COLS, fontsize=11)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()

    for i, feat in enumerate(FEATURE_COLS):
        for j, fac in enumerate(FACTOR_COLS):
            w = weight_mat.loc[feat, fac]
            if w > 0:
                color = "white" if w > 0.6 * vmax else "black"
                ax.text(j, i, f"{w:.3f}", ha="center", va="center",
                        fontsize=8, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Max |edge weight| across lags", fontsize=10)
    ax.set_title(title, fontsize=13, pad=20)
    plt.tight_layout()
    path = PLOTS_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_all_dynotears_heatmaps(dynotears_results: dict):
    if not dynotears_results:
        print("  [visualize] No DYNOTEARS results — skipping heatmaps.")
        return
    for label, res in dynotears_results.items():
        plot_dynotears_heatmap(
            res["edges"],
            title=f"VARLiNGAM: Macro → Factor Edge Weights  [{label}]",
            filename=f"varlingam_heatmap_{label}.png",
        )


# ---------------------------------------------------------------------------
# Directed graph (networkx)
# ---------------------------------------------------------------------------

def plot_directed_graph(
    edges_df: pd.DataFrame,
    title: str,
    filename: str,
    method: str = "granger",  # "granger" | "dynotears"
    alpha: float = GRANGER_ALPHA,
):
    """Plot a directed graph of significant macro→factor edges.

    Nodes are arranged in two columns: macro features (left), factors (right).
    Edge thickness proportional to strength (1-p or abs weight).
    """
    try:
        import networkx as nx
    except ImportError:
        print("  [visualize] networkx not installed — skipping graph plot.")
        return

    _ensure_plots_dir()

    if method == "granger":
        sig = edges_df[edges_df["significant"]].copy()
        weight_col = "f_stat_at_best_lag"
    else:
        sig = edges_df[edges_df["macro_to_factor"] & (edges_df["abs_weight"] > 0)].copy()
        weight_col = "abs_weight"

    if sig.empty:
        print(f"  [visualize] No significant edges for {title} — skipping.")
        return

    G = nx.DiGraph()
    G.add_nodes_from(FEATURE_COLS, bipartite=0)
    G.add_nodes_from(FACTOR_COLS, bipartite=1)

    max_w = sig[weight_col].max()
    for _, row in sig.iterrows():
        cause = row["cause"] if method == "granger" else row["cause"]
        effect = row["effect"] if method == "granger" else row["effect"]
        w = row[weight_col]
        if cause in FEATURE_COLS and effect in FACTOR_COLS:
            G.add_edge(cause, effect, weight=w / max_w)

    fig, ax = plt.subplots(figsize=(12, 9))

    pos = {}
    for i, feat in enumerate(FEATURE_COLS):
        pos[feat] = (0, len(FEATURE_COLS) - i)
    for i, fac in enumerate(FACTOR_COLS):
        pos[fac] = (3, len(FACTOR_COLS) - i + 2)

    edge_widths = [G[u][v]["weight"] * 4 for u, v in G.edges()]

    nx.draw_networkx_nodes(
        G, pos, nodelist=FEATURE_COLS, node_color="#4C72B0",
        node_size=1200, alpha=0.9, ax=ax
    )
    nx.draw_networkx_nodes(
        G, pos, nodelist=FACTOR_COLS, node_color="#DD8452",
        node_size=1200, alpha=0.9, ax=ax
    )
    nx.draw_networkx_labels(G, pos, font_size=9, font_color="white", ax=ax)
    nx.draw_networkx_edges(
        G, pos, width=edge_widths, edge_color="#333333",
        arrows=True, arrowsize=20, ax=ax,
        connectionstyle="arc3,rad=0.1",
    )

    blue_patch = mpatches.Patch(color="#4C72B0", label="Macro feature")
    orange_patch = mpatches.Patch(color="#DD8452", label="Factor return")
    ax.legend(handles=[blue_patch, orange_patch], loc="upper center", fontsize=10)
    ax.set_title(title, fontsize=13)
    ax.axis("off")
    plt.tight_layout()
    path = PLOTS_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_all_directed_graphs(granger_results: dict, dynotears_results: dict | None):
    for label, res in granger_results.items():
        if "edges" in res:
            plot_directed_graph(
                res["edges"],
                title=f"Granger Causal Graph — {label}",
                filename=f"granger_graph_{label}.png",
                method="granger",
            )
    if dynotears_results:
        for label, res in dynotears_results.items():
            plot_directed_graph(
                res["edges"],
                title=f"VARLiNGAM Causal Graph — {label}",
                filename=f"varlingam_graph_{label}.png",
                method="dynotears",
            )


# ---------------------------------------------------------------------------
# Regime comparison — side-by-side heatmaps
# ---------------------------------------------------------------------------

def plot_regime_comparison(
    results: dict,
    regime_a: str,
    regime_b: str,
    method: str = "granger",
):
    """Plot high-credit vs low-credit (or any two regimes) side by side."""
    _ensure_plots_dir()

    if regime_a not in results or regime_b not in results:
        print(f"  [visualize] Missing results for {regime_a} or {regime_b} — skipping.")
        return

    def _get_matrix(res, method):
        if method == "granger":
            mat = res["pvalues_min"]
            return mat.reindex(index=FEATURE_COLS, columns=FACTOR_COLS).astype(float)
        else:
            weight_mat = pd.DataFrame(0.0, index=FEATURE_COLS, columns=FACTOR_COLS)
            for _, row in res["edges"][res["edges"]["macro_to_factor"]].iterrows():
                feat, fac = row["cause"], row["effect"]
                if feat in FEATURE_COLS and fac in FACTOR_COLS:
                    weight_mat.loc[feat, fac] = max(
                        weight_mat.loc[feat, fac], row["abs_weight"]
                    )
            return weight_mat

    mat_a = _get_matrix(results[regime_a], method)
    mat_b = _get_matrix(results[regime_b], method)

    if method == "granger":
        val_a = -np.log10(mat_a.clip(lower=1e-6).values)
        val_b = -np.log10(mat_b.clip(lower=1e-6).values)
        cmap = "YlOrRd"
        vmax = max(val_a.max(), val_b.max(), 1.0)
        cbar_label = "-log₁₀(p-value)"
    else:
        val_a = mat_a.values
        val_b = mat_b.values
        cmap = "Blues"
        vmax = max(val_a.max(), val_b.max(), 1e-6)
        cbar_label = "Max |edge weight|"

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
    for ax, val, title in [
        (axes[0], val_a, regime_a),
        (axes[1], val_b, regime_b),
    ]:
        im = ax.imshow(val, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(FACTOR_COLS)))
        ax.set_yticks(range(len(FEATURE_COLS)))
        ax.set_xticklabels(FACTOR_COLS, fontsize=11)
        ax.set_yticklabels(FEATURE_COLS, fontsize=11)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        ax.set_title(title, fontsize=12)

    fig.colorbar(im, ax=axes, shrink=0.7, label=cbar_label)
    fig.suptitle(
        f"{method.upper()}: Macro → Factor  |  {regime_a} vs {regime_b}",
        fontsize=14,
        y=1.02,
    )
    plt.tight_layout()
    filename = f"{method}_regime_comparison_{regime_a}_vs_{regime_b}.png"
    path = PLOTS_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_consensus_heatmap(consensus_df: pd.DataFrame, label: str = "full"):
    """Plot consensus agreement heatmap (n_methods_agree for each pair)."""
    _ensure_plots_dir()

    mat = consensus_df.pivot(index="feature", columns="factor", values="n_methods_agree")
    mat = mat.reindex(index=FEATURE_COLS, columns=FACTOR_COLS).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(mat.values, cmap="Greens", aspect="auto", vmin=0, vmax=3)

    ax.set_xticks(range(len(FACTOR_COLS)))
    ax.set_yticks(range(len(FEATURE_COLS)))
    ax.set_xticklabels(FACTOR_COLS, fontsize=11)
    ax.set_yticklabels(FEATURE_COLS, fontsize=11)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()

    for i, feat in enumerate(FEATURE_COLS):
        for j, fac in enumerate(FACTOR_COLS):
            n = mat.loc[feat, fac]
            color = "white" if n >= 2 else "black"
            ax.text(j, i, str(int(n)), ha="center", va="center",
                    fontsize=11, color=color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[0, 1, 2, 3])
    cbar.set_label("Methods in agreement (KAN + Granger + DYNOTEARS)", fontsize=10)
    ax.set_title(
        f"Cross-Method Consensus: Macro → Factor  [{label}]\n"
        f"(3 = all methods agree, 2 = KAN + at least one causal method)",
        fontsize=12,
        pad=20,
    )
    plt.tight_layout()
    path = PLOTS_DIR / f"consensus_heatmap_{label}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def run_all_visualizations(granger_results: dict, dynotears_results: dict | None, comparison_results: dict | None):
    """Generate all plots."""
    print("\n[Visualizations] Generating heatmaps and graphs...")

    plot_all_granger_heatmaps(granger_results)
    plot_all_dynotears_heatmaps(dynotears_results or {})
    plot_all_directed_graphs(granger_results, dynotears_results)

    # Regime comparison: the key comparison of interest
    if "high_credit" in granger_results and "low_credit" in granger_results:
        plot_regime_comparison(granger_results, "high_credit", "low_credit", method="granger")
    if dynotears_results and "high_credit" in dynotears_results and "low_credit" in dynotears_results:
        plot_regime_comparison(dynotears_results, "high_credit", "low_credit", method="dynotears")

    # Consensus heatmaps
    if comparison_results:
        for label, res in comparison_results.items():
            if "consensus" in res:
                plot_consensus_heatmap(res["consensus"], label=label)

    print("\n[Visualizations] All plots saved to evaluation/plots/")
