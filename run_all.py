"""Master script — runs the full causal discovery pipeline.

Usage:
    python run_all.py              # OOS period (2000–2024, matches Projects 2 & 3)
    python run_all.py --full       # Full sample (1964–2024, more statistical power)
    python run_all.py --granger-only   # Skip DYNOTEARS (no causalnex required)
    python run_all.py --lambda-grid    # Run DYNOTEARS lambda sweep before main run

Pipeline stages:
  1. Stationarity check on all 16 series
  2. Granger causality tests (all regimes, lags 1–3)
  3. DYNOTEARS causal graph recovery (all regimes)
  4. KAN cross-method comparison (all regimes)
  5. Visualizations (heatmaps, directed graphs, consensus plots)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import EVAL_DIR, PLOTS_DIR
from data.loader import load_features, stationarity_summary
from analysis.regime_split import regime_summary


def main():
    parser = argparse.ArgumentParser(description="Causal macro-factor analysis")
    parser.add_argument("--full", action="store_true",
                        help="Use full sample 1964–2024 instead of OOS 2000–2024")
    parser.add_argument("--granger-only", action="store_true",
                        help="Skip DYNOTEARS (only Granger + KAN comparison)")
    parser.add_argument("--lambda-grid", action="store_true",
                        help="Run DYNOTEARS lambda sweep to choose regularisation")
    args = parser.parse_args()

    oos_only = not args.full
    period_label = "full_sample_1964_2024" if args.full else "oos_2000_2024"

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  Causal Macro-Factor Analysis")
    print(f"  Period: {'full sample (1964–2024)' if args.full else 'OOS (2000–2024)'}")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Stage 1: Load data and show regime coverage
    # -----------------------------------------------------------------------
    print("\n--- Stage 1: Data loading and regime summary ---")
    df = load_features(oos_only=oos_only)
    print(f"  Loaded {len(df)} monthly observations ({df.index.min().date()} — {df.index.max().date()})")
    print(f"  Features: {list(df.columns[:10])}")

    print("\nStationarity of raw series:")
    stat = stationarity_summary(df)
    print(stat.to_string())
    stat.to_csv(EVAL_DIR / f"stationarity_raw_{period_label}.csv")

    regime_summary(df)

    # -----------------------------------------------------------------------
    # Stage 2: Granger causality
    # -----------------------------------------------------------------------
    print("\n--- Stage 2: Granger causality tests ---")
    from analysis.granger import run_all_granger
    granger_results = run_all_granger(oos_only=oos_only)

    # -----------------------------------------------------------------------
    # Stage 3: DYNOTEARS
    # -----------------------------------------------------------------------
    dynotears_results = {}
    if not args.granger_only:
        print("\n--- Stage 3: DYNOTEARS ---")

        if args.lambda_grid:
            from analysis.dynotears import run_lambda_grid
            print("  Running lambda grid sweep on full sample...")
            run_lambda_grid(df, label=period_label)

        from analysis.dynotears import run_all_dynotears
        dynotears_results = run_all_dynotears(oos_only=oos_only) or {}
    else:
        print("\n--- Stage 3: DYNOTEARS skipped (--granger-only) ---")

    # -----------------------------------------------------------------------
    # Stage 4: KAN cross-method comparison
    # -----------------------------------------------------------------------
    print("\n--- Stage 4: KAN cross-method comparison ---")
    from analysis.kan_comparison import run_all_comparison
    comparison_summary = run_all_comparison(granger_results, dynotears_results or None)

    # Also build per-regime consensus tables (stored on results dict for viz)
    comparison_full = {}
    for label in granger_results:
        from analysis.kan_comparison import build_consensus_table
        g_res = granger_results[label]
        d_res = dynotears_results.get(label) if dynotears_results else None
        consensus = build_consensus_table(g_res, d_res, label=label)
        comparison_full[label] = {"consensus": consensus}

    # -----------------------------------------------------------------------
    # Stage 5: Visualizations
    # -----------------------------------------------------------------------
    print("\n--- Stage 5: Visualizations ---")
    from evaluation.visualize_graphs import run_all_visualizations
    run_all_visualizations(granger_results, dynotears_results or None, comparison_full)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  Pipeline complete.  Key outputs:")
    print(f"  evaluation/granger_edges_full.csv       — significant Granger edges")
    print(f"  evaluation/varlingam_edges_full.csv     — VARLiNGAM edge list")
    print(f"  evaluation/kan_comparison_consensus_full.csv — cross-method pairs")
    print(f"  evaluation/plots/                       — all visualizations")
    print("=" * 70)


if __name__ == "__main__":
    main()
