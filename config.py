from pathlib import Path

ROOT = Path(__file__).parent
EVAL_DIR = ROOT / "evaluation"
PLOTS_DIR = EVAL_DIR / "plots"

# Upstream project data (read-only, never modified)
KAN_PROJECT = ROOT.parent / "kan-factor-timing"
FEATURES_PARQUET = KAN_PROJECT / "data" / "features.parquet"
KAN_FEATURE_IMPORTANCE = KAN_PROJECT / "evaluation" / "feature_importance_table.csv"
KAN_REGIME_IC = KAN_PROJECT / "evaluation" / "regime_ic.csv"

FEATURE_COLS = [
    "yield_slope",
    "credit_spread",
    "term_spread",
    "realized_vol",
    "ip_growth",
    "cpi_inflation",
    "fedfunds_level",
    "fedfunds_change",
    "unemp_level",
    "unemp_change",
]

FACTOR_COLS = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "UMD"]

# Out-of-sample period matching Projects 2 & 3
OOS_START = "2000-01-31"
OOS_END = "2024-12-31"

# Granger test settings
GRANGER_MAX_LAG = 3        # test lags 1, 2, 3
GRANGER_ALPHA = 0.05       # significance threshold for edge inclusion

# DYNOTEARS settings
DYNOTEARS_P = 2            # number of time lags in the dynamic model
DYNOTEARS_LAMBDA_W = 0.05  # L1 penalty on intra-slice edges
DYNOTEARS_LAMBDA_A = 0.05  # L1 penalty on inter-slice (lagged) edges

# Regime thresholds — identical to Projects 2 & 3
CREDIT_SPREAD_HIGH_BPS = 2.00   # credit_spread >= 2.00 → high-credit regime
YIELD_SLOPE_INVERTED = 0.00     # yield_slope <= 0.00 → inverted curve regime
REALIZED_VOL_HIGH = 0.20        # realized_vol >= 0.20 → high-vol regime
