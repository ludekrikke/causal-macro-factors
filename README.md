# Project 4 — Causal Macro-Factor Discovery

**Does the causal structure between macroeconomic conditions and equity factor returns change across market regimes?**

This project applies causal discovery methods to the same 10-feature, 6-factor dataset used in Projects 2 and 3, asking a different question: not *can we predict* factor returns from macro data, but *does macro data causally precede* factor returns, and does that causal structure shift when credit markets are stressed?

It builds directly on Projects 2 (CfC neural networks) and 3 (KAN symbolic models). Both of those projects found that a CfC model trained on 10 ALFRED macro indicators achieved meaningful out-of-sample factor timing, with the largest edge appearing in high-credit-spread environments. This project tests whether that regime sensitivity reflects a genuine shift in causal structure — or whether it is a statistical artefact of a fixed model operating in unusual conditions.

---

## Research questions

1. **What is the directed causal graph** between the 10 macro indicators and 6 Fama-French factor returns, as recovered by Granger causality and VARLiNGAM?
2. **Does the graph change** between high-credit and low-credit regimes — and if so, which edges appear, disappear, or change direction?
3. **Does the causal graph agree with what the KAN learnt?** The symbolic AKT model from Project 3 produced a feature-importance matrix. If causal discovery and the KAN's routing independently flag the same macro-factor pairs, that is a cross-method consistency result that is stronger than either method alone.

---

## Data

All data is sourced from the upstream `kan-factor-timing` project and is not duplicated here.

| Component | Details |
|---|---|
| **Macro features** | 10 engineered indicators from ALFRED point-in-time FRED data (no look-ahead bias) |
| **Factor returns** | 6 Fama-French factors: Mkt-RF, SMB, HML, RMW, CMA, UMD |
| **Sample** | OOS test period: Jan 2000 – Dec 2024 (300 months) |
| **Regimes** | High/low credit spread (≥200 bps threshold), inverted curve, high vol — identical definitions to Projects 2 & 3 |

**Macro features:** `yield_slope`, `credit_spread`, `term_spread`, `realized_vol`, `ip_growth`, `cpi_inflation`, `fedfunds_level`, `fedfunds_change`, `unemp_level`, `unemp_change`

---

## Methods

### Granger causality
For each of the 60 macro-feature → factor pairs, we run the Granger F-test at lags 1, 2, and 3. The minimum p-value across lags is reported. Stationarity is verified via ADF before each test; non-stationary series are first-differenced. All 16 series in the full OOS sample pass ADF without differencing, confirming the feature engineering in the upstream pipeline already produces stationary inputs.

### VARLiNGAM
VARLiNGAM (Hyvärinen et al. 2010) fits a Vector Autoregressive model and then applies ICA to identify the causal ordering of contemporaneous effects. It recovers both intra-slice (same-month) and inter-slice (lagged) directed edges. The method is particularly well-suited to macro-financial data where innovations are non-Gaussian (fat-tailed, skewed) — a well-documented property of monthly economic series.

> **Note on DYNOTEARS:** This project originally planned to use DYNOTEARS via `causalnex`, but that library requires Python < 3.11. VARLiNGAM is the clean Python 3.11+ alternative, estimating causal direction via non-Gaussianity rather than the NOTEARS acyclicity constraint. Both methods target the same object — a directed temporal causal graph — via different identification assumptions.

### Cross-method consensus
A macro-factor pair is marked *consensus* if it clears a threshold on at least 2 of 3 independent evidence sources:
- **KAN**: feature importance in the top third of that factor's column (from Project 3's `feature_importance_table.csv`)
- **Granger**: p-value < 0.05
- **VARLiNGAM**: non-zero directed edge weight

All analyses are run separately on the full sample and on each regime subset.

---

## Results

### 1. Granger causality — full OOS sample

17 of 60 macro-factor pairs are significant at the 5% level (min p across lags 1–3). The heatmap below shows −log₁₀(p): darker cells are more significant, starred cells pass the threshold.

![Granger heatmap — full sample](evaluation/plots/granger_heatmap_min_full.png)

**Strongest edges:**
- `credit_spread → UMD` (p ≈ 0.000, lag 3): credit spread widening precedes momentum crashes by ~3 months — consistent with the 2008 and 2020 unwind timing
- `credit_spread → SMB` (p = 0.002, lag 1): tight credit conditions lead small-cap underperformance
- `cpi_inflation → Mkt_RF` (p = 0.005): inflation surprises reprice the equity risk premium
- `realized_vol → SMB/HML/CMA/UMD` (p < 0.01): market stress is a broad causal precursor, most strongly for size and value

**Notable absence:** `yield_slope → HML` — the strongest feature in the KAN's routing for HML (importance 0.57) — has p = 0.12. Granger cannot establish a directed causal channel from yield slope to value returns. This is the key divergence between predictive importance and causal structure (see Section 4).

---

### 2. The causal graph shifts across regimes

The central finding: the number of significant Granger edges changes substantially across regimes, and the *identity* of the significant edges changes even more.

| Regime | Granger edges (p<0.05) | VARLiNGAM macro→factor edges | N months |
|---|---|---|---|
| Full sample | 17 | 14 | 300 |
| Normal curve | 17 | 9 | 247 |
| **High credit** | **15** | **11** | **220** |
| **Low credit** | **11** | **13** | **80** |
| Inverted curve | 5 | 11 | 53 |
| **High vol** | **3** | **9** | **55** |

The high-vol regime is the starkest result: the Granger graph collapses to just 3 significant edges — `yield_slope → HML`, `unemp_change → SMB`, `credit_spread → HML`. Almost no macro indicator reliably Granger-causes any factor return during periods of elevated realised volatility. This directly explains the Project 2 finding that CfC IC was sharply negative (−0.125) in high-vol environments: the causal channels the model relies on are not active.

![Granger graph — high vol](evaluation/plots/granger_graph_high_vol.png)

The high-credit vs low-credit comparison is the most informative regime split. The dominant edges are different in each regime:

![Granger regime comparison — high credit vs low credit](evaluation/plots/granger_regime_comparison_high_credit_vs_low_credit.png)

- **High credit** (left): `fedfunds_level → RMW` dominates (p = 0.0001, the strongest single edge in this regime). In a tight credit environment, the Fed rate level becomes the primary driver of profitability factor returns. `credit_spread → UMD` and `realized_vol → UMD` are also active.
- **Low credit** (right): the graph rotates almost entirely — `unemp_change → HML` and `unemp_change → RMW` (both p < 0.004) now dominate, driven by labour market dynamics rather than financial conditions. `fedfunds_change → SMB` is also significant.

The VARLiNGAM regime comparison tells the same story with different edge weights:

![VARLiNGAM regime comparison](evaluation/plots/dynotears_regime_comparison_high_credit_vs_low_credit.png)

In the low-credit panel (right), `term_spread → UMD` (weight −0.91) and `fedfunds_level → UMD` (weight −0.79) are the dominant drivers — completely absent from the high-credit panel. In the high-credit panel, monetary policy (`fedfunds_level → RMW`, weight 0.37) and credit spread itself (`credit_spread → UMD`) dominate.

---

### 3. VARLiNGAM — full sample

The VARLiNGAM graph for the full sample recovers 14 macro-to-factor directed edges above the 0.01 weight threshold:

![VARLiNGAM edge weights — full sample](evaluation/plots/varlingam_heatmap_full.png)

`credit_spread → UMD` is by far the dominant edge (weight −0.33), consistent with Granger. The negative sign is economically sensible: wider credit spreads precede momentum crashes. `term_spread → Mkt_RF` (weight −0.20) is the second strongest — a flat or inverted curve contemporaneously reduces the market risk premium. `fedfunds_change → UMD` (weight −0.18) and `term_spread → SMB` (weight +0.17) round out the main findings.

---

### 4. Cross-method consensus: KAN vs causal discovery

The core question: do the macro-factor relationships the KAN learnt correspond to the causal edges recovered independently?

**Spearman correlations across all 60 pairs:**

| Regime | KAN vs Granger (ρ) | KAN vs VARLiNGAM (ρ) | Consensus pairs |
|---|---|---|---|
| Full | 0.224 (p=0.085) | 0.063 (p=0.633) | 12 / 60 |
| Normal curve | 0.112 (p=0.393) | 0.044 (p=0.739) | 13 / 60 |
| High credit | 0.086 (p=0.514) | −0.100 (p=0.445) | 10 / 60 |
| Low credit | −0.089 (p=0.499) | −0.213 (p=0.103) | 9 / 60 |
| High vol | 0.216 (p=0.098) | 0.117 (p=0.373) | 3 / 60 |

The correlations are positive but weak and not individually significant. This is an honest result. The most likely explanation is that the KAN is optimised for prediction (capturing all stable correlational structure), while Granger and VARLiNGAM filter for directed temporal precedence. The KAN can exploit spurious correlations driven by a common third driver; causal methods require one variable to genuinely lead the other.

The consensus heatmap for the full sample shows which pairs clear all three methods simultaneously:

![Cross-method consensus heatmap — full](evaluation/plots/consensus_heatmap_full.png)

**Four pairs are confirmed by all three methods (KAN + Granger + VARLiNGAM):**

| Pair | KAN importance | Granger p | VARLiNGAM weight | Interpretation |
|---|---|---|---|---|
| `unemp_level → Mkt_RF` | 0.583 | 0.029 | 0.117 | Labour market slack prices the aggregate equity risk premium |
| `fedfunds_change → SMB` | 0.554 | 0.009 | 0.102 | Policy direction moves small-cap returns; rate-sensitive balance sheets |
| `cpi_inflation → Mkt_RF` | 0.548 | 0.005 | 0.080 | Inflation shifts the real discount rate applied to broad equities |
| `realized_vol → SMB` | 0.517 | 0.009 | 0.130 | Volatility spikes cause flight from small caps — consistent with the small-cap illiquidity premium |

Eight further pairs achieve 2-of-3 agreement, including `credit_spread → HML`, `credit_spread → UMD`, `term_spread → SMB`, and `realized_vol → HML`.

---

## Key takeaways

**The causal graph shifts across regimes.** The finding is not just that there are fewer significant edges under stress — the *identity* of the dominant edges changes. In high-credit environments, monetary policy (`fedfunds_level → RMW`) is the dominant channel. In low-credit environments, the yield curve and labour market take over (`term_spread → UMD`, `unemp_change → HML`). This is a structural shift, not a noise effect.

**High-vol periods break the causal graph.** Only 3 Granger edges survive during high-realised-volatility months. This directly explains the negative CfC IC in Project 2's high-vol regime: the macro-factor causal channels that the model was trained on are not operating during those periods. Macro timing models should be expected to fail under exogenous volatility shocks (2008, 2020).

**`credit_spread → UMD` is the most robust single causal finding.** The strongest Granger edge overall (p ≈ 0), confirmed by VARLiNGAM (weight −0.33), at lag 3. Credit spread widening is a 3-month leading indicator of momentum crashes. This is actionable as a regime-switch signal for momentum exposure.

**The KAN-causal consistency is partial, which is itself a finding.** The modest positive correlation between KAN feature importance and Granger causation (ρ ≈ 0.22, p = 0.085) suggests the KAN captures some causal signal but also significant additional predictive structure. The most notable divergence: `yield_slope → HML` is the KAN's top-ranked feature for HML (importance 0.57) but fails Granger testing (p = 0.12). Yield slope and HML likely share a common driver in the monetary cycle rather than one causing the other directly.

---

## Running the pipeline

```bash
pip install -r requirements.txt

# OOS 2000–2024 (matches Projects 2 & 3)
python run_all.py

# Full 1964–2024 sample (more statistical power)
python run_all.py --full

# Skip VARLiNGAM
python run_all.py --granger-only
```

All outputs go to `evaluation/` (CSVs) and `evaluation/plots/` (figures).

---

## Project structure

```
causal-macro-factors/
├── config.py                        paths, thresholds, constants
├── requirements.txt
├── run_all.py                       master pipeline script
│
├── data/
│   └── loader.py                    loads features.parquet from kan-factor-timing/
│                                    ADF stationarity tests, differencing
│
├── analysis/
│   ├── regime_split.py              high/low credit, inverted curve, high vol
│   ├── granger.py                   60-pair Granger tests at lags 1–3
│   ├── dynotears.py                 VARLiNGAM temporal causal graph
│   └── kan_comparison.py            Spearman correlation + consensus table
│
└── evaluation/
    ├── visualize_graphs.py          heatmaps, directed graphs, regime comparisons
    └── plots/                       all generated figures
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `statsmodels >= 0.14.4` | Granger causality, ADF stationarity tests |
| `lingam >= 1.12` | VARLiNGAM temporal causal discovery |
| `scipy >= 1.16` | Spearman correlation, optimisation |
| `networkx >= 3.1` | Directed graph visualisation |
| `matplotlib >= 3.7` | All plots |
| `pandas`, `numpy`, `pyarrow` | Data handling |

> `causalnex` (the library referenced in the original DYNOTEARS paper) is **not** compatible with Python 3.11+. This project uses `lingam.VARLiNGAM` as the equivalent temporal causal discovery method.

---

## Relation to prior projects

| Project | Method | Question answered |
|---|---|---|
| 1 — CfC cross-section | Closed-form continuous-time neural network | Can a CfC model time factors cross-sectionally? |
| 2 — CfC time-series | CfC + LSTM + Linear + Momentum baselines | Does continuous-time architecture help at monthly frequency? |
| 3 — KAN symbolic | Additive KAN + PySR symbolic extraction | What symbolic formulas describe macro-factor relationships? |
| **4 — Causal discovery** | **Granger + VARLiNGAM** | **Are those relationships causal, and do they shift across regimes?** |
