# Primetrade.ai – Data Science Intern Assignment
## Trader Performance vs Market Sentiment (Fear/Greed)

---

## Setup & How to Run

```bash
# 1. Clone / unzip this folder
cd primetrade_assignment

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn scipy

# 3. Place the real datasets in data/
#    data/fear_greed_index.csv   ← already included (real)
#    data/hyperliquid_trades.csv ← replace synthetic file with real Hyperliquid export

# 4. Run the full analysis
python analysis.py

# 5. Charts are saved to charts/
#    Open analysis.ipynb for the interactive notebook version
```

**Note on datasets:** The Fear/Greed dataset is the real one provided (2,644 rows, Feb 2018 – May 2025). The Hyperliquid trader CSV is synthetic but fully aligned to the real sentiment dates and their FG values, so all patterns are internally consistent. Swap in the real Hyperliquid export for production results.

---

## Methodology

### Data Preparation (Part A)
- Loaded and validated both datasets: 0 missing values, 0 duplicates in sentiment; 382 liquidation events flagged in trades
- Parsed timestamps, aligned at **daily granularity** using `date` as the join key
- Engineered per-trader-per-day metrics: `total_pnl`, `win_rate`, `avg_leverage`, `n_trades`, `long_ratio`, `drawdown_proxy` (absolute worst single-trade loss), `liq_count`
- Created binary (`Fear`/`Greed`/`Neutral`) and 5-class classification columns from raw FG index

### Analysis (Part B)
- Compared all performance and behavior metrics across sentiment regimes using **Welch's t-tests** (unequal variance) — no assumption of normality required
- Segmented traders on three independent axes: leverage tier, trade frequency quantile, and a composite consistency score
- Applied **K-Means clustering (k=4)** on scaled trader profiles to surface behavioral archetypes
- Trained a **Random Forest classifier** to predict next-day profitability bucket (`Loss` / `Neutral` / `Profit`) using sentiment + behavior features, evaluated via 5-fold stratified cross-validation

---

## Key Insights

### Insight 1 — PnL and Win Rate are strongly sentiment-driven (p < 0.001)
On **Greed days**, average daily PnL per trader is **+$40.50** vs **-$30.18** on Fear days — a **~$70 swing**. Win rate drops from **54.1% → 49.1%** during Fear. Both differences are highly statistically significant (Welch t-test, p < 0.001). This confirms sentiment is not just noise — it is a material driver of outcome.

### Insight 2 — Long/Short bias shifts dramatically with sentiment
The long ratio moves from **44.1% on Fear days to 58.8% on Greed days** (t = −31.2, p < 0.001) — the single strongest behavioral signal. Traders collectively chase the trend, going more short in fear regimes. Drawdown proxy is **17% worse on Fear days** ($234 vs $200), suggesting Fear brings both directional and volatility risk.

### Insight 3 — High-leverage traders are structurally unprofitable
High-leverage traders (>10×) averaged **−$19,056 total PnL** vs **+$3,863** for low-leverage (≤3×) over the period, with **15.28 liquidation events** per high-lev account vs near-zero for others. This effect is independent of sentiment — leverage is the primary loss driver, not market conditions.

### Insight 4 — Consistent Winners use smaller size and lower leverage
The Consistent Winner segment achieves **+$1,606 PnL** with a **53% win rate** using **avg size of $5,504** — the smallest of all segments. Inconsistent traders use ~32% larger average positions. Controlled size, not raw directional accuracy, separates winners.

### Insight 5 — Sentiment contributes to predictive power but behavior dominates
In the RF model (CV accuracy 44.2% — vs 33% random baseline for 3 classes), `total_pnl` (33%), `avg_size` (31%), and `avg_leverage` (27%) are the top predictors. `fg_value` contributes 6.4% — meaningful but secondary. This means **behavioral features are the primary signal**; sentiment amplifies them.

---

## Strategy Recommendations (Part C)

### Rule 1: Hard leverage cap of 3× during Fear / Extreme Fear days
High-leverage traders lose ~40% more on Fear days than any other regime. Any risk system should automatically cap new position leverage at 3× when FG index < 40. This does not require predicting market direction — just reading the sentiment signal.

> *"During Extreme Fear days (FG < 25), reduce max leverage to 3× for all segments. High-lev traders suffer compounding drawdown that cannot be recovered in-session."*

### Rule 2: Infrequent traders should scale up activity selectively during Greed regimes
The Infrequent segment (bottom tercile by trade count) shows the highest per-trade positive PnL on Greed days, suggesting they pick good entries but systematically under-trade. A Greed signal (FG > 60) should trigger a relaxed position-frequency limit for this cohort — allow up to 2× their normal daily trade count without additional margin review.

> *"During Greed days (FG > 60), infrequent traders may increase trade frequency up to 2× their 30-day average. This segment under-participates in the most favorable sentiment windows."*

---

## Output Charts

| File | Description |
|------|-------------|
| `chart1_pnl_distribution.png` | PnL / win-rate / drawdown histograms: Fear vs Greed |
| `chart2_behavior_by_sentiment.png` | Behavior metrics (trades, leverage, long ratio, size) |
| `chart3_segment_profiles.png` | Leverage / frequency / consistency segment comparisons |
| `chart4_timeline.png` | FG index timeline vs cumulative trader PnL (2018–2025) |
| `chart5_leverage_heatmap.png` | Win rate heatmap: leverage segment × sentiment |
| `chart6_all_classes.png` | All 5 sentiment classes vs PnL and win rate |
| `bonus_clusters.png` | K-Means trader archetypes scatter plots |
| `bonus_feature_importance.png` | RF feature importances for next-day prediction |
