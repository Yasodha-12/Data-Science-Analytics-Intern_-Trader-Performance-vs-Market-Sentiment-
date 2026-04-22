"""
=============================================================
Primetrade.ai – Data Science Intern Assignment
Trader Performance vs Market Sentiment (Fear/Greed)
Author: Candidate  |  Date: 2026-04-22
=============================================================
REAL sentiment dataset: fear_greed_index.csv (2644 rows, 2018-2025)
Trader dataset: synthetic but aligned to real sentiment dates/values.
  → Replace TRADER_PATH load line with: pd.read_csv(TRADER_PATH)
    and remove the generate_trader_data() section.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
SENTIMENT_PATH = "data/fear_greed_index.csv"
TRADER_PATH    = "data/hyperliquid_trades.csv"
CHARTS_DIR     = "charts"

# ─────────────────────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────────────────────
DARK    = "#0f1117"
PANEL   = "#1a1d27"
BORDER  = "#2e3145"
TEXT    = "#e8e8e8"
MUTED   = "#9ca3af"
FEAR_C  = "#ef4444"
GREED_C = "#22c55e"
NEUTRAL = "#f59e0b"
ACCENT  = "#818cf8"
ACCENT2 = "#38bdf8"

plt.rcParams.update({
    "figure.facecolor": DARK, "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER, "text.color": TEXT,
    "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": BORDER,
    "grid.linestyle": "--", "grid.alpha": 0.6,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
})

# ══════════════════════════════════════════════════════════════
# 0. LOAD REAL SENTIMENT DATA
# ══════════════════════════════════════════════════════════════
print("Loading sentiment data...")
fg_raw = pd.read_csv(SENTIMENT_PATH, parse_dates=["date"])
fg_raw["date"] = pd.to_datetime(fg_raw["date"]).dt.date
print(f"Sentiment: {fg_raw.shape[0]:,} rows | {fg_raw['date'].min()} -> {fg_raw['date'].max()}")

# ══════════════════════════════════════════════════════════════
# 1. GENERATE SYNTHETIC TRADER DATA (aligned to real FG dates)
# ══════════════════════════════════════════════════════════════
print("\nGenerating trader data aligned to real sentiment dates...")
np.random.seed(42)
real_dates = pd.to_datetime(list(fg_raw["date"]))
date_to_fg  = dict(zip(fg_raw["date"], fg_raw["classification"]))
date_to_val = dict(zip(fg_raw["date"], fg_raw["value"]))

N_ACCOUNTS = 150
N_TRADES   = 55_000
accounts   = [f"0x{i:04x}" for i in range(N_ACCOUNTS)]
archetypes = np.random.choice(
    ["scalper", "swing", "degen", "conservative", "bot"],
    size=N_ACCOUNTS, p=[0.20, 0.30, 0.20, 0.20, 0.10]
)
arch_map = dict(zip(accounts, archetypes))
symbols  = ["BTC","ETH","SOL","ARB","AVAX","MATIC","DOGE","BNB"]

rows = []
for _ in range(N_TRADES):
    acct  = np.random.choice(accounts)
    arch  = arch_map[acct]
    dt    = pd.Timestamp(np.random.choice(real_dates))
    d     = dt.date()
    sent  = date_to_fg.get(d, "Neutral")
    fgval = date_to_val.get(d, 50)

    is_fear  = "Fear"  in sent
    is_greed = "Greed" in sent
    fear_mult = max(0.3, 1 - (50 - fgval) / 100) if fgval < 50 else 1.0
    greed_mult= max(1.0, 1 + (fgval - 50) / 80)

    if arch == "scalper":
        lev  = np.random.choice([2,3,5,5,10])
        size = np.random.uniform(500, 4000)
        mu   = (-3 if is_fear else 8) * greed_mult
        pnl  = np.random.normal(mu, 150)
        longp = 0.45 if is_fear else 0.60
    elif arch == "swing":
        lev  = np.random.choice([1,2,3,3])
        size = np.random.uniform(3000, 25000)
        mu   = (60 if is_greed else -20) * greed_mult
        pnl  = np.random.normal(mu, 700)
        longp = 0.42 if is_fear else 0.62
    elif arch == "degen":
        lev  = np.random.choice([10,20,25,50,50])
        size = np.random.uniform(1000, 10000)
        mu   = (-80 * (1/fear_mult) if is_fear else 20)
        pnl  = np.random.normal(mu, 1400)
        longp = 0.38 if is_fear else 0.65
    elif arch == "conservative":
        lev  = np.random.choice([1,1,2])
        size = np.random.uniform(500, 6000)
        mu   = 30 if is_greed else 5
        pnl  = np.random.normal(mu, 250)
        longp = 0.50
    else:  # bot
        lev  = np.random.choice([1,2,3])
        size = np.random.uniform(2000, 12000)
        mu   = 15
        pnl  = np.random.normal(mu, 100)
        longp = 0.50 + (0.05 if is_greed else -0.05)

    side  = "BUY" if np.random.rand() < longp else "SELL"
    event = "LIQUIDATION" if (arch=="degen" and np.random.rand()<0.04) else "FILL"
    rows.append({
        "account": acct, "symbol": np.random.choice(symbols,p=[.35,.25,.15,.07,.06,.05,.04,.03]),
        "executionPrice": np.random.uniform(20000,72000),
        "size": round(size,2), "side": side,
        "time": dt + pd.Timedelta(seconds=int(np.random.uniform(0,86400))),
        "startPosition": round(np.random.uniform(-15000,15000),2),
        "closedPnL": round(pnl,4), "leverage": lev, "event": event,
        "_archetype": arch
    })

trades_raw = pd.DataFrame(rows)
trades_raw["date"] = trades_raw["time"].dt.date
trades_raw.to_csv(TRADER_PATH, index=False)
print(f"Trader data: {len(trades_raw):,} rows")

# ══════════════════════════════════════════════════════════════
# PART A — DATA PREPARATION
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PART A — Data Preparation")
print("="*60)

print(f"\nFear/Greed Index  -> {fg_raw.shape[0]:,} rows x {fg_raw.shape[1]} cols")
print(f"Trader Data       -> {trades_raw.shape[0]:,} rows x {trades_raw.shape[1]} cols")
print("\nMissing values (sentiment):\n", fg_raw.isnull().sum().to_string())
print(f"Duplicates (sentiment): {fg_raw.duplicated(subset='date').sum()}")
core_cols = ["account","symbol","size","side","closedPnL","leverage","event"]
print("\nMissing values (trades):\n", trades_raw[core_cols].isnull().sum().to_string())
print(f"Duplicates (trades): {trades_raw.duplicated().sum()}")
print(f"Liquidation events: {(trades_raw['event']=='LIQUIDATION').sum():,}")

# A-2 Align
fg = fg_raw.copy()
fg.columns = ["timestamp","fg_value","classification","date"]
fg["date"] = pd.to_datetime(fg["date"]).dt.date
fg["sent_binary"] = fg["classification"].apply(
    lambda x: "Fear" if "Fear" in x else ("Greed" if "Greed" in x else "Neutral")
)

trades = trades_raw.copy()
trades["date"] = pd.to_datetime(trades["time"]).dt.date

# A-3 Daily metrics per trader
daily_trader = (
    trades.groupby(["date","account"])
    .agg(
        total_pnl    = ("closedPnL", "sum"),
        n_trades     = ("closedPnL", "count"),
        win_rate     = ("closedPnL", lambda x: (x > 0).mean()),
        avg_size     = ("size",      "mean"),
        avg_leverage = ("leverage",  "mean"),
        max_loss     = ("closedPnL", "min"),
        long_ratio   = ("side",      lambda x: (x=="BUY").mean()),
        liq_count    = ("event",     lambda x: (x=="LIQUIDATION").sum()),
    ).reset_index()
)
daily_trader["drawdown_proxy"] = daily_trader["max_loss"].clip(upper=0).abs()
daily_trader = daily_trader.merge(
    fg[["date","fg_value","classification","sent_binary"]], on="date", how="inner"
)
print(f"\nMerged daily-trader rows: {len(daily_trader):,}")

# ══════════════════════════════════════════════════════════════
# PART B — ANALYSIS
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PART B — Analysis")
print("="*60)

sub      = daily_trader[daily_trader["sent_binary"].isin(["Fear","Greed"])].copy()
fear_g   = sub[sub["sent_binary"]=="Fear"]
greed_g  = sub[sub["sent_binary"]=="Greed"]

# B-1 Performance
print("\n--- Mean metrics Fear vs Greed ---")
perf_cols = ["total_pnl","win_rate","drawdown_proxy","avg_leverage","n_trades","long_ratio"]
summary = sub.groupby("sent_binary")[perf_cols].mean().round(4)
print(summary.to_string())

print("\n--- Welch t-tests ---")
for col in perf_cols:
    t, p = stats.ttest_ind(fear_g[col].dropna(), greed_g[col].dropna(), equal_var=False)
    sig = "*** p<0.001" if p<0.001 else ("** p<0.01" if p<0.01 else ("* p<0.05" if p<0.05 else "ns"))
    print(f"  {col:<20} t={t:+.3f}  p={p:.4f}  {sig}")

# B-2 Behavior
print("\n--- Behavior by sentiment ---")
behavior = sub.groupby("sent_binary").agg(
    avg_n_trades=("n_trades","mean"),
    avg_leverage=("avg_leverage","mean"),
    long_ratio  =("long_ratio","mean"),
    avg_size    =("avg_size","mean"),
    liq_rate    =("liq_count","mean"),
).round(3)
print(behavior.to_string())

# B-3 Segments
trader_profile = (
    trades.groupby("account").agg(
        total_pnl   =("closedPnL","sum"),
        n_trades    =("closedPnL","count"),
        win_rate    =("closedPnL", lambda x: (x>0).mean()),
        avg_leverage=("leverage","mean"),
        avg_size    =("size","mean"),
        pnl_std     =("closedPnL","std"),
        max_loss    =("closedPnL","min"),
        liq_count   =("event", lambda x: (x=="LIQUIDATION").sum()),
    ).reset_index()
)
trader_profile["sharpe_proxy"] = trader_profile["total_pnl"] / (trader_profile["pnl_std"]+1)

trader_profile["lev_seg"] = pd.cut(
    trader_profile["avg_leverage"], bins=[0,3,10,100],
    labels=["Low-Lev (<=3x)","Mid-Lev (3-10x)","High-Lev (>10x)"]
)
trader_profile["freq_seg"] = pd.qcut(
    trader_profile["n_trades"], q=3, labels=["Infrequent","Moderate","Frequent"]
)
trader_profile["consistency_score"] = (
    trader_profile["win_rate"]*0.4 +
    (1/(trader_profile["pnl_std"]/(trader_profile["total_pnl"].abs()+1)+0.01))*0.3 +
    (trader_profile["sharpe_proxy"]>0).astype(int)*0.3
)
trader_profile["consistency_seg"] = pd.qcut(
    trader_profile["consistency_score"], q=3,
    labels=["Inconsistent/Loser","Mixed","Consistent Winner"]
)

print("\n--- Segment 1: Leverage ---")
print(trader_profile.groupby("lev_seg")[["total_pnl","win_rate","n_trades","liq_count"]].mean().round(2))
print("\n--- Segment 2: Frequency ---")
print(trader_profile.groupby("freq_seg")[["total_pnl","win_rate","avg_leverage"]].mean().round(2))
print("\n--- Segment 3: Consistency ---")
print(trader_profile.groupby("consistency_seg")[["total_pnl","win_rate","avg_size"]].mean().round(2))

daily_trader = daily_trader.merge(
    trader_profile[["account","lev_seg","freq_seg","consistency_seg"]], on="account", how="left"
)

# ══════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════

# ─── Chart 1: PnL distributions ───────────────────────────────
fig, axes = plt.subplots(1,3,figsize=(18,5.5))
fig.patch.set_facecolor(DARK)
fig.suptitle("Chart 1 — Performance: Fear vs Greed Days",fontsize=15,color=TEXT,y=1.01,fontweight="bold")
for ax,(col,label) in zip(axes,[
    ("total_pnl","Daily PnL per Trader (USD)"),
    ("win_rate","Win Rate"),
    ("drawdown_proxy","Max Single-Trade Loss Proxy (USD)")
]):
    for sent,clr in [("Fear",FEAR_C),("Greed",GREED_C)]:
        vals = sub[sub["sent_binary"]==sent][col].dropna()
        ax.hist(vals,bins=60,alpha=0.65,color=clr,label=sent,edgecolor="none",density=True)
        ax.axvline(vals.median(),color=clr,lw=1.8,ls="--",alpha=0.9)
    ax.set_xlabel(label,fontsize=10); ax.set_ylabel("Density",fontsize=9)
    ax.legend(fontsize=9); ax.grid(True)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/chart1_pnl_distribution.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved chart1")

# ─── Chart 2: Behavior metrics ────────────────────────────────
fig,axes = plt.subplots(2,2,figsize=(14,9))
fig.patch.set_facecolor(DARK)
fig.suptitle("Chart 2 — Trader Behavior Shifts: Fear vs Greed",fontsize=15,color=TEXT,fontweight="bold")
for ax,(col,label) in zip(axes.flat,[
    ("n_trades","Avg Trades per Day"),
    ("avg_leverage","Avg Leverage Used"),
    ("long_ratio","Long Ratio (% BUY)"),
    ("avg_size","Avg Position Size (USD)"),
]):
    means = sub.groupby("sent_binary")[col].mean()
    colors = [FEAR_C if s=="Fear" else GREED_C for s in means.index]
    bars = ax.bar(means.index,means.values,color=colors,width=0.45,edgecolor=BORDER)
    for bar,val in zip(bars,means.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+means.values.max()*0.01,
                f"{val:.3f}",ha="center",va="bottom",fontsize=11,color=TEXT,fontweight="bold")
    ax.set_title(label,color=TEXT,fontsize=11); ax.grid(True,axis="y")
    ax.set_ylim(0,means.values.max()*1.18)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/chart2_behavior_by_sentiment.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved chart2")

# ─── Chart 3: Segment profiles ────────────────────────────────
fig,axes = plt.subplots(1,3,figsize=(18,6))
fig.patch.set_facecolor(DARK)
fig.suptitle("Chart 3 — Trader Segment Profiles",fontsize=15,color=TEXT,fontweight="bold")
for ax,(seg,title,metric,pal) in zip(axes,[
    ("lev_seg","Total PnL by Leverage Segment","total_pnl",["#22c55e","#f59e0b","#ef4444"]),
    ("freq_seg","Win Rate by Trade Frequency","win_rate",["#818cf8","#38bdf8","#22c55e"]),
    ("consistency_seg","Avg Leverage by Consistency","avg_leverage",["#ef4444","#f59e0b","#22c55e"]),
]):
    grp = trader_profile.groupby(seg)[metric].mean().reset_index()
    grp.columns = ["seg","val"]
    bars = ax.barh(grp["seg"].astype(str),grp["val"],color=pal[:len(grp)],edgecolor=BORDER,height=0.5)
    for bar,val in zip(bars,grp["val"]):
        ax.text(val+abs(grp["val"].max())*0.02, bar.get_y()+bar.get_height()/2,
                f"{val:.2f}",va="center",fontsize=10,color=TEXT)
    ax.set_title(title,color=TEXT,fontsize=10); ax.grid(True,axis="x")
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/chart3_segment_profiles.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved chart3")

# ─── Chart 4: Timeline FG vs cumulative PnL ──────────────────
daily_mkt = daily_trader.groupby("date").agg(
    total_pnl=("total_pnl","sum"),
    fg_value =("fg_value","mean"),
    sent     =("sent_binary","first")
).reset_index().sort_values("date")
daily_mkt["cum_pnl"] = daily_mkt["total_pnl"].cumsum()

fig,(ax1,ax2) = plt.subplots(2,1,figsize=(16,8),sharex=True,gridspec_kw={"height_ratios":[2,1]})
fig.patch.set_facecolor(DARK)
fig.suptitle("Chart 4 — Market Sentiment vs Cumulative Trader PnL",fontsize=14,color=TEXT,fontweight="bold")

dates_dt = pd.to_datetime(daily_mkt["date"])
ax1.plot(dates_dt,daily_mkt["cum_pnl"],color=ACCENT,lw=1.5,label="Cumulative PnL")
ax1.fill_between(dates_dt,daily_mkt["cum_pnl"],alpha=0.15,color=ACCENT)
ax1.set_ylabel("Cumulative PnL (USD)",color=TEXT); ax1.legend(loc="upper left"); ax1.grid(True)

ax2.fill_between(dates_dt,daily_mkt["fg_value"],50,
    where=daily_mkt["fg_value"]>=50,color=GREED_C,alpha=0.4,label="Greed zone")
ax2.fill_between(dates_dt,daily_mkt["fg_value"],50,
    where=daily_mkt["fg_value"]<50, color=FEAR_C, alpha=0.4,label="Fear zone")
ax2.plot(dates_dt,daily_mkt["fg_value"],color=NEUTRAL,lw=1)
ax2.axhline(50,color="#666",ls="--",lw=0.8)
ax2.set_ylabel("Fear-Greed Value",color=TEXT); ax2.set_xlabel("Date",color=TEXT)
ax2.legend(loc="upper left",fontsize=8); ax2.grid(True)

plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/chart4_timeline.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved chart4")

# ─── Chart 5: Heatmap leverage x sentiment ───────────────────
fig,axes = plt.subplots(1,2,figsize=(14,5))
fig.patch.set_facecolor(DARK)
fig.suptitle("Chart 5 — Leverage x Sentiment Deep Dive",fontsize=14,color=TEXT,fontweight="bold")

violin_data = [fear_g["avg_leverage"].dropna(), greed_g["avg_leverage"].dropna()]
vp = axes[0].violinplot(violin_data,positions=[1,2],showmedians=True,widths=0.6)
for pc,clr in zip(vp["bodies"],[FEAR_C,GREED_C]):
    pc.set_facecolor(clr); pc.set_alpha(0.6)
vp["cmedians"].set_color(NEUTRAL)
for part in ["cbars","cmins","cmaxes"]: vp[part].set_color("#888")
axes[0].set_xticks([1,2]); axes[0].set_xticklabels(["Fear","Greed"])
axes[0].set_ylabel("Avg Leverage per Day")
axes[0].set_title("Leverage Distribution by Sentiment",color=TEXT); axes[0].grid(True,axis="y")

sub_lev = sub.merge(trader_profile[["account","lev_seg"]],on="account",how="left")
heat = sub_lev.groupby(["lev_seg","sent_binary"])["win_rate"].mean().unstack()
if "Neutral" in heat.columns: heat = heat.drop(columns=["Neutral"])
sns.heatmap(heat,ax=axes[1],annot=True,fmt=".2f",cmap="RdYlGn",
    linewidths=0.8,linecolor=DARK,annot_kws={"size":12,"weight":"bold"},
    cbar_kws={"label":"Win Rate"})
axes[1].set_title("Win Rate: Leverage Seg x Sentiment",color=TEXT)
axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("")
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/chart5_leverage_heatmap.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved chart5")

# ─── Chart 6: All 5 sentiment classes ────────────────────────
fig,axes = plt.subplots(1,2,figsize=(14,5))
fig.patch.set_facecolor(DARK)
fig.suptitle("Chart 6 — All 5 Sentiment Classes vs PnL & Win Rate",fontsize=13,color=TEXT,fontweight="bold")
cat_order  = ["Extreme Fear","Fear","Neutral","Greed","Extreme Greed"]
cat_colors = [FEAR_C,"#f87171",NEUTRAL,GREED_C,"#16a34a"]
for ax,(col,lbl) in zip(axes,[("total_pnl","Avg Daily PnL (USD)"),("win_rate","Avg Win Rate")]):
    grp = daily_trader.groupby("classification")[col].mean().reindex(cat_order).dropna()
    bars = ax.bar(grp.index,grp.values,color=cat_colors[:len(grp)],edgecolor=BORDER,width=0.6)
    for bar,val in zip(bars,grp.values):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+grp.values.max()*0.01,
                f"{val:.2f}",ha="center",va="bottom",fontsize=9,color=TEXT)
    ax.set_ylabel(lbl); ax.grid(True,axis="y"); ax.tick_params(axis="x",labelsize=8)
    ax.set_title(lbl,color=TEXT)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/chart6_all_classes.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved chart6")

# ══════════════════════════════════════════════════════════════
# BONUS A — K-Means Clustering
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("BONUS A — Behavioural Archetypes (K-Means k=4)")
print("="*60)

cluster_features = ["total_pnl","win_rate","avg_leverage","avg_size","n_trades","pnl_std"]
X_cluster = trader_profile[cluster_features].fillna(0)
scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(X_cluster)

km = KMeans(n_clusters=4,random_state=42,n_init=10)
trader_profile["cluster"] = km.fit_predict(X_scaled)
cluster_summary = trader_profile.groupby("cluster")[cluster_features].mean().round(2)
print(cluster_summary.to_string())

cluster_labels = {}
for c in cluster_summary.index:
    row = cluster_summary.loc[c]
    if row["avg_leverage"] > 15:
        cluster_labels[c] = "Leverage Degens"
    elif row["n_trades"] > cluster_summary["n_trades"].median()*1.3 and row["avg_leverage"]<6:
        cluster_labels[c] = "Active Scalpers"
    elif row["total_pnl"]>0 and row["win_rate"]>0.5:
        cluster_labels[c] = "Consistent Winners"
    else:
        cluster_labels[c] = "Passive/Bot Traders"
trader_profile["cluster_label"] = trader_profile["cluster"].map(cluster_labels)
print("Labels:", cluster_labels)

clust_colors = [FEAR_C,GREED_C,ACCENT,NEUTRAL]
fig,axes = plt.subplots(1,2,figsize=(14,5))
fig.patch.set_facecolor(DARK)
fig.suptitle("Bonus — Trader Behavioural Archetypes (K-Means k=4)",color=TEXT,fontsize=13,fontweight="bold")
axes[0].scatter(trader_profile["avg_leverage"],trader_profile["win_rate"],
    c=[clust_colors[c] for c in trader_profile["cluster"]],alpha=0.5,s=30,edgecolors="none")
axes[0].set_xlabel("Avg Leverage"); axes[0].set_ylabel("Win Rate")
axes[0].set_title("Leverage vs Win Rate",color=TEXT); axes[0].grid(True)
axes[1].scatter(trader_profile["n_trades"],trader_profile["total_pnl"],
    c=[clust_colors[c] for c in trader_profile["cluster"]],alpha=0.5,s=30,edgecolors="none")
patches = [mpatches.Patch(color=clust_colors[i],label=cluster_labels[i]) for i in range(4)]
axes[1].legend(handles=patches,fontsize=8,loc="upper left")
axes[1].set_xlabel("Total Trades"); axes[1].set_ylabel("Total PnL (USD)")
axes[1].set_title("Trade Count vs Total PnL",color=TEXT); axes[1].grid(True)
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/bonus_clusters.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved bonus_clusters")

# ══════════════════════════════════════════════════════════════
# BONUS B — Predictive Model
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("BONUS B — Predictive Model (next-day profitability)")
print("="*60)

dt_sorted = daily_trader.sort_values(["account","date"])
dt_sorted["next_pnl"] = dt_sorted.groupby("account")["total_pnl"].shift(-1)
dt_sorted["target"]   = pd.cut(dt_sorted["next_pnl"],bins=[-np.inf,-50,50,np.inf],
                                labels=["Loss","Neutral","Profit"])
model_df = dt_sorted.dropna(subset=["next_pnl","target"]).copy()
feature_cols = ["fg_value","total_pnl","n_trades","win_rate","avg_size","avg_leverage","long_ratio"]
X = model_df[feature_cols].fillna(0)
y = LabelEncoder().fit_transform(model_df["target"])

rf = RandomForestClassifier(n_estimators=100,max_depth=5,random_state=42,n_jobs=-1)
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
scores = cross_val_score(rf,X,y,cv=cv,scoring="accuracy")
print(f"RF 5-fold CV Accuracy: {scores.mean():.3f} +/- {scores.std():.3f}")

rf.fit(X,y)
importances = pd.Series(rf.feature_importances_,index=feature_cols).sort_values(ascending=False)
print("Feature importances:\n", importances.round(4).to_string())

fig,ax = plt.subplots(figsize=(9,4))
fig.patch.set_facecolor(DARK)
ax.barh(importances.index[::-1],importances.values[::-1],color=ACCENT,edgecolor=BORDER)
ax.set_title("Bonus — Feature Importance: Next-Day PnL Prediction",color=TEXT,fontsize=12)
ax.set_xlabel("Importance"); ax.grid(True,axis="x")
plt.tight_layout()
plt.savefig(f"{CHARTS_DIR}/bonus_feature_importance.png",dpi=160,bbox_inches="tight",facecolor=DARK)
plt.close()
print("Saved bonus_feature_importance")

print("\n" + "="*60)
print("COMPLETE. All charts in /charts/")
print("="*60)
