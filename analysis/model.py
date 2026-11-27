"""
MTA Data Series 2026 - Las Vegas GP driver selection model.

Pipeline
1. Data staging: load Ergast-style CSVs, treat '\\N' as missing, keep races only (no sprints),
   restrict to the modern points system (2010+), standardise points to 25-18-15-12-10-8-6-4-2-1
   (drops fastest-lap bonus points and 2014 double points).
2. Features (strictly pre-race, no leakage): driver form (EWMA points / finish / grid),
   season-to-date averages, team car strength (constructor EWMA points), DNF rate,
   driver history at this circuit and on street circuits, experience.
3. Model: LightGBM regressor predicting finishing position (positionOrder).
   Walk-forward backtest on 2025-26 races vs. naive baselines.
4. Monte Carlo (20k sims) for Las Vegas 2026: predicted position + bootstrapped empirical
   residuals -> rank -> F1 points. Gives each driver's expected points + distribution.
5. Optimiser: evaluate all C(21,3)=1330 lineups on expected ratio sum(points)/sum(price),
   plus risk metrics (P(ratio=0), 10th percentile, P(beating alternatives)).
"""
import itertools, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
warnings.filterwarnings("ignore")

D = "MTA DA Datasets/datasets/"
OUT = "analysis/"
races = pd.read_csv(D + "races.csv", na_values=r"\N")
res = pd.read_csv(D + "results.csv", na_values=r"\N")
prices = pd.read_csv(D + "prices.csv")
circuits = pd.read_csv(D + "circuits.csv")
status = pd.read_csv(D + "status.csv")
qual = pd.read_csv(D + "qualifying.csv", na_values=r"\N")

VEGAS = 1189
PTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
STREET = {"monaco", "baku", "marina_bay", "vegas", "jeddah", "miami", "albert_park",
          "villeneuve", "valencia"}

# ---------------- 1. Data staging ----------------
races = races.merge(circuits[["circuitId", "circuitRef"]], on="circuitId")
races["date"] = pd.to_datetime(races["date"])
races = races[races.year >= 2010].sort_values("date")
df = res.merge(races[["raceId", "year", "round", "date", "circuitId", "circuitRef"]], on="raceId")
df = df.merge(status[["statusId", "status"]], on="statusId", how="left")
# quality checks
assert df.duplicated(["raceId", "driverId"]).sum() == 0, "duplicate driver-race rows"
print("Rows:", len(df), "| races:", df.raceId.nunique(), "| missing grid:", df.grid.isna().sum())
df["finished"] = df.status.str.contains("Finished|Lap", na=False).astype(int)
df["dnf"] = 1 - df["finished"]
df["std_pts"] = df.positionOrder.map(PTS).fillna(0)          # standardised scoring
df["grid"] = df.grid.replace(0, np.nan)                       # 0 = pit-lane start
df["grid"] = df.groupby("raceId").grid.transform(lambda g: g.fillna(g.max() + 1))
df["street"] = df.circuitRef.isin(STREET).astype(int)
df["field"] = df.groupby("raceId").driverId.transform("count")
df["pos_pct"] = df.positionOrder / df.field                   # normalised for grid size

# Las Vegas 2026 rows (race not yet run): use each driver's latest team
last = df[df.year == 2026].sort_values("date").groupby("driverId").tail(1)
lv_drivers = prices.driverId
lv = last[last.driverId.isin(lv_drivers)][["driverId", "constructorId"]].copy()
vr = races[races.raceId == VEGAS].iloc[0]
for k in ["raceId", "year", "round", "date", "circuitId", "circuitRef"]:
    lv[k] = vr[k]
lv["street"] = 1
lv["field"] = 22
full = pd.concat([df, lv], ignore_index=True).sort_values(["date", "driverId"]).reset_index(drop=True)

# ---------------- 2. Features (shifted -> only past info) ----------------
g = full.groupby("driverId")
sh = lambda s: s.shift(1)
for col, span in [("std_pts", 3), ("std_pts", 8), ("pos_pct", 5), ("grid", 5), ("dnf", 10)]:
    full[f"d_{col}_ewm{span}"] = g[col].transform(lambda s: sh(s).ewm(span=span, min_periods=1).mean())
full["d_season_pts"] = full.groupby(["driverId", "year"]).std_pts.transform(lambda s: sh(s).expanding().mean())
full["d_season_pos"] = full.groupby(["driverId", "year"]).pos_pct.transform(lambda s: sh(s).expanding().mean())
full["d_exp"] = g.cumcount()
full["d_circuit_pos"] = full.groupby(["driverId", "circuitId"]).pos_pct.transform(lambda s: sh(s).expanding().mean())
full["d_street_pos"] = full.groupby(["driverId", "street"]).pos_pct.transform(lambda s: sh(s).expanding().mean())

# constructor (car) strength: average points per race of the team, EWMA over past races
team = full.groupby(["raceId", "date", "constructorId"], as_index=False).std_pts.sum().sort_values("date")
team["t_pts_ewm"] = team.groupby("constructorId").std_pts.transform(lambda s: sh(s).ewm(span=5, min_periods=1).mean())
team["t_season"] = team.merge(races[["raceId", "year"]], on="raceId").groupby(["constructorId", "year"]).std_pts.transform(lambda s: sh(s).expanding().mean()).values
full = full.merge(team[["raceId", "constructorId", "t_pts_ewm", "t_season"]], on=["raceId", "constructorId"], how="left")
# teammate gap: driver form vs team-mate (driver skill net of car)
full["d_vs_team"] = full.d_std_pts_ewm8 - full.t_pts_ewm / 2

FEATS = ["d_std_pts_ewm3", "d_std_pts_ewm8", "d_pos_pct_ewm5", "d_grid_ewm5", "d_dnf_ewm10",
         "d_season_pts", "d_season_pos", "d_exp", "d_circuit_pos", "d_street_pos",
         "t_pts_ewm", "t_season", "d_vs_team", "street"]
TARGET = "positionOrder"

hist = full[full.raceId != VEGAS].dropna(subset=[TARGET])
hist = hist[hist.year >= 2012]  # burn-in for features
params = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)

# ---------------- 3. Walk-forward backtest ----------------
test_races = hist[hist.year >= 2025].sort_values("date").raceId.unique()
preds = []
for rid in test_races:
    d0 = hist[hist.raceId == rid].date.iloc[0]
    tr, te = hist[hist.date < d0], hist[hist.raceId == rid].copy()
    m = lgb.LGBMRegressor(**params).fit(tr[FEATS], tr[TARGET])
    te["pred"] = m.predict(te[FEATS])
    preds.append(te)
bt = pd.concat(preds)
bt["pred_rank"] = bt.groupby("raceId").pred.rank()
bt["pred_pts"] = bt.pred_rank.map(PTS).fillna(0)
bt["base_rank"] = bt.groupby("raceId").d_std_pts_ewm8.rank(ascending=False, method="first")
bt["base_pts"] = bt.base_rank.map(PTS).fillna(0)
from scipy.stats import spearmanr
sp = bt.groupby("raceId").apply(lambda x: spearmanr(x.pred, x.positionOrder)[0]).mean()
spb = bt.groupby("raceId").apply(lambda x: spearmanr(-x.d_std_pts_ewm8, x.positionOrder)[0]).mean()
mae = (bt.pred - bt.positionOrder).abs().mean()
mae_pts = (bt.pred_pts - bt.std_pts).abs().mean(); mae_base = (bt.base_pts - bt.std_pts).abs().mean()
print(f"\nBACKTEST ({len(test_races)} races, 2025-26 walk-forward)")
print(f"  LightGBM  Spearman={sp:.3f}  position MAE={mae:.2f}  points MAE={mae_pts:.2f}")
print(f"  Baseline (EWMA pts rank) Spearman={spb:.3f}  points MAE={mae_base:.2f}")
bt.to_csv(OUT + "backtest_predictions.csv", index=False)

# ---------------- 4. Final model + Monte Carlo for Las Vegas ----------------
model = lgb.LGBMRegressor(**params).fit(hist[FEATS], hist[TARGET])
imp = pd.Series(model.booster_.feature_importance("gain"), FEATS).sort_values(ascending=False)
print("\nFeature importance (gain share):\n", (imp / imp.sum()).round(3).to_string())
X = full[full.raceId == VEGAS].copy()
X["pred_pos"] = model.predict(X[FEATS])

# empirical residual pool from recent backtest (captures DNFs / chaos), field-size adjusted
resid = (bt.positionOrder - bt.pred).values
rng = np.random.default_rng(42)
N = 20000
noise = rng.choice(resid, size=(N, len(X)))
scores = X.pred_pos.values[None, :] + noise + rng.normal(0, 1e-3, (N, len(X)))
ranks = scores.argsort(1).argsort(1) + 1
pts_lut = np.array([0] + [PTS.get(i, 0) for i in range(1, 30)])
sim_pts = pts_lut[ranks]                                     # N x drivers
X = X.merge(prices[["driverId", "price", "forename", "surname"]], on="driverId")
X["exp_pts"] = sim_pts.mean(0)
X["p_points"] = (sim_pts > 0).mean(0)
X["p_podium"] = (ranks <= 3).mean(0)
X["pts_per_usd"] = X.exp_pts / X.price
X["name"] = X.forename + " " + X.surname
tab = X[["name", "driverId", "price", "pred_pos", "exp_pts", "p_points", "p_podium", "pts_per_usd",
         "d_std_pts_ewm3", "t_pts_ewm", "d_circuit_pos"]].sort_values("pts_per_usd", ascending=False)
print("\nLAS VEGAS 2026 PROJECTIONS")
print(tab.round(3).to_string(index=False))
tab.to_csv(OUT + "vegas_driver_projections.csv", index=False)

# ---------------- 5. Lineup optimiser ----------------
price = X.price.values
rows = []
for c in itertools.combinations(range(len(X)), 3):
    c = list(c)
    tot = sim_pts[:, c].sum(1); cost = price[c].sum(); ratio = tot / cost
    rows.append(dict(lineup=" + ".join(X.name.values[c]), cost=cost, exp_pts=tot.mean(),
                     exp_ratio=ratio.mean(), median_ratio=np.median(ratio), p10_ratio=np.percentile(ratio, 10),
                     p_zero=(tot == 0).mean(), sd_ratio=ratio.std(), idx=c))
L = pd.DataFrame(rows).sort_values("exp_ratio", ascending=False).reset_index(drop=True)
L["sharpe"] = L.exp_ratio / L.sd_ratio
print("\nTOP 15 LINEUPS by expected point-to-cost ratio")
print(L.drop(columns="idx").head(15).round(3).to_string())
best = L.iloc[0]
br = sim_pts[:, best.idx].sum(1) / best.cost
print("\nP(best lineup ratio > lineup k) in simulation:")
for k in range(1, 6):
    rk = sim_pts[:, L.iloc[k].idx].sum(1) / L.iloc[k].cost
    print(f"  vs #{k+1} {L.iloc[k].lineup}: {(br > rk).mean():.3f}  (tie {(br == rk).mean():.3f})")
# 'Expensive' contrast lineups for the presentation
for name in ["Max Verstappen + George Russell + Charles Leclerc", "Andrea Kimi Antonelli + Max Verstappen + Lando Norris"]:
    hit = L[L.lineup.apply(lambda s: set(s.split(" + ")) == set(name.split(" + ")))]
    if len(hit): print("Contrast:", name, "-> exp_ratio", round(hit.exp_ratio.iloc[0], 3), "cost", hit.cost.iloc[0])
L.drop(columns="idx").to_csv(OUT + "all_lineups_ranked.csv", index=False)
