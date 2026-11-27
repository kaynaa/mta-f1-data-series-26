"""
Do the unused tables add predictive signal? Ablation test on the main LightGBM model.
Adds lagged (pre-race only) features from pit_stops.csv, lap_times.csv and qualifying.csv,
re-runs the same walk-forward backtest (2024 warm-up, evaluate 44 races of 2025-26), and compares
accuracy and the realised point-to-cost ratio of each variant's 2026 picks.
Also compares street circuits vs permanent tracks on pit stops and lap-1 position changes.
Run from project root:  python analysis/feature_test.py
"""
import itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
warnings.filterwarnings("ignore")
exec(open("analysis/model.py", encoding="utf-8").read().split("# ---------------- 3.")[0])
rng = np.random.default_rng(7)
pits = pd.read_csv(D + "pit_stops.csv", na_values=r"\N")
laps = pd.read_csv(D + "lap_times.csv", na_values=r"\N", usecols=["raceId", "driverId", "lap", "position"])

# ---------- per driver-race raw values ----------
p = pits[pits.milliseconds <= 60000]                               # drop red-flag "stops" (>60 s)
drv_p = pits.groupby(["raceId", "driverId"]).stop.max().rename("n_stops").reset_index()
team_p = p.merge(full[["raceId", "driverId", "constructorId"]], on=["raceId", "driverId"]) \
          .groupby(["raceId", "constructorId"]).milliseconds.median().div(1000).rename("pit_sec").reset_index()
l1 = laps[laps.lap == 1][["raceId", "driverId", "position"]].rename(columns={"position": "lap1_pos"})
q = qual[["raceId", "driverId", "position"]].rename(columns={"position": "q_pos"})

F = full.merge(drv_p, on=["raceId", "driverId"], how="left").merge(team_p, on=["raceId", "constructorId"], how="left") \
        .merge(l1, on=["raceId", "driverId"], how="left").merge(q, on=["raceId", "driverId"], how="left")
F["lap1_gain"] = F.grid - F.lap1_pos                                 # + = gained places on lap 1
F["q_pct"] = F.q_pos / F.field
F = F.sort_values(["date", "driverId"]).reset_index(drop=True)
sh = lambda s: s.shift(1).ewm(span=8, min_periods=1).mean()
F["d_stops_ewm"] = F.groupby("driverId").n_stops.transform(sh)
F["d_lap1_ewm"] = F.groupby("driverId").lap1_gain.transform(sh)
F["d_q_ewm"] = F.groupby("driverId").q_pct.transform(sh)
tp = F.drop_duplicates(["raceId", "constructorId"])[["raceId", "date", "constructorId", "pit_sec"]].sort_values("date")
tp["t_pit_ewm"] = tp.groupby("constructorId").pit_sec.transform(sh)
F = F.merge(tp[["raceId", "constructorId", "t_pit_ewm"]], on=["raceId", "constructorId"], how="left")

VARIANTS = {"Base (14 features)": FEATS,
            "+ pit stops": FEATS + ["t_pit_ewm", "d_stops_ewm"],
            "+ lap-1 gains": FEATS + ["d_lap1_ewm"],
            "+ qualifying position": FEATS + ["d_q_ewm"],
            "+ all three": FEATS + ["t_pit_ewm", "d_stops_ewm", "d_lap1_ewm", "d_q_ewm"]}
H = F[(F.raceId != VEGAS) & (F.year >= 2012)].dropna(subset=[TARGET])
order = H.drop_duplicates("raceId").sort_values("date")
warm = order[order.year == 2024].raceId.tolist(); ev = order[order.year.isin([2025, 2026])].raceId.tolist()
pr = prices.set_index("driverId").price
pts_lut = np.array([0] + [PTS.get(i, 0) for i in range(1, 40)])

rows, dec = [], []
for name, feats in VARIANTS.items():
    pool = []
    for rid in warm + ev:
        te = H[H.raceId == rid]; tr = H[H.date < te.date.iloc[0]]
        pp = lgb.LGBMRegressor(**params).fit(tr[feats], tr[TARGET]).predict(te[feats])
        if rid in ev:
            pl = np.array(pool[-600:])
            sc = pp[None, :] + rng.choice(pl, (3000, len(te))) + rng.normal(0, 1e-3, (3000, len(te)))
            ep = pts_lut[sc.argsort(1).argsort(1) + 1].mean(0)
            rows.append(dict(variant=name, mae=np.abs(ep - te.std_pts.values).mean(),
                             rho=spearmanr(pp, te.positionOrder)[0]))
            if te.year.iloc[0] == 2026:
                m = te.driverId.isin(pr.index).values; ids = te.driverId.values[m]; c = pr.loc[ids].values
                e, a = ep[m], te.points.values[m]
                best = max(itertools.combinations(range(len(ids)), 3), key=lambda k: e[list(k)].sum() / c[list(k)].sum())
                dec.append(dict(variant=name, ratio=a[list(best)].sum() / c[list(best)].sum()))
        pool += list(te.positionOrder.values - pp)
    print("done", name, flush=True)

R = pd.DataFrame(rows).groupby("variant").agg(points_mae=("mae", "mean"), spearman=("rho", "mean"))
R["realised_ratio_2026"] = pd.DataFrame(dec).groupby("variant").ratio.mean()
R = R.loc[list(VARIANTS)]
print("\n=== ABLATION: 44 races 2025-26 (MAE lower better; Spearman, ratio higher better) ===")
print(R.round(3).to_string())
R.to_csv("analysis/feature_test_results.csv")

# ---------- street circuits vs permanent tracks (2014+) ----------
S = F[(F.year >= 2014) & (F.raceId != VEGAS)]
print("\n=== STREET vs PERMANENT circuits, 2014-2026 ===")
for col, lab in [("n_stops", "pit stops per driver"), ("pit_sec", "team median pit-lane time (s)"),
                 ("lap1_gain", "places gained on lap 1 (abs)"), ("dnf", "DNF rate")]:
    v = S[col].abs() if col == "lap1_gain" else S[col]
    a, b = v[S.street == 1].dropna(), v[S.street == 0].dropna()
    print(f"  {lab:32s} street {a.mean():6.2f} (n={len(a)})  permanent {b.mean():6.2f} (n={len(b)})  "
          f"Mann-Whitney p={mannwhitneyu(a, b).pvalue:.3f}")
g = S[S.grid > 0].groupby(["raceId", "street"]).apply(lambda d: spearmanr(d.grid, d.positionOrder)[0]).reset_index(name="rho")
a, b = g[g.street == 1].rho, g[g.street == 0].rho
print(f"  {'grid-to-finish Spearman':32s} street {a.mean():6.2f} (n={len(a)} races)  permanent {b.mean():6.2f} (n={len(b)})  "
      f"Mann-Whitney p={mannwhitneyu(a, b).pvalue:.3f}")
v = S[S.circuitRef == "vegas"]
print(f"  Las Vegas only (3 races): stops {v.n_stops.mean():.2f}, pit-lane {v.pit_sec.mean():.1f}s, "
      f"|lap-1 change| {v.lap1_gain.abs().mean():.2f}, DNF {v.dnf.mean():.0%}")
