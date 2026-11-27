"""Exploratory data analysis for the MTA 2026 Las Vegas GP case. Saves figures to analysis/figures/."""
import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

D = "MTA DA Datasets/datasets/"; F = "analysis/figures/"; os.makedirs(F, exist_ok=True)
na = r"\N"
races = pd.read_csv(D + "races.csv", na_values=na); res = pd.read_csv(D + "results.csv", na_values=na)
prices = pd.read_csv(D + "prices.csv"); status = pd.read_csv(D + "status.csv")
cons = pd.read_csv(D + "constructors.csv"); qual = pd.read_csv(D + "qualifying.csv", na_values=na)
pits = pd.read_csv(D + "pit_stops.csv", na_values=na); drivers = pd.read_csv(D + "drivers.csv")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
C1, C2, GREY = "#2a6fdb", "#e4572e", "#9aa0a6"

print("=== 1. DATA QUALITY ===")
for n, d in [("races", races), ("results", res), ("qualifying", qual), ("pit_stops", pits)]:
    print(f"{n:11s} rows={len(d):6d}  dup rows={d.duplicated().sum()}  cols with NA: "
          + ", ".join(f"{c}={d[c].isna().mean():.0%}" for c in d.columns if d[c].isna().any())[:160])
print("Price file drivers:", len(prices), "| drivers.csv:", len(drivers),
      "| in drivers but not priced:", set(drivers.driverRef) - set(prices.driverRef))
# number mismatch check (case FAQ: use dataset numbers)
x = res.merge(races[["raceId", "year"]], on="raceId")
x26 = x[x.year == 2026].merge(prices[["driverId", "number"]], on="driverId", suffixes=("", "_price"))
print("2026 rows where race number != price-file number:", (x26.number != x26.number_price).sum())
print("Driver/constructor changes during 2026:")
print(x26.groupby("driverId").constructorId.nunique().loc[lambda s: s > 1])
print("Hadjar only 17 starts; unpriced 2026 drivers:", sorted(set(x26.driverId) ^ set(prices.driverId)))

x = x.merge(status, on="statusId")
x["dnf"] = ~x.status.str.contains("Finished|Lap")
x26 = x[x.year == 2026].merge(prices[["driverId", "price", "surname"]], on="driverId")
dr = x26.groupby(["surname", "price"]).agg(pts=("points", "sum"), races=("raceId", "nunique"),
                                            dnf=("dnf", "mean"), avg_fin=("positionOrder", "mean"),
                                            scored=("points", lambda s: (s > 0).mean())).reset_index()
dr["ppr"] = dr.pts / dr.races; dr["ppr_usd"] = dr.ppr / dr.price
print("\n=== 2. 2026 SEASON SUMMARY (sorted by points per race per $M) ===")
print(dr.sort_values("ppr_usd", ascending=False).round(2).to_string(index=False))
print("Corr(price, points/race) Spearman:", round(spearmanr(dr.price, dr.ppr)[0], 3))

# Fig 1: price vs points per race (value map)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(dr.price, dr.ppr, s=40, color=C1)
for _, r in dr.iterrows(): ax.annotate(r.surname, (r.price, r.ppr), fontsize=7, xytext=(3, 3), textcoords="offset points")
for k in [0.25, 1, 4]:
    xs = np.linspace(0.5, 72, 200); ax.plot(xs, k * xs, ls=":", color=GREY, lw=0.8)
    ax.text(min(72, 18 / k), min(18, 72 * k), f"{k} pts/$M", color=GREY, fontsize=7)
ax.set_xscale("log"); ax.set_xlabel("Price ($M, log scale)"); ax.set_ylabel("2026 points per race")
ax.set_title("Price vs. output: Antonelli is the outlier bargain"); ax.set_ylim(-0.5, 19.5)
fig.tight_layout(); fig.savefig(F + "01_price_vs_points.png"); plt.close()

# Fig 2: cumulative points 2026
cum = x26.sort_values("raceId").assign(c=lambda d: d.groupby("surname").points.cumsum())
fig, ax = plt.subplots(figsize=(7, 4.2))
top = dr.nlargest(6, "pts").surname.tolist() + ["Lawson", "Lindblad"]
for s in top:
    d = cum[cum.surname == s]; rd = d.merge(races[["raceId", "round"]], on="raceId")
    ax.plot(rd["round"], rd.c, label=s, lw=2 if s in ("Antonelli", "Lawson", "Lindblad") else 1)
ax.set_xlabel("2026 round"); ax.set_ylabel("Cumulative points"); ax.legend(fontsize=7, ncol=2, frameon=False)
ax.set_title("2026 championship trajectories"); fig.tight_layout(); fig.savefig(F + "02_cumulative_points.png"); plt.close()

# Fig 3: constructor strength by round (car effect)
t = x26.merge(cons[["constructorId", "name"]], on="constructorId").groupby(["name", "raceId"]).points.sum().reset_index()
t = t.merge(races[["raceId", "round"]], on="raceId").sort_values("round")
t["roll"] = t.groupby("name").points.transform(lambda s: s.rolling(5, min_periods=1).mean())
fig, ax = plt.subplots(figsize=(7, 4.2))
for n, d in t.groupby("name"):
    if d.points.sum() > 30: ax.plot(d["round"], d.roll, label=n)
ax.set_xlabel("2026 round"); ax.set_ylabel("Team points/race (5-race rolling)"); ax.legend(fontsize=7, frameon=False)
ax.set_title("Car strength: Mercedes & Red Bull lead, RB is best of the midfield")
fig.tight_layout(); fig.savefig(F + "03_constructor_form.png"); plt.close()

# Variance decomposition (Bell et al. style, quick): how much of points variance is team vs driver?
y = x[x.year >= 2014].copy(); y["pts_std"] = y.positionOrder.map({1:25,2:18,3:15,4:12,5:10,6:8,7:6,8:4,9:2,10:1}).fillna(0)
y["teamyear"] = y.constructorId.astype(str) + "_" + y.year.astype(str)
tot = y.pts_std.var()
team_var = y.groupby("teamyear").pts_std.transform("mean").var()
resid = y.pts_std - y.groupby("teamyear").pts_std.transform("mean")
y["r"] = resid; drv_var = y.groupby(["driverId", "teamyear"]).r.transform("mean").var()
print(f"\n=== 3. VARIANCE DECOMPOSITION 2014-2026 (points) ===\nteam-season mean explains {team_var/tot:.0%}, "
      f"driver-within-team {drv_var/tot:.0%}, race-to-race noise {1-(team_var+drv_var)/tot:.0%}")

# Fig 4: Las Vegas history (finishing positions)
lv = x[x.raceId.isin([1119, 1142, 1166])].merge(prices[["driverId", "surname"]], on="driverId")
piv = lv.pivot_table(index="surname", columns="year", values="positionOrder")
piv = piv.loc[piv.mean(1).sort_values().index]
fig, ax = plt.subplots(figsize=(4.5, 6))
im = ax.imshow(piv.values, cmap="RdYlGn_r", vmin=1, vmax=20, aspect="auto")
ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(len(piv)), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        if not np.isnan(v): ax.text(j, i, int(v), ha="center", va="center", fontsize=7)
ax.set_title("Las Vegas GP finishing position"); fig.colorbar(im, shrink=0.6)
fig.tight_layout(); fig.savefig(F + "04_vegas_history.png"); plt.close()

# Grid->finish relationship: Vegas vs all tracks (overtaking / chaos)
g = x[(x.year >= 2023) & (x.grid > 0)]
rho_all = g.groupby("raceId").apply(lambda d: spearmanr(d.grid, d.positionOrder)[0])
rho_lv = rho_all.loc[[1119, 1142, 1166]]
print(f"\n=== 4. TRACK CHARACTER ===\nGrid-finish Spearman, all races 2023+: {rho_all.mean():.2f}; Las Vegas: {rho_lv.round(2).tolist()} (mean {rho_lv.mean():.2f})")
lvd = x[x.raceId.isin([1119, 1142, 1166])]
print(f"Vegas DNF rate {lvd.dnf.mean():.0%} vs all 2023+ races {x[x.year>=2023].dnf.mean():.0%}")
gain = (g.grid - g.positionOrder); print(f"Avg |positions changed| all: {gain.abs().mean():.1f}, Vegas: {(lvd.grid-lvd.positionOrder)[lvd.grid>0].abs().mean():.1f}")

# Fig 5: points distribution for budget drivers (consistency/risk)
fig, ax = plt.subplots(figsize=(7, 3.8))
sel = ["Antonelli", "Lawson", "Lindblad", "Bearman", "Colapinto", "Bortoleto", "Hadjar"]
data = [x26[x26.surname == s].points.values for s in sel]
ax.boxplot(data, tick_labels=[f"{s}\n${int(prices.set_index('surname').price.get(s, 0))}M" for s in sel], showmeans=True)
ax.set_ylabel("Points per race (2026)"); ax.set_title("Risk profile of the budget drivers")
fig.tight_layout(); fig.savefig(F + "05_budget_driver_risk.png"); plt.close()

# Qualifying -> race conversion 2026
q = qual.merge(races[["raceId", "year"]], on="raceId"); q = q[q.year == 2026]
print(f"\n=== 5. QUALIFYING ===\n2026 grid vs finish Spearman: {rho_all[rho_all.index.isin(x26.raceId)].mean():.2f}")
qq = q.merge(prices[["driverId", "surname"]], on="driverId").groupby("surname").position.agg(["mean", lambda s: (s <= 10).mean()])
qq.columns = ["avg_quali", "q3_rate"]; print(qq.sort_values("avg_quali").round(2).to_string())
# Pit stops
p = pits.merge(races[["raceId", "year"]], on="raceId")
print(f"\n=== 6. PIT STOPS ===\nMedian stops/driver 2026: {p[p.year==2026].groupby(['raceId','driverId']).stop.max().median()}, "
      f"Vegas median stops: {p[p.raceId.isin([1119,1142,1166])].groupby(['raceId','driverId']).stop.max().median()}")
print("Figures saved to", F)
