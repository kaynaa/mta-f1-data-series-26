"""
Post-race review: how did the forecast do at the actual 2026 Las Vegas GP?
Official classification from formula1.com (race result page, 19-21 Nov 2026), entered by hand below.
Re-runs model.py (seed 42, same 20k simulations) and compares the realised result with the forecast distribution.
Run from the project root:  python analysis/post_race.py
"""
import numpy as np, pandas as pd
exec(open("analysis/model.py", encoding="utf-8").read())   # defines X, sim_pts, L, price, prices

# Official points scored at Las Vegas 2026 (driverId -> points). Camara (unpriced) excluded.
ACTUAL = {830: 25, 846: 18, 857: 15, 863: 12, 842: 10, 861: 8, 1: 6, 832: 4, 847: 2, 844: 1,
          807: 0, 864: 0, 860: 0, 859: 0, 865: 0, 840: 0, 822: 0, 4: 0, 876: 0, 815: 0, 848: 0}
POS = {830: "1", 846: "2", 857: "3", 863: "4", 842: "5", 861: "6", 1: "7", 832: "8", 847: "9", 844: "10",
       807: "11", 864: "12", 860: "13", 859: "14", 865: "15", 840: "17", 822: "18", 4: "19 (DNF)",
       876: "DNF", 815: "DNF", 848: "DNS"}

act = X.driverId.map(ACTUAL).values.astype(float)
X["actual_pts"] = act; X["actual_pos"] = X.driverId.map(POS)
print("\n=== DRIVER: forecast vs actual ===")
print(X[["name", "price", "pred_pos", "exp_pts", "p_points", "actual_pos", "actual_pts"]]
      .sort_values("exp_pts", ascending=False).round(2).to_string(index=False))

L["actual_pts"] = L.idx.apply(lambda c: act[c].sum())
L["actual_ratio"] = L.actual_pts / L.cost
L["actual_rank"] = L.actual_ratio.rank(ascending=False, method="min").astype(int)
ours = L.iloc[0]
sim_ratio = sim_pts[:, ours.idx].sum(1) / ours.cost
pct = (sim_ratio < ours.actual_ratio).mean() + 0.5 * (sim_ratio == ours.actual_ratio).mean()
print(f"\nOur lineup: {ours.lineup}  expected {ours.exp_ratio:.2f}  realised {ours.actual_ratio:.2f} "
      f"(rank {ours.actual_rank} of {len(L)}; percentile of forecast distribution {pct:.0%})")
print(f"P(sim ratio <= realised) = {(sim_ratio <= ours.actual_ratio).mean():.1%}")
print(f"Oracle (hindsight best): {L.actual_ratio.max():.2f}  ->  {L.loc[L.actual_ratio.idxmax(), 'lineup']}")
print(f"Median lineup realised ratio: {L.actual_ratio.median():.2f};  share of lineups we beat: "
      f"{(L.actual_ratio < ours.actual_ratio).mean():.0%}")
print("\nShortlist alternatives (forecast rank -> realised):")
for i in range(6):
    r = L.iloc[i]; print(f"  #{i+1} {r.lineup:55s} exp {r.exp_ratio:.2f}  realised {r.actual_ratio:.2f}")
for name in ["Max Verstappen + Lando Norris + Oscar Piastri", "Max Verstappen + George Russell + Charles Leclerc"]:
    hit = L[L.lineup.apply(lambda s: set(s.split(" + ")) == set(name.split(" + ")))].iloc[0]
    print(f"Contrast {name}: cost ${hit.cost}M, realised {hit.actual_ratio:.2f}")
print(f"\nP(Antonelli in points) forecast {X.set_index('surname').p_points['Antonelli']:.0%}; "
      f"P(Lawson in points) {X.set_index('surname').p_points['Lawson']:.0%}; "
      f"P(Lindblad in points) {X.set_index('surname').p_points['Lindblad']:.0%}")
pd.DataFrame({"ratio": sim_ratio}).describe(percentiles=[.1, .25, .5, .75, .9]).T.round(2).to_csv(
    "analysis/post_race_forecast_distribution.csv")
L.drop(columns="idx")[["lineup", "cost", "exp_ratio", "actual_ratio", "actual_rank"]].to_csv(
    "analysis/post_race_lineups.csv", index=False)
X[["name", "price", "exp_pts", "actual_pos", "actual_pts"]].to_csv("analysis/post_race_drivers.csv", index=False)
