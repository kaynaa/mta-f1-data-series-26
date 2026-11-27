"""
Numbers behind the AI stress-test slide. Uses ONLY pre-race information (the model's 20,000 simulated races),
no Las Vegas 2026 results. Run from the project root:  python analysis/stress_test.py
"""
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("analysis/model.py", encoding="utf-8").read())
team = X.set_index("name").driverId.map(full[full.raceId == VEGAS].set_index("driverId").constructorId)
rows = []
for i in range(8):
    r = L.iloc[i]; c = r.idx; names = list(X.name.values[c]); cheap = [k for k in c if price[k] == 1]
    tot = sim_pts[:, c].sum(1)
    both_cheap_zero = (sim_pts[:, cheap] == 0).all(1).mean() if len(cheap) >= 2 else np.nan
    same_team = len(set(team[n] for n in names)) < 3
    rows.append(dict(rank=i + 1, lineup=" + ".join(n.split()[-1] for n in names), exp_ratio=round(r.exp_ratio, 2),
                     p10=r.p10_ratio, p_zero=round(r.p_zero, 3), p_below_2=round((tot / r.cost < 2).mean(), 3),
                     p_cheap_seats_both_zero=round(both_cheap_zero, 3), shares_a_car=same_team))
T = pd.DataFrame(rows); print(T.to_string(index=False))
# Monte Carlo error of the expected ratio
c0 = L.iloc[0].idx; rr = sim_pts[:, c0].sum(1) / L.iloc[0].cost
print(f"\nMonte Carlo standard error of expected ratio: {rr.std() / np.sqrt(len(rr)):.3f}")
# How much does the simulation link team-mates? compare with real 2025-26 backtest residual correlation
bt_ = bt.copy(); bt_["res"] = bt_.positionOrder - bt_.pred
pairs = bt_.groupby(["raceId", "constructorId"]).res.apply(lambda s: s.values if len(s) == 2 else None).dropna()
a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
print(f"Real team-mate error correlation in backtest: {np.corrcoef(a, b)[0, 1]:.2f} (n={len(a)} team-races); simulation assumes ~0")
lin = full[(full.driverId == 876) & (full.year == 2026)].sort_values("date")
print("Lindblad last 4 races std_pts:", lin.std_pts.tail(5).tolist()[:-1] if lin.std_pts.isna().iloc[-1] else lin.std_pts.tail(4).tolist())
T.to_csv("analysis/stress_test_lineups.csv", index=False)
