"""
Risk-aware lineup choice with shared team noise (post-race extension; not used for the submitted pick).

1. Same LightGBM forecast as model.py.
2. Simulation upgrade: instead of drawing each driver's error independently, draw the two team-mates' errors
   TOGETHER from a real (race, team) pair in the 2025-26 backtest. This keeps the real correlation between
   team-mates (shared car problems, strategy, safety cars).
3. Score all 1,330 lineups on mean ratio AND on risk-aware objectives:
     mean - lambda * sd   (lambda = 0.5, 1.0)  and  10th percentile.
4. Compare picks with the official Las Vegas 2026 result.
Run from the project root:  python analysis/risk_aware.py
"""
import io, contextlib, itertools
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("analysis/model.py", encoding="utf-8").read())      # X, bt, price, pts_lut, L (independent sims)

ACTUAL = {830: 25, 846: 18, 857: 15, 863: 12, 842: 10, 861: 8, 1: 6, 832: 4, 847: 2, 844: 1}

# ---- 1. team-mate residual pairs from the backtest ----
bt["resid"] = bt.positionOrder - bt.pred
pairs = [g.resid.values for _, g in bt.groupby(["raceId", "constructorId"]) if len(g) == 2]
pairs = np.array(pairs)
print(f"Team-mate residual pairs: {len(pairs)};  correlation of team-mates' errors: {np.corrcoef(pairs.T)[0,1]:.3f}")

# ---- 2. correlated simulation ----
rng = np.random.default_rng(7); N = 20000; n = len(X)
noise = np.empty((N, n))
for team, idx in X.groupby("constructorId").indices.items():
    draw = pairs[rng.integers(len(pairs), size=N)]
    flip = rng.random(N) < 0.5                                  # random which driver gets which error
    draw[flip] = draw[flip][:, ::-1]
    for k, j in enumerate(idx):
        noise[:, j] = draw[:, k]
scores = X.pred_pos.values[None, :] + noise + rng.normal(0, 1e-3, (N, n))
ranks = scores.argsort(1).argsort(1) + 1
simc = pts_lut[ranks]
nm = X.surname.values; act = X.driverId.map(ACTUAL).fillna(0).values

# ---- 3. score every lineup ----
rows = []
for c in itertools.combinations(range(n), 3):
    c = list(c); cost = price[c].sum(); r = simc[:, c].sum(1) / cost
    rows.append(dict(lineup=" + ".join(nm[c]), cost=cost, mean=r.mean(), sd=r.std(), p10=np.percentile(r, 10),
                     p_zero=(r == 0).mean(), same_team=X.constructorId.values[c].tolist().count(
                         pd.Series(X.constructorId.values[c]).mode()[0]) > 1, actual=act[c].sum() / cost))
R = pd.DataFrame(rows)
R["mean_minus_0.5sd"] = R["mean"] - 0.5 * R.sd
R["mean_minus_1sd"] = R["mean"] - 1.0 * R.sd
R["actual_rank"] = R.actual.rank(ascending=False, method="min").astype(int)

pd.set_option("display.width", 200)
for obj in ["mean", "mean_minus_0.5sd", "mean_minus_1sd", "p10"]:
    t = R.sort_values([obj, "mean"], ascending=False).head(5)
    print(f"\n=== Top 5 by {obj} ===")
    print(t[["lineup", "cost", "mean", "sd", "p10", "p_zero", "same_team", "actual", "actual_rank"]].round(3).to_string(index=False))

ours = R[R.lineup.str.contains("Antonelli") & R.lineup.str.contains("Lawson") & R.lineup.str.contains("Lindblad")].iloc[0]
alt = R[R.lineup.str.contains("Antonelli") & R.lineup.str.contains("Lawson") & R.lineup.str.contains("Bearman")].iloc[0]
print(f"\nOur pick under correlated sim: mean {ours['mean']:.2f}, sd {ours.sd:.2f}, p10 {ours.p10:.2f}, P(zero) {ours.p_zero:.1%}")
print(f"ANT+LAW+BEA (different teams):  mean {alt['mean']:.2f}, sd {alt.sd:.2f}, p10 {alt.p10:.2f}, P(zero) {alt.p_zero:.1%}")
R.to_csv("analysis/risk_aware_lineups.csv", index=False)
