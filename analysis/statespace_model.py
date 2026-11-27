"""
M8: Dynamic driver + constructor abilities (modified version of Lindner, Almeida, Basturk & Smeekes, 2026,
"Drivers of Success: A Bayesian State-Space Model...", arXiv:2608.04629).

Their idea: latent driver and constructor abilities evolve race by race (random walk), and are observed through
BOTH qualifying and race results; the race equation also includes starting grid.
Our modification (fast, linear-Gaussian Kalman filter instead of NUTS sampling):
  * positions converted to normal scores z = -Phi^-1((pos-0.5)/n)  (higher = better)
  * qualifying:  q_i = d_i + c_team + e_q
  * race:        r_i = d_i + c_team + b * grid_i + e_r
  * driver ability drifts slowly, constructor ability drifts faster, plus an extra constructor
    "reset" at the start of each season (captures regulation changes such as 2026)
  * explicit DNF layer: each simulated driver retires with probability = his recent DNF rate
Same walk-forward protocol as compare_models.py: tune on 2024, evaluate on 2025-26, then forecast Las Vegas 2026.
"""
import itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
warnings.filterwarnings("ignore")
exec(open("analysis/model.py", encoding="utf-8").read().split("# ---------------- 3.")[0])
rng = np.random.default_rng(1)
pts_lut = np.array([0] + [PTS.get(i, 0) for i in range(1, 40)])

ev = full[full.year >= 2014].sort_values("date")
q = qual.merge(races[["raceId"]], on="raceId")[["raceId", "driverId", "position"]].rename(columns={"position": "qpos"})
ev = ev.merge(q, on=["raceId", "driverId"], how="left")
race_ids = ev.drop_duplicates("raceId").sort_values("date")[["raceId", "year", "date"]].values.tolist()
D = {d: i for i, d in enumerate(ev.driverId.unique())}
T = {t: len(D) + i for i, t in enumerate(ev.constructorId.unique())}
NS = len(D) + len(T)
z = lambda pos, n: -norm.ppf((pos - 0.5) / n)

def run_filter(sd_d, sd_c, reset, b, s_q=0.6, s_r=0.85):
    m = np.zeros(NS); P = np.eye(NS) * 0.5
    Qd = np.r_[np.full(len(D), sd_d ** 2), np.full(len(T), sd_c ** 2)]
    prior, prev_year = {}, None
    for rid, yr, _ in race_ids:
        P = P + np.diag(Qd)
        if prev_year is not None and yr != prev_year:
            P[len(D):, len(D):] += np.eye(len(T)) * reset ** 2       # season / regulation reset
        prev_year = yr
        prior[rid] = (m.copy(), P.copy())
        g = ev[ev.raceId == rid]
        if rid == VEGAS or g.positionOrder.isna().all(): continue
        n = len(g); di = g.driverId.map(D).values; ti = g.constructorId.map(T).values
        H = np.zeros((n, NS)); H[np.arange(n), di] = 1; H[np.arange(n), ti] = 1
        ys, Hs, Rs = [], [], []
        has_q = g.qpos.notna().values
        if has_q.sum() > 5:
            nq = has_q.sum(); qr = g.qpos[has_q].rank(method="first").values
            ys.append(z(qr, nq)); Hs.append(H[has_q]); Rs.append(np.full(nq, s_q ** 2))
        grid_z = z(g.grid.rank(method="first").values, n)
        fin = g.positionOrder.rank(method="first").values
        ys.append(z(fin, n) - b * grid_z); Hs.append(H); Rs.append(np.full(n, s_r ** 2))
        y = np.concatenate(ys); Hh = np.vstack(Hs); R = np.diag(np.concatenate(Rs))
        S = Hh @ P @ Hh.T + R; K = np.linalg.solve(S, Hh @ P).T
        m = m + K @ (y - Hh @ m); P = P - K @ Hh @ P
    return prior

def simulate(rid, prior, b, s_q=0.6, s_r=0.85, nsim=4000):
    g = full[full.raceId == rid]; n = len(g)
    idx = np.r_[g.driverId.map(lambda d: D.get(d, -1)).values]
    m, P = prior[rid]
    di = g.driverId.map(D).values; ti = g.constructorId.map(T).values
    A = np.zeros((n, NS)); A[np.arange(n), di] = 1; A[np.arange(n), ti] = 1
    mu, C = A @ m, A @ P @ A.T
    ab = rng.multivariate_normal(mu, C + 1e-9 * np.eye(n), size=nsim)
    qs = ab + rng.normal(0, s_q, (nsim, n))                         # simulated qualifying
    grid_rank = (-qs).argsort(1).argsort(1) + 1
    rs = ab + b * z(grid_rank, n) + rng.normal(0, s_r, (nsim, n))
    pdnf = np.clip(g.d_dnf_ewm10.fillna(0.15).values, 0.03, 0.4)
    rs[rng.random((nsim, n)) < pdnf] -= 100                           # DNF layer
    rk = (-rs).argsort(1).argsort(1) + 1; P_ = pts_lut[rk]
    return g, P_.mean(0), (rk <= 10).mean(0), (rk == 1).mean(0)

# ---- tune on 2024 ----
tune = [r for r, y, _ in race_ids if y == 2024]
best = None
for sd_c in [0.05, 0.12]:
    for reset in [0.2, 0.6]:
        for b in [0.3, 0.6]:
            pr = run_filter(0.02, sd_c, reset, b)
            mae = np.mean([np.abs(simulate(r, pr, b, nsim=1000)[1] - full[full.raceId == r].std_pts.values).mean() for r in tune])
            if best is None or mae < best[0]: best = (mae, sd_c, reset, b)
_, sd_c, reset, b = best
print(f"Tuned on 2024: constructor drift={sd_c}, season reset={reset}, grid weight b={b} (MAE {best[0]:.3f})")
prior = run_filter(0.02, sd_c, reset, b)

# ---- evaluate 2025-26 ----
evals = [r for r, y, _ in race_ids if y in (2025, 2026) and r != VEGAS]
rows, dec = [], []
pr_ = prices.set_index("driverId").price
for r in evals:
    g, ep, pp, pw = simulate(r, prior, b)
    pos = g.positionOrder.values
    rows.append(dict(mae=np.abs(ep - g.std_pts.values).mean(), spearman=spearmanr(-ep, pos)[0],
                     brier_top10=((pp - (pos <= 10)) ** 2).mean(),
                     logloss_win=-np.log(np.clip(pw[pos == 1], 1e-3, 1)).mean()))
    if g.year.iloc[0] == 2026:
        mk = g.driverId.isin(pr_.index).values; ids = g.driverId.values[mk]; cost = pr_.loc[ids].values
        e = ep[mk]; act = g.points.values[mk]
        c = list(max(itertools.combinations(range(len(ids)), 3), key=lambda c: e[list(c)].sum() / cost[list(c)].sum()))
        dec.append(act[c].sum() / cost[c].sum())
acc = pd.DataFrame(rows).mean()
print("\n=== M8 State-space (Lindner et al. 2026, modified) — 44 races 2025-26 ===")
print(acc.round(3).to_string())
print(f"Decision backtest 2026: mean realised ratio {np.mean(dec):.3f}, worst race {np.min(dec):.2f}")
prev = pd.read_csv("analysis/model_comparison_accuracy.csv", index_col=0)
prevd = pd.read_csv("analysis/model_comparison_decision.csv", index_col=0)
allacc = pd.concat([prev, acc.rename("M8 State-space (Lindner 2026, mod.)").to_frame().T])
allacc["realised_ratio_2026"] = list(prevd.reindex(prev.index).mean_realised_ratio) + [np.mean(dec)]
print("\n=== ALL MODELS ===\n", allacc.sort_values("realised_ratio_2026", ascending=False).round(3).to_string())
allacc.to_csv("analysis/model_comparison_with_statespace.csv")

# ---- Las Vegas 2026 ----
g, ep, pp, pw = simulate(VEGAS, prior, b, nsim=20000)
V = g[["driverId"]].assign(exp_pts=ep, p_points=pp, p_win=pw).merge(prices[["driverId", "surname", "price"]], on="driverId")
V["pts_per_usd"] = V.exp_pts / V.price
print("\n=== M8 Las Vegas 2026 ===\n", V.sort_values("pts_per_usd", ascending=False).round(3).to_string(index=False))
e, cost, nm = V.exp_pts.values, V.price.values, V.surname.values
L = sorted(itertools.combinations(range(len(V)), 3), key=lambda c: -e[list(c)].sum() / cost[list(c)].sum())[:5]
for c in L: print(" + ".join(nm[list(c)]), round(e[list(c)].sum() / cost[list(c)].sum(), 3))
# constructor abilities (2026 car ranking) for the write-up
m, P = prior[VEGAS]; cons = pd.read_csv(D_ := "MTA DA Datasets/datasets/constructors.csv") if False else None
V.to_csv("analysis/vegas_forecast_statespace.csv", index=False)
