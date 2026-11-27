"""
Re-implementation and head-to-head comparison of published F1 result-modelling approaches.

  M0  Naive form            : EWMA of standardised points (span 8)
  M1  Bell et al. (2016)    : cross-classified multilevel model, driver + team + team-season effects on points
                              (implemented as ridge = Gaussian random effects / BLUP with common shrinkage)
  M2  Elo (1978), multiplayer: pairwise Elo updates on every finishing order
  M3  Plackett-Luce, time-weighted (Henderson & Kirrane 2018), driver strengths, full ranking
  M4  Plackett-Luce, truncated top-10 + time-weighted (Henderson & Kirrane 2018)
  M5  Rank-ordered logit, driver skill + constructor advantage (van Kesteren & Bergkamp 2023), MAP version
  M6  LightGBM + residual Monte Carlo (our model)
  M7  Ensemble: mean expected points of M1, M4, M5, M6

Protocol: walk-forward. Hyper-parameters tuned on the 24 races of 2024, evaluated on the 44 races of 2025-26.
Every forecast uses only races strictly before the forecast race.
"""
import itertools, warnings, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
warnings.filterwarnings("ignore")

# Reuse the data staging + feature engineering from model.py (sections 1-2)
exec(open("analysis/model.py", encoding="utf-8").read().split("# ---------------- 3.")[0])
rng = np.random.default_rng(0)
NSIM = 4000
pts_lut = np.array([0] + [PTS.get(i, 0) for i in range(1, 40)])
hist = hist.sort_values("date")
race_info = full.groupby("raceId").agg(date=("date", "first"), year=("year", "first")).sort_values("date")
tune_races = race_info[race_info.year == 2024].index.tolist()
eval_races = race_info[race_info.year.isin([2025, 2026]) & (race_info.index != VEGAS)].index.tolist()
ALL_TEST = tune_races + eval_races + [VEGAS]

def sim_from_strength(s):
    """Exact Plackett-Luce sampling via Gumbel-max: returns (exp_pts, p_points, p_win)."""
    u = s[None, :] + rng.gumbel(size=(NSIM, len(s)))
    ranks = (-u).argsort(1).argsort(1) + 1
    p = pts_lut[ranks]
    return p.mean(0), (ranks <= 10).mean(0), (ranks == 1).mean(0)

# ---------- Plackett-Luce / rank-ordered logit fitting (analytic gradient, MAP) ----------
def pl_fit(train, halflife, d0, use_team, trunc, l2_d=1.0, l2_t=1.0):
    tr = train[(train.date < d0) & (train.date >= d0 - pd.Timedelta(days=3 * 365))]
    drv = {d: i for i, d in enumerate(tr.driverId.unique())}
    tm = {t: i for i, t in enumerate(tr.constructorId.unique())}
    nd, nt = len(drv), len(tm)
    groups = [g.sort_values("positionOrder") for _, g in tr.groupby("raceId")]
    R, L = len(groups), max(len(g) for g in groups)
    Di = np.zeros((R, L), int); Ti = np.zeros((R, L), int); M = np.zeros((R, L)); w = np.zeros(R)
    for r, g in enumerate(groups):
        n = len(g); Di[r, :n] = g.driverId.map(drv); Ti[r, :n] = g.constructorId.map(tm); M[r, :n] = 1
        w[r] = 0.5 ** ((d0 - g.date.iloc[0]).days / halflife)
    stage = M.copy(); stage[np.arange(R), M.sum(1).astype(int) - 1] = 0   # last place carries no info
    if trunc: stage[:, trunc:] = 0

    def nll(theta):
        td, tt = theta[:nd], theta[nd:] if use_team else np.zeros(nt)
        S = td[Di] + tt[Ti]
        E = np.exp(S) * M
        Dn = np.flip(np.cumsum(np.flip(E, 1), 1), 1) + 1e-300
        ll = (w[:, None] * stage * (S - np.log(Dn))).sum()
        cum = np.cumsum(stage / Dn, 1)
        gS = w[:, None] * (stage - E * cum) * M
        gd = np.zeros(nd); np.add.at(gd, Di, gS)
        f = -ll + 0.5 * l2_d * (td ** 2).sum(); g = -gd + l2_d * td
        if use_team:
            gt = np.zeros(nt); np.add.at(gt, Ti, gS)
            f += 0.5 * l2_t * (tt ** 2).sum(); g = np.concatenate([g, -gt + l2_t * tt])
        return f, g
    x0 = np.zeros(nd + (nt if use_team else 0))
    th = minimize(nll, x0, jac=True, method="L-BFGS-B").x
    return {d: th[i] for d, i in drv.items()}, ({t: th[nd + i] for t, i in tm.items()} if use_team else {})

def pl_predict(test, fit, rookie=-0.5):
    dmap, tmap = fit
    return np.array([dmap.get(d, rookie) + tmap.get(t, 0.0) for d, t in zip(test.driverId, test.constructorId)])

# ---------- Elo (multiplayer, pairwise decomposition) ----------
def elo_pre_ratings(K, init=1450):
    seq = full[full.year >= 2014].sort_values(["date", "positionOrder"])
    rating, pre = {}, {}
    for rid, g in seq.groupby("raceId", sort=False):
        ids = g.driverId.tolist(); r = np.array([rating.get(d, init) for d in ids])
        pre[rid] = dict(zip(ids, r))
        if rid == VEGAS or g.positionOrder.isna().all(): continue
        n = len(ids); E = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))      # E[i,j] = P(i beats j)
        S = (np.arange(n)[:, None] < np.arange(n)[None, :]).astype(float)       # sorted by finish
        np.fill_diagonal(E, 0); np.fill_diagonal(S, 0)
        r = r + K / (n - 1) * (S - E).sum(1)
        rating.update(dict(zip(ids, r)))
    return pre

# ---------- Bell et al. multilevel (ridge BLUP) ----------
def bell_predict(d0, test, alpha, halflife):
    tr = hist[(hist.date < d0) & (hist.year >= 2018)].copy()
    tr["ty"] = tr.constructorId.astype(str) + "_" + tr.year.astype(str)
    te = test.copy(); te["ty"] = te.constructorId.astype(str) + "_" + te.year.astype(str)
    cols = lambda d: pd.concat([pd.get_dummies(d.driverId, prefix="d"), pd.get_dummies(d.constructorId, prefix="t"),
                                pd.get_dummies(d.ty, prefix="ty")], axis=1).astype(float)
    Xtr = cols(tr); Xte = cols(te).reindex(columns=Xtr.columns, fill_value=0)
    w = 0.5 ** ((d0 - tr.date).dt.days / halflife)
    m = Ridge(alpha=alpha).fit(Xtr, tr.std_pts, sample_weight=w)
    return np.clip(m.predict(Xte), 0, 25)

# ---------- run all models for one race ----------
def forecast(rid, cfg, elo_pre, resid_pool):
    te = full[full.raceId == rid].copy(); d0 = te.date.iloc[0]; out = {}
    out["M0 Naive EWMA"] = (te.d_std_pts_ewm8.fillna(0).values, None, None)
    out["M1 Bell 2016 multilevel"] = (bell_predict(d0, te, cfg["bell_alpha"], cfg["bell_hl"]), None, None)
    s = np.array([elo_pre[rid].get(d, 1450) for d in te.driverId]) * np.log(10) / 400
    out["M2 Elo multiplayer"] = sim_from_strength(s)
    out["M3 PL time-weighted"] = sim_from_strength(pl_predict(te, pl_fit(hist, cfg["pl_hl"], d0, False, None)))
    out["M4 PL truncated top-10"] = sim_from_strength(pl_predict(te, pl_fit(hist, cfg["plt_hl"], d0, False, 10)))
    out["M5 vK&B driver+constructor ROL"] = sim_from_strength(pl_predict(te, pl_fit(hist, cfg["rol_hl"], d0, True, None)))
    tr = hist[hist.date < d0]
    m = lgb.LGBMRegressor(**params).fit(tr[FEATS], tr[TARGET]); pp = m.predict(te[FEATS])
    pool = np.array(resid_pool[-600:]) if len(resid_pool) > 50 else rng.normal(0, 4, 600)
    sc = pp[None, :] + rng.choice(pool, (NSIM, len(te))) + rng.normal(0, 1e-3, (NSIM, len(te)))
    rk = sc.argsort(1).argsort(1) + 1; P = pts_lut[rk]
    out["M6 LightGBM + MC (ours)"] = (P.mean(0), (rk <= 10).mean(0), (rk == 1).mean(0))
    ens = ["M1 Bell 2016 multilevel", "M4 PL truncated top-10", "M5 vK&B driver+constructor ROL", "M6 LightGBM + MC (ours)"]
    out["M7 Ensemble"] = (np.mean([out[k][0] for k in ens], 0),
                          np.mean([out[k][1] for k in ens[1:]], 0), np.mean([out[k][2] for k in ens[1:]], 0))
    return te, out, pp

def score(te, out):
    rows = []
    act = te.std_pts.values; pos = te.positionOrder.values
    for k, (ep, pp, pw) in out.items():
        r = dict(model=k, raceId=te.raceId.iloc[0], mae=np.abs(ep - act).mean(),
                 spearman=spearmanr(-ep, pos)[0])
        if pp is not None:
            r["brier_top10"] = ((pp - (pos <= 10)) ** 2).mean()
            r["logloss_win"] = -np.log(np.clip(pw[pos == 1], 1e-3, 1)).mean()
        rows.append(r)
    return rows

# ---------- 1. tune half-lives / K on 2024 (single-model quick grid) ----------
t0 = time.time()
def tune_pl(use_team, trunc):
    best = None
    for hl in [120, 365, 730]:
        ll = []
        for rid in tune_races[::2]:
            te = hist[hist.raceId == rid]; d0 = te.date.iloc[0]
            s = pl_predict(te, pl_fit(hist, hl, d0, use_team, trunc))
            o = te.positionOrder.values.argsort(); ss = s[o][:10]; allS = s[o]
            ll.append(sum(ss[j] - np.log(np.exp(allS[j:]).sum()) for j in range(len(ss))))
        if best is None or np.mean(ll) > best[1]: best = (hl, np.mean(ll))
    return best[0]
cfg = dict(pl_hl=tune_pl(False, None), plt_hl=tune_pl(False, 10), rol_hl=tune_pl(True, None))
best_b = None
for a in [1, 5, 20]:
    for hl in [180, 365, 1095]:
        e = np.mean([np.abs(bell_predict(hist[hist.raceId == r].date.iloc[0], hist[hist.raceId == r], a, hl)
                            - hist[hist.raceId == r].std_pts).mean() for r in tune_races[::2]])
        if best_b is None or e < best_b[2]: best_b = (a, hl, e)
cfg["bell_alpha"], cfg["bell_hl"] = best_b[:2]
best_k = None
for K in [8, 16, 32]:
    pre = elo_pre_ratings(K); ll = []
    for rid in tune_races:
        te = hist[hist.raceId == rid].sort_values("positionOrder")
        s = np.array([pre[rid].get(d, 1450) for d in te.driverId]) * np.log(10) / 400
        ll.append(sum(s[j] - np.log(np.exp(s[j:]).sum()) for j in range(10)))
    if best_k is None or np.mean(ll) > best_k[1]: best_k = (K, np.mean(ll))
cfg["elo_K"] = best_k[0]
print("Tuned on 2024:", cfg, f"({time.time()-t0:.0f}s)")
elo_pre = elo_pre_ratings(cfg["elo_K"])

# ---------- 2. walk-forward over 2024 (warm-up for residual pool) + 2025-26 (evaluation) + Vegas ----------
rows, resid_pool, fc = [], [], {}
for rid in ALL_TEST:
    te, out, pp = forecast(rid, cfg, elo_pre, resid_pool)
    fc[rid] = (te, out)
    if rid == VEGAS: continue
    resid_pool += list(te.positionOrder.values - pp)
    if rid in eval_races: rows += score(te, out)
print(f"Walk-forward done ({time.time()-t0:.0f}s)")
S = pd.DataFrame(rows)
summary = S.groupby("model")[["mae", "spearman", "brier_top10", "logloss_win"]].mean().sort_values("mae")
print("\n=== ACCURACY, 44 races 2025-26 (lower MAE/Brier/logloss better, higher Spearman better) ===")
print(summary.round(3).to_string())

# ---------- 3. decision backtest: pick the max expected-ratio lineup before each 2026 race ----------
pr = prices.set_index("driverId").price
dec = []
for rid in [r for r in eval_races if race_info.loc[r, "year"] == 2026]:
    te, out = fc[rid]
    mask = te.driverId.isin(pr.index).values
    ids = te.driverId.values[mask]; cost = pr.loc[ids].values
    actual = te.points.values[mask]                       # official points scored that day
    best_actual = max(actual[list(c)].sum() / cost[list(c)].sum() for c in itertools.combinations(range(len(ids)), 3))
    for k, (ep, _, _) in out.items():
        e = ep[mask]
        c = max(itertools.combinations(range(len(ids)), 3), key=lambda c: e[list(c)].sum() / cost[list(c)].sum())
        dec.append(dict(model=k, raceId=rid, realised_ratio=actual[list(c)].sum() / cost[list(c)].sum(),
                        oracle=best_actual, lineup=" + ".join(prices.set_index("driverId").surname.loc[ids[list(c)]])))
Dd = pd.DataFrame(dec)
dsum = Dd.groupby("model").agg(mean_realised_ratio=("realised_ratio", "mean"), worst_race=("realised_ratio", "min"),
                               share_of_oracle=("realised_ratio", lambda s: s.sum() / Dd.oracle.iloc[:len(s)].sum()))
fixed = []
for rid in Dd.raceId.unique():
    te = fc[rid][0].set_index("driverId")
    fixed.append(te.points.reindex([863, 859, 876]).fillna(0).sum() / 4)
print("\n=== DECISION BACKTEST: 20 races of 2026, realised point-to-cost ratio of each model's pick ===")
print(dsum.sort_values("mean_realised_ratio", ascending=False).round(3).to_string())
print(f"Oracle (best possible lineup each race, hindsight): {Dd.groupby('raceId').oracle.first().mean():.3f}")
print(f"Fixed Antonelli+Lawson+Lindblad every race: {np.mean(fixed):.3f}")

# ---------- 4. Las Vegas 2026 forecasts from every model ----------
te, out = fc[VEGAS]
V = te[["driverId"]].merge(prices[["driverId", "surname", "price"]], on="driverId").reset_index(drop=True)
mask = te.driverId.isin(prices.driverId).values
for k, (ep, _, _) in out.items(): V[k.split(" ")[0]] = ep[mask]
print("\n=== LAS VEGAS 2026 expected points by model ===")
print(V.sort_values("M7", ascending=False).round(2).to_string(index=False))
print("\n=== Best lineup per model (Las Vegas) ===")
cost = V.price.values; picks = []
for k in out:
    e = V[k.split(" ")[0]].values
    top = sorted(itertools.combinations(range(len(V)), 3), key=lambda c: -e[list(c)].sum() / cost[list(c)].sum())[:2]
    picks.append(dict(model=k, best=" + ".join(V.surname.values[list(top[0])]),
                      exp_ratio=e[list(top[0])].sum() / cost[list(top[0])].sum(),
                      runner_up=" + ".join(V.surname.values[list(top[1])])))
print(pd.DataFrame(picks).round(2).to_string(index=False))
summary.to_csv("analysis/model_comparison_accuracy.csv"); dsum.to_csv("analysis/model_comparison_decision.csv")
V.to_csv("analysis/vegas_forecast_all_models.csv", index=False); Dd.to_csv("analysis/decision_backtest_2026.csv", index=False)

# ---------- figure ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
s2 = summary.sort_values("mae", ascending=False)
ax[0].barh(s2.index, s2.mae, color=["#e4572e" if "ours" in i or "Ens" in i else "#2a6fdb" for i in s2.index])
ax[0].set_xlabel("Points MAE per driver-race (lower = better)"); ax[0].set_title("Forecast accuracy, 2025-26")
d2 = dsum.sort_values("mean_realised_ratio")
ax[1].barh(d2.index, d2.mean_realised_ratio, color=["#e4572e" if "ours" in i or "Ens" in i else "#2a6fdb" for i in d2.index])
ax[1].set_xlabel("Mean realised points / $M"); ax[1].set_title("Lineup decision backtest, 2026")
for a in ax: a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig("analysis/figures/06_model_comparison.png", dpi=130)
