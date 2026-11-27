"""
Exports everything the Las Vegas Lineup Lab website needs into website/lineup_data.json.
Run from the project root:  python analysis/export_web_data.py
- forecasts from all 9 methods (model.py = main, compare_models.py M0-M7, statespace_model.py M8)
- 2,000 of the 20,000 simulated races (finishing rank of every priced driver), from model.py (seed 42)
- the official Las Vegas 2026 result (same hand-entered table as post_race.py)
"""
import io, contextlib, json
import pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("analysis/model.py", encoding="utf-8").read())
D_ = "MTA DA Datasets/datasets/"
cons = pd.read_csv(D_ + "constructors.csv").set_index("constructorId").name
codes = pd.read_csv(D_ + "drivers.csv", encoding="latin1").set_index("driverId").code
allm = pd.read_csv("analysis/vegas_forecast_all_models.csv").set_index("driverId")
ss = pd.read_csv("analysis/vegas_forecast_statespace.csv").set_index("driverId")
ACTUAL = {830: 25, 846: 18, 857: 15, 863: 12, 842: 10, 861: 8, 1: 6, 832: 4, 847: 2, 844: 1}
RESULT = {830: "P1", 846: "P2", 857: "P3", 863: "P4", 842: "P5", 861: "P6", 1: "P7", 832: "P8", 847: "P9", 844: "P10",
          807: "P11", 864: "P12", 860: "P13", 859: "P14", 865: "P15", 840: "P17", 822: "P18", 4: "DNF", 876: "DNF",
          815: "DNF", 848: "DNS"}
TEAM = {"Mercedes": "Mercedes", "Red Bull": "Red Bull", "Ferrari": "Ferrari", "McLaren": "McLaren",
        "Aston Martin": "Aston Martin", "Alpine F1 Team": "Alpine", "Williams": "Williams", "RB F1 Team": "Racing Bulls",
        "Haas F1 Team": "Haas", "Audi": "Audi", "Cadillac F1 Team": "Cadillac"}
drivers = []
for k, r in X.reset_index(drop=True).iterrows():
    d = int(r.driverId)
    drivers.append(dict(id=d, code=codes[d], name=r["name"], team=TEAM.get(cons[int(r.constructorId)], cons[int(r.constructorId)]),
        price=int(r.price), p_points=round(float(r.p_points), 3), p_podium=round(float(r.p_podium), 3),
        pred_pos=round(float(r.pred_pos), 2),
        pts=dict(m6=round(float(r.exp_pts), 3), **{f"m{i}": round(float(allm.loc[d, f"M{i}"]), 3) for i in (0, 1, 2, 3, 4, 5, 7)},
                 m8=round(float(ss.loc[d, "exp_pts"]), 3)),
        actual=ACTUAL.get(d, 0), result=RESULT.get(d, "–")))
CH = "0123456789abcdefghijklmnopqrstuvwxyz"
sims = "".join(CH[int(v)] for row in ranks[:2000] for v in row)   # rank 1..21 per driver, row-major
json.dump(dict(drivers=drivers, nsims=2000, sims=sims), open("website/lineup_data.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(drivers), "drivers;", len(sims), "sim chars;", "check ANT m6", drivers[[x['code'] for x in drivers].index('ANT')]['pts'])
