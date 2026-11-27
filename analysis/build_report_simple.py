"""Explanation doc for Team okay (Calibri, black and white text). Output: analysis/Team_okay_Driver_Selection.pdf"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether

OUT, FIG = "analysis/Team_okay_Driver_Selection.pdf", "analysis/figures/"
D = "MTA DA Datasets/datasets/"
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
res = pd.read_csv(D + "results.csv", na_values=r"\N"); races = pd.read_csv(D + "races.csv")
pr = pd.read_csv(D + "prices.csv"); status = pd.read_csv(D + "status.csv")
x = res.merge(races[["raceId", "year"]], on="raceId").query("year == 2026").merge(pr, on="driverId").merge(status, on="statusId")
pick = {"Antonelli", "Lawson", "Lindblad"}

# ---- figure 1: price vs points ----
d = x.groupby(["surname", "price"]).points.mean().reset_index()
fig, ax = plt.subplots(figsize=(7, 2.9))
ax.scatter(d.price, d.points, s=[70 if s in pick else 30 for s in d.surname],
           c=["#e4572e" if s in pick else "#9aa0a6" for s in d.surname], zorder=3)
for _, r in d.iterrows():
    if r.surname in pick or r.surname in {"Verstappen", "Hadjar", "Piastri"}:
        ax.annotate(r.surname, (r.price, r.points), xytext=(5, 3), textcoords="offset points", fontsize=10,
                    fontweight="bold" if r.surname in pick else "normal")
ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(["$1M", "$2M", "$5M", "$10M", "$20M", "$50M"])
ax.set_xlabel("Driver price"); ax.set_ylabel("Points per race (2026)")
fig.tight_layout(); fig.savefig(FIG + "08_price_points_simple.png", dpi=200); plt.close()

# ---- figure 3: reliability of the shortlist ----
short = ["Antonelli", "Lawson", "Lindblad", "Bearman", "Colapinto"]
x["dnf"] = ~x.status.str.contains("Finished|Lap")
rel = x[x.surname.isin(short)].groupby("surname").agg(scored=("points", lambda s: (s > 0).mean()), dnf=("dnf", "mean")).loc[short]
fig, ax = plt.subplots(figsize=(7, 2.5)); yy = np.arange(len(short)); h = 0.38
ax.barh(yy - h / 2, rel.scored * 100, h, color="#2a6fdb", label="Scored points")
ax.barh(yy + h / 2, rel.dnf * 100, h, color="#e4572e", label="Did not finish")
for i, (a, b) in enumerate(zip(rel.scored, rel.dnf)):
    ax.text(a * 100 + 1, i - h / 2, f"{a:.0%}", va="center", fontsize=9); ax.text(b * 100 + 1, i + h / 2, f"{b:.0%}", va="center", fontsize=9)
ax.set_yticks(yy, short); ax.invert_yaxis(); ax.set_xlim(0, 105); ax.set_xlabel("Share of 2026 races (%)")
ax.legend(frameon=False, fontsize=9, loc="lower right"); fig.tight_layout(); fig.savefig(FIG + "09_shortlist_reliability.png", dpi=200); plt.close()

# ---- fonts and styles ----
for n, f in [("Calibri", "calibri.ttf"), ("Calibri-Bold", "calibrib.ttf"), ("Calibri-Italic", "calibrii.ttf"),
             ("Calibri-BoldItalic", "calibriz.ttf")]:
    pdfmetrics.registerFont(TTFont(n, "C:/Windows/Fonts/" + f))
addMapping("Calibri", 0, 0, "Calibri"); addMapping("Calibri", 1, 0, "Calibri-Bold")
addMapping("Calibri", 0, 1, "Calibri-Italic"); addMapping("Calibri", 1, 1, "Calibri-BoldItalic")
K = colors.black
body = ParagraphStyle("body", fontName="Calibri", fontSize=10.5, leading=13, textColor=K, spaceAfter=4)
title = ParagraphStyle("t", parent=body, fontName="Calibri-Bold", fontSize=22, leading=26, spaceAfter=2)
subt = ParagraphStyle("st", parent=body, fontSize=11.5, spaceAfter=0)
h2 = ParagraphStyle("h2", parent=body, fontName="Calibri-Bold", fontSize=14, leading=18, spaceBefore=7, spaceAfter=3, keepWithNext=1)
cap = ParagraphStyle("cap", parent=body, fontName="Calibri-Italic", fontSize=9.5, leading=12, spaceAfter=0)
refs = ParagraphStyle("r", parent=body, fontSize=9, leading=11, leftIndent=12, firstLineIndent=-12, spaceAfter=2)
P = lambda t, s=body: Paragraph(t, s)
W = 6.8 * inch

def grid(rows, widths, bold_rows=(), fs=10.5):
    t = Table([[P(c, ParagraphStyle("c", parent=body, fontSize=fs, leading=fs + 2.5, spaceAfter=0,
                                     fontName="Calibri-Bold" if i == 0 or i in bold_rows else "Calibri")) for c in r]
               for i, r in enumerate(rows)], colWidths=widths)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, K), ("LINEBELOW", (0, 0), (-1, 0), 0.5, K),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, K), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t

def figure(path, ratio, text, width=W):
    return KeepTogether([Image(FIG + path, width=width, height=width * ratio), P(text, cap), Spacer(1, 4)])

s = []
s += [P("Las Vegas GP 2026 Driver Selection", title), P("Team okay, MTA Data Series 2026", subt), Spacer(1, 12)]

# ---------- shortlist ----------
s.append(P("My shortlist is below, ranked by expected points per dollar. My preferred lineup is the top three, which "
           "costs $4M and should score about 19 points, a point-to-cost ratio of about 4.8. That was the highest "
           "expected ratio of all 1,330 possible lineups. Bearman and Colapinto are close alternatives for the third "
           "seat. I left out pricier drivers such as Hadjar ($5M), since adding him would lower the ratio to about 3.3."))
rows = [["Rank", "Driver", "Team", "Price", "Expected points"],
        ["1", "Andrea Kimi Antonelli", "Mercedes", "$2M", "12.4"],
        ["2", "Liam Lawson", "RB", "$1M", "4.2"],
        ["3", "Arvid Lindblad", "RB", "$1M", "2.9"],
        ["4", "Oliver Bearman", "Haas", "$1M", "1.8"],
        ["5", "Franco Colapinto", "Alpine", "$1M", "1.8"]]
pick_t = Table([[P(c, ParagraphStyle("pc", parent=body, fontSize=10.5, leading=13, spaceAfter=0,
                                     fontName="Calibri-Bold" if i <= 3 else "Calibri")) for c in r]
                for i, r in enumerate(rows)], colWidths=[0.6 * inch, 2.3 * inch, 1.3 * inch, 0.9 * inch, 1.4 * inch])
pick_t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1, K), ("LINEBELOW", (0, 0), (-1, 0), 0.5, K),
                            ("LINEBELOW", (0, 3), (-1, 3), 1, K), ("LEFTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
s += [pick_t, P("The top three (in bold) form my preferred lineup. Expected points are the average of the models "
                "described in section 4.", cap)]

# ---------- 1. data ----------
s.append(P("1. Data and cleaning", h2))
s.append(P("The case data covers every Formula 1 race from 1950 to round 20 of 2026. I built the analysis around "
           "results.csv (27,678 driver-race rows) and joined it to the race, circuit, constructor, status and "
           "qualifying tables, plus the 21 fixed prices. Missing values are stored as \\N; 40% of finishing positions "
           "are blank because retired drivers are unclassified, so I used positionOrder, which ranks every starter. "
           "Pit-lane starts (grid 0) were moved to the back. Sixty 2026 rows use car numbers that differ from the "
           "price file, so all joins use driver ID. Lawson's three races for Red Bull were handled by giving each "
           "driver their latest team, and the unpriced Camara was excluded. I re-scored all races since 2010 with "
           "the current points scale and left out sprints."))

# ---------- 2. findings ----------
s.append(P("2. What I found", h2))
s.append(P("Price is a weak guide to points: the rank correlation between price and 2026 points per race is only "
           "0.32. Antonelli averages about 18 points a race for $2M, while Verstappen averages about 13 for $70M "
           "(Figure 1). The car matters far more than the driver. From 2014 to 2026 the team in a given season "
           "explains about 55% of the variation in points and the driver within that team about 6%, in line with "
           "Bell et al. (2016). That pointed me toward cheap drivers in strong cars, and RB has "
           "been the best midfield team this year."))
s.append(figure("08_price_points_simple.png", 2.9 / 7 * 0.72, "Figure 1. Price vs. points per race in 2026. My three picks are highlighted.", W * 0.72))
s.append(P("Las Vegas is also more chaotic than most tracks. From 2023 to 2025 the rank correlation between grid and "
           "finish was 0.36 there, against 0.66 elsewhere, which helps midfield starters. Among the budget drivers, "
           "Lawson scored in 75% of 2026 races and retired once, Lindblad scored in 55%, and Bearman scored in 20% "
           "with a 30% retirement rate."))

# ---------- 3. method ----------
s.append(P("3. Method", h2))
s.append(P("For every driver and race I built features from information available before that race: weighted "
           "recent points, finishing position and grid slot, car strength, retirement rate, circuit history and "
           "the gap to the team-mate. A LightGBM model (Ke et al., 2017) trained on 2012 to 2026 predicts finishing "
           "position; recent form, car strength and grid form were the most important inputs. I then simulated "
           "Las Vegas 20,000 times, adding errors drawn from the model's real mistakes (crashes included), and "
           "scored all 1,330 lineups on expected points per dollar and on downside risk. The top "
           "three have a 2.2% chance of scoring nothing."))

# ---------- 4. testing ----------
s.append(P("4. Testing against published methods", h2))
s.append(P("I rebuilt simplified versions of the published methods in the table below "
           "and tuned them on 2024. Each then predicted all 44 races of 2025 and 2026 from earlier "
           "races only, and picked its best-value lineup before each 2026 race. The 2026 dynamic model was fitted "
           "with a Kalman filter instead of the paper's full Bayesian sampling."))
s.append(grid([["Method", "Points error", "Rank correlation", "Per $1M, 2026"],
               ["My model (LightGBM and simulation)", "3.45", "0.597", "5.99"],
               ["Simple recent form", "3.30", "0.586", "5.96"],
               ["Team and driver model (Bell et al., 2016)", "3.28", "0.585", "5.75"],
               ["Dynamic ability model (Lindner et al., 2026)", "3.53", "0.598", "5.62"],
               ["Plackett-Luce, top ten (Henderson and Kirrane, 2018)", "3.91", "0.566", "5.61"],
               ["Elo rating", "4.10", "0.524", "4.18"],
               ["Driver and car rating (van Kesteren and Bergkamp, 2023)", "4.37", "0.539", "2.97"]],
              [3.6 * inch, 0.95 * inch, 1.15 * inch, 1.1 * inch], fs=9.5))
s.append(P("Points error is the average gap between expected and actual points. Best possible in hindsight: 6.60 per $1M.", cap))
s.append(Spacer(1, 4))
s.append(P("My model earned the most per dollar and the dynamic model was best at predicting winners. Eight of the "
           "nine methods picked Antonelli, Lawson and Lindblad; mine had Lindblad and Bearman almost tied."))

# ---------- 5. risks ----------
s.append(P("5. Risks and limitations", h2))
s.append(P("Antonelli supplies about two thirds of the expected points, with a 90% chance of scoring. If he "
           "retires, Lawson and Lindblad should still give a ratio of roughly 1.3 to 1.8, well above a $138M lineup "
           "of Verstappen, Russell and Leclerc (0.24). Las Vegas qualifying was not in the data, there are only three past Las Vegas races, and the "
           "fixed prices were set with hindsight, so the 2026 back-test is likely optimistic."))

s.append(Spacer(1, 6))
s.append(P("Acknowledgement: I used Claude, an AI assistant, to help write and debug the Python code and to find related research. "
           "All numbers here come from that code and the case data.", cap))

s.append(P("References", h2))
for r in [
    "Bell, A., Smith, J., Sabel, C. E., &amp; Jones, K. (2016). Formula for success: Multilevel modelling of Formula One driver and constructor performance, 1950-2014. <i>Journal of Quantitative Analysis in Sports, 12</i>(2), 99-112.",
    "Henderson, D. A., &amp; Kirrane, L. J. (2018). A comparison of truncated and time-weighted Plackett-Luce models for probabilistic forecasting of Formula One results. <i>Bayesian Analysis, 13</i>(2), 335-358.",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>Advances in Neural Information Processing Systems, 30</i>.",
    "Lindner, T., Almeida, R. J., Baştürk, N., &amp; Smeekes, S. (2026). Drivers of success: A Bayesian state-space model to disentangling latent driver and constructor abilities in Formula One. <i>arXiv:2608.04629</i>.",
    "van Kesteren, E.-J., &amp; Bergkamp, T. (2023). Bayesian analysis of Formula One race results: Disentangling driver skill and constructor advantage. <i>Journal of Quantitative Analysis in Sports, 19</i>(4), 273-293.",
]:
    s.append(P(r, refs))

def footer(c, d):
    c.saveState(); c.setFont("Calibri", 9); c.setFillColor(K)
    c.drawRightString(7.65 * inch, 0.38 * inch, f"Page {d.page}"); c.restoreState()

SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch, topMargin=0.6 * inch, bottomMargin=0.65 * inch,
                  title="Las Vegas GP 2026 Driver Selection", author="Team okay").build(s, onFirstPage=footer, onLaterPages=footer)
from pypdf import PdfReader; print("pages:", len(PdfReader(OUT).pages))
