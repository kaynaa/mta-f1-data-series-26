"""Builds the 2-page methodology PDF: analysis/MTA_Driver_Selection_Methodology.pdf"""
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether)

OUT = "analysis/MTA_Driver_Selection_Methodology.pdf"
FIG = "analysis/figures/"
ACC = colors.HexColor("#2a6fdb"); INK = colors.HexColor("#1f2329"); MUTE = colors.HexColor("#5f6670")
LIGHT = colors.HexColor("#eef3fc"); RULE = colors.HexColor("#c9d3e3")

ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=8.4, leading=10.6, textColor=INK)
small = ParagraphStyle("s", parent=base, fontSize=7.3, leading=9, textColor=MUTE)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=INK)
sub = ParagraphStyle("sub", parent=base, fontSize=8.6, textColor=MUTE)
h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=9.6, leading=12, textColor=ACC,
                    spaceBefore=5, spaceAfter=2)
bul = ParagraphStyle("bul", parent=base, leftIndent=9, bulletIndent=0)
ref = ParagraphStyle("ref", parent=small, leftIndent=10, firstLineIndent=-10, textColor=INK)

P = lambda t, s=base: Paragraph(t, s)
B = lambda t: Paragraph(t, bul, bulletText="•")

def table(data, widths, header=True, fs=7.4):
    t = Table([[P(c, ParagraphStyle("c", parent=base, fontSize=fs, leading=fs + 1.6,
                                     fontName="Helvetica-Bold" if (header and i == 0) else "Helvetica"))
                for c in row] for i, row in enumerate(data)], colWidths=widths)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.6, ACC), ("LINEBELOW", (0, -1), (-1, -1), 0.4, RULE),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2), ("LEFTPADDING", (0, 0), (-1, -1), 3)]
    t.setStyle(TableStyle(st)); return t

W = 7.5 * inch
story = []
story += [P("Las Vegas GP 2026 — Driver Selection Methodology", h1),
          P("MTA Data Series 2026 &nbsp;·&nbsp; Team: <i>[Team Name]</i> &nbsp;·&nbsp; Objective: maximise "
            "Σ race points ÷ Σ driver price for exactly three drivers", sub), Spacer(1, 6)]

# Answer box
box = Table([[P("<b>Final lineup:</b> Andrea Kimi Antonelli ($2M) + Liam Lawson ($1M) + Arvid Lindblad ($1M) "
                "&nbsp;=&nbsp; <b>$4M total</b>", ParagraphStyle("x", parent=base, fontSize=9.4, leading=12)),],
             [P("Projected 19.4 points → <b>expected point-to-cost ratio ≈ 4.9</b> (vs 0.24 for Verstappen + Russell + "
                "Leclerc at $138M). Ranked #1 of all 1,330 possible lineups; P(lineup scores 0) = 2.2%. "
                "Selected by 7 of 8 independently implemented forecasting models.")]], colWidths=[W])
box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("LINEBEFORE", (0, 0), (0, -1), 3, ACC),
                         ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 3),
                         ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
story += [box, Spacer(1, 4)]

# 1. Data
story.append(P("1. Data and staging", h2))
story.append(table([
    ["File", "Rows", "Coverage", "Role in analysis"],
    ["results.csv", "27,678", "1950–2026, 1,169 races", "Target: finishing order and points (core table)"],
    ["races.csv / circuits.csv", "1,172 / 78", "1950–2026", "Dates, rounds, circuit type (street vs permanent)"],
    ["qualifying.csv", "11,408", "1994–2026", "Grid-position form feature"],
    ["constructors.csv, status.csv", "214 / 141", "—", "Team identity (car strength); finish vs DNF"],
    ["lap_times / pit_stops", "639k / 13k", "1996– / 2011–", "Track-character checks (EDA only)"],
    ["driver/constructor_standings", "35.8k / 220", "1950–2026", "Cross-check of season point totals"],
    ["prices.csv", "21", "fixed", "Cost side of the ratio (frozen per case FAQ)"],
], [1.75 * inch, 0.8 * inch, 1.45 * inch, 3.5 * inch]))
story.append(Spacer(1, 3))
for t in ["<b>Quality checks:</b> no duplicate rows or duplicate driver-race keys; <font face='Courier'>\\N</font> parsed as missing "
          "(40% of <i>position</i> is missing = non-classified finishers, kept via <i>positionOrder</i>); grid 0 (pit-lane start) "
          "imputed to back of grid.",
          "<b>Consistency fixes:</b> 60 rows have car numbers that differ from the price file (Verstappen 3/33, Norris 1/4, "
          "Bearman 87/38) — all joins use <i>driverId</i>, never number. Lawson’s 3-race Red Bull stint (Rd 12–14) handled "
          "by using each driver’s latest team for Las Vegas. Camara is unpriced and excluded.",
          "<b>Scope:</b> races only (sprints excluded per FAQ); modern era (2010+) with points re-scored on the current "
          "25-18-15-12-10-8-6-4-2-1 scale so seasons are comparable (removes 2014 double points and fastest-lap bonus)."]:
        story.append(B(t))

# 2. EDA
story.append(P("2. Exploratory analysis — key insights", h2))
eda_txt = [B("<b>Price is a weak signal of output.</b> Spearman ρ(price, 2026 points/race) = 0.32. Antonelli earns "
             "17.95 pts/race for $2M (9.0 pts/$M); Verstappen 12.95 for $70M (0.18 pts/$M) — a ~50× value gap."),
           B("<b>The car dominates.</b> Variance decomposition of points (2014–26): team-season 55%, driver-within-team 6%, "
             "race noise 39% — consistent in direction with Bell et al. (2016). Budget picks should sit in the strongest "
             "cheap car (RB, best midfield team in 2026)."),
           B("<b>Las Vegas is chaotic.</b> Grid-to-finish ρ = 0.36 at Vegas vs 0.66 elsewhere; 4.7 vs 3.3 positions changed "
             "per driver; DNF rate 17% vs 15%. More randomness favours cheap drivers starting mid-pack."),
           B("<b>Budget-driver risk differs.</b> Points-scoring rate 2026: Lawson 75% (DNF 5%), Lindblad 55%, Colapinto 40%, "
             "Bearman 20% (DNF 30%).")]
img = Image(FIG + "01_price_vs_points.png", width=3.05 * inch, height=1.97 * inch)
eda = Table([[eda_txt, [img, P("Fig 1. Price vs 2026 points per race (log scale).", small)]]],
            colWidths=[4.4 * inch, 3.1 * inch])
eda.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                         ("RIGHTPADDING", (0, 0), (0, 0), 8)]))
story.append(eda)

# 3. Model
story.append(P("3. Modelling pipeline (Python: pandas, LightGBM, NumPy, SciPy, scikit-learn)", h2))
for t in ["<b>Features (strictly pre-race, no leakage):</b> exponentially-weighted driver points/finish/grid, season-to-date "
          "form, constructor (car) strength, DNF rate, driver history at the circuit and on street circuits, experience, "
          "driver-vs-team-mate gap. Top drivers of the model (gain): driver form 30%, car strength 24%, grid form 12%.",
          "<b>Model:</b> LightGBM gradient-boosted trees (Ke et al., 2017) predicting finishing position, trained 2012–2026.",
          "<b>Uncertainty:</b> 20,000 Monte Carlo races — predicted position + bootstrapped out-of-sample residuals "
          "(captures crashes/DNFs), re-ranked and scored with the official points table.",
          "<b>Optimiser:</b> all C(21,3) = 1,330 lineups scored on expected ratio, median, 10th percentile and P(zero) — "
          "a mean-risk view in the spirit of Markowitz (1952)."]:
    story.append(B(t))

# 4. Benchmark
story.append(P("4. Validation and benchmarking against published methods", h2))
story.append(P("Each method was re-implemented and run walk-forward: hyper-parameters tuned on the 24 races of 2024, "
               "then every race of 2025–26 (44) forecast using only earlier races. The decision test re-picks the "
               "best-ratio lineup before each 2026 race and records the ratio actually realised."))
story.append(Spacer(1, 3))
bench = (table([
    ["Model (source)", "Points MAE ↓", "Rank ρ ↑", "Brier top-10 ↓", "Realised ratio 2026 ↑", "Vegas pick"],
    ["LightGBM + Monte Carlo (ours)", "3.45", "<b>0.597</b>", "<b>0.171</b>", "<b>5.99</b>", "ANT+LAW+BEA*"],
    ["Naive EWMA form (baseline)", "3.30", "0.586", "—", "5.96", "ANT+LAW+LIN"],
    ["Ensemble (M1, M4, M5, ours)", "3.67", "0.591", "0.176", "5.91", "ANT+LAW+LIN"],
    ["Multilevel driver/team/team-season (Bell et al., 2016)", "<b>3.28</b>", "0.585", "—", "5.75", "ANT+LAW+LIN"],
    ["Truncated time-weighted Plackett–Luce (Henderson &amp; Kirrane, 2018)", "3.91", "0.566", "0.179", "5.61", "ANT+LAW+LIN"],
    ["Multiplayer Elo (Elo, 1978)", "4.10", "0.524", "0.187", "4.18", "ANT+LAW+LIN"],
    ["Full time-weighted Plackett–Luce (Plackett, 1975; H&amp;K, 2018)", "4.37", "0.543", "0.191", "3.85", "ANT+LAW+LIN"],
    ["Driver+constructor ROL (van Kesteren &amp; Bergkamp, 2023)", "4.37", "0.539", "0.191", "2.97", "ANT+LAW+LIN"],
], [3.15 * inch, 0.75 * inch, 0.6 * inch, 0.85 * inch, 1.15 * inch, 1.0 * inch], fs=7.1))
story.append(KeepTogether([bench, P("Hindsight-optimal lineup averaged 6.60; holding ANT+LAW+LIN every 2026 race would have realised 5.98. "
               "*LightGBM ranks LIN a close second. Bell and van Kesteren &amp; Bergkamp are simplified re-implementations "
               "(ridge/BLUP and MAP estimates, not full Bayesian fits).", small)]))
story.append(Spacer(1, 2))
story.append(KeepTogether([Image(FIG + "06_model_comparison.png", width=6.3 * inch, height=2.4 * inch),
                           P("Fig 2. Forecast accuracy (left) and realised point-to-cost ratio of each model’s lineup (right).", small)]))
story.append(P("<b>Insights:</b> (i) models fit only to the top-10 finishing order beat full-order models — the back of "
               "the field and DNFs add noise, echoing Henderson &amp; Kirrane’s truncated model; (ii) the career-level "
               "driver/constructor model is built for attribution, not next-race forecasting, and reacts too slowly to "
               "2026 car-performance shifts; (iii) the lineup decision is robust across model families.", base))

# 5. Risk
story.append(P("5. Risk management and alternatives", h2))
for t in ["<b>Concentration risk:</b> Antonelli supplies ~70% of projected points (P(points) 90%, P(podium) 55%). If he "
          "retires, the lineup still scores ~5 pts (ratio ~1.3) — still 5× the expected ratio of "
          "Verstappen + Russell + Leclerc (0.24).",
          "<b>Third seat is the marginal decision:</b> Lindblad vs Bearman differ by ~0.03 in expected ratio. Lindblad is "
          "preferred by 7/8 models (stronger RB car, 65% Q3 rate vs 11%); Bearman’s case rests on P10 at Vegas 2025.",
          "<b>Adding spend does not pay:</b> upgrading the third seat to Hadjar ($5M, 9.2 exp. pts) lowers the ratio to 3.3; "
          "every extra $1M must add ≥4.9 expected points to break even.",
          "<b>Limitations:</b> 2026 Vegas qualifying not in the data (grid unknown at forecast time); 3 Vegas races of "
          "history; fixed prices embed hindsight, so the 2026 decision backtest is optimistic."]:
    story.append(B(t))
story.append(P("<b>AI use:</b> an AI assistant (Claude) was used to draft analysis code and locate literature; all results "
               "are reproducible from the scripts <font face='Courier'>eda.py</font>, <font face='Courier'>model.py</font> "
               "and <font face='Courier'>compare_models.py</font>.", small))

# References
story.append(P("References", h2))
refs = [
    "Bell, A., Smith, J., Sabel, C. E., &amp; Jones, K. (2016). Formula for success: Multilevel modelling of Formula One driver and constructor performance, 1950–2014. <i>Journal of Quantitative Analysis in Sports, 12</i>(2), 99–112. https://doi.org/10.1515/jqas-2015-0050",
    "Elo, A. E. (1978). <i>The rating of chessplayers, past and present</i>. Arco.",
    "Henderson, D. A., &amp; Kirrane, L. J. (2018). A comparison of truncated and time-weighted Plackett–Luce models for probabilistic forecasting of Formula One results. <i>Bayesian Analysis, 13</i>(2), 335–358. https://doi.org/10.1214/17-BA1048",
    "Hunter, D. R. (2004). MM algorithms for generalized Bradley–Terry models. <i>The Annals of Statistics, 32</i>(1), 384–406.",
    "Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>Advances in Neural Information Processing Systems 30</i>.",
    "Luce, R. D. (1959). <i>Individual choice behavior: A theoretical analysis</i>. Wiley.",
    "Markowitz, H. (1952). Portfolio selection. <i>The Journal of Finance, 7</i>(1), 77–91.",
    "Phillips, A. J. K. (2014). Uncovering Formula One driver performances from 1950 to 2013 by adjusting for team and competition effects. <i>Journal of Quantitative Analysis in Sports, 10</i>(2), 261–278. https://doi.org/10.1515/jqas-2013-0031",
    "Plackett, R. L. (1975). The analysis of permutations. <i>Journal of the Royal Statistical Society: Series C (Applied Statistics), 24</i>(2), 193–202.",
    "van Kesteren, E.-J., &amp; Bergkamp, T. (2023). Bayesian analysis of Formula One race results: Disentangling driver skill and constructor advantage. <i>Journal of Quantitative Analysis in Sports, 19</i>(4), 273–293. https://arxiv.org/abs/2203.08489",
    "MTA Data Series (2026). <i>2026 MTA Data Series: Case Package</i> and datasets (Ergast-format F1 results, 1950–2026).",
]
for r in refs: story.append(P(r, ref))

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(MUTE)
    c.drawString(0.5 * inch, 0.35 * inch, "MTA Data Series 2026 · Driver Selection Methodology")
    c.drawRightString(8.0 * inch, 0.35 * inch, f"Page {d.page}"); c.restoreState()

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.5 * inch, rightMargin=0.5 * inch,
                        topMargin=0.45 * inch, bottomMargin=0.55 * inch,
                        title="Las Vegas GP 2026 — Driver Selection Methodology", author="[Team Name]")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
from pypdf import PdfReader; print("pages:", len(PdfReader(OUT).pages))
