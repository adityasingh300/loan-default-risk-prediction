"""Build the 20-slide, editable PowerPoint directly from the final run."""

import numpy as np
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt
from PIL import Image
from .config import CFG, ROOT, MET, REPORT, read
from .reporting import csv
from .preprocessing import LABELS

NAVY = "143348"
TEAL = "087E76"
INK = "264355"
MUTED = "526C79"
WHITE = "FFFFFF"
PALE = "E8F3F1"
GOLD = "B56B37"


def color(s):
    return RGBColor.from_string(s)


def text(slide, x, y, w, h, msg, size=20, ink=INK, bold=False, font="Aptos"):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.025)
    p = tf.paragraphs[0]
    p.text = str(msg)
    p.font.name = font
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color(ink)
    return shape


def table(slide, x, y, w, h, headers, rows, widths=None):
    tab = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)
    ).table
    if widths:
        for c, ratio in zip(tab.columns, widths):
            c.width = Inches(w * ratio)
    for ri, values in enumerate([headers] + rows):
        for ci, v in enumerate(values):
            cell = tab.cell(ri, ci)
            cell.text = str(v)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(
                NAVY if ri == 0 else PALE if ri % 2 else "F7FAFA"
            )
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.font.name = "Aptos"
            p.font.size = Pt(15)
            p.font.bold = ri == 0
            p.font.color.rgb = color(WHITE if ri == 0 else INK)
    return tab


def graph(
    slide,
    x,
    y,
    w,
    h,
    categories,
    series,
    kind=XL_CHART_TYPE.COLUMN_CLUSTERED,
    percent=False,
):
    data = CategoryChartData()
    data.categories = list(map(str, categories))
    for name, vals in series.items():
        data.add_series(name, [float(v) for v in vals])
    chart = slide.shapes.add_chart(
        kind, Inches(x), Inches(y), Inches(w), Inches(h), data
    ).chart
    chart.has_legend = len(series) > 1
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.font.name = "Aptos"
    chart.font.size = Pt(12)
    for s, shade in zip(chart.series, [TEAL, NAVY, GOLD]):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = color(shade)
        s.format.line.color.rgb = color(shade)
    chart.value_axis.has_major_gridlines = True
    if percent:
        chart.value_axis.tick_labels.number_format = "0%"
    return chart


def deck(meta):
    p = Presentation()
    p.slide_width = Inches(13.333)
    p.slide_height = Inches(7.5)
    info = meta["data"]
    t = meta["test"]
    k = read(MET / "portfolio.json")
    scope = (
        f"LendingClub  /  {info['mode']} mode  /  {info['cohort_rows']:,} mature loans"
    )

    def slide(title, section, source):
        s = p.slides.add_slide(p.slide_layouts[6])
        text(s, 0.72, 0.32, 11, 0.3, section.upper(), 12, TEAL, True)
        text(s, 0.70, 0.83, 12.0, 0.85, title, 32, NAVY, True, "Georgia")
        text(s, 0.72, 7.00, 11.9, 0.28, scope, 11, MUTED)
        text(s, 12.05, 6.97, 0.65, 0.3, str(len(p.slides)), 12, TEAL, True)
        s.notes_slide.notes_text_frame.text = (
            source
            + "\nSource: local LendingClub files and the project-generated metrics. https://www.kaggle.com/datasets/wordsforthewise/lending-club"
        )
        return s

    def narrative(s, headline, body):
        text(s, 0.75, 2.05, 5.0, 2, headline, 29, NAVY, True, "Georgia")
        text(s, 6.2, 2.08, 6.2, 3.6, body, 23, INK)

    def foot(s, msg):
        text(s, 0.75, 6.22, 12, 0.6, msg, 16, MUTED)

    s = p.slides.add_slide(p.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = color(NAVY)
    text(s, 0.94, 0.83, 11, 0.5, "CREDIT RISK RESEARCH", 15, "7ED7C9", True)
    text(
        s,
        0.88,
        1.93,
        11.4,
        2.3,
        "Loan default\nrisk prediction",
        53,
        WHITE,
        True,
        "Georgia",
    )
    text(
        s,
        0.94,
        4.65,
        11,
        1.2,
        "How well can borrower information identify loans that need a closer look?",
        26,
        "E3F0ED",
    )
    text(s, 0.95, 6.46, 11, 0.45, scope, 16, "B9D8D6")
    s.notes_slide.notes_text_frame.text = "Educational research prototype. Source: local accepted and rejected LendingClub files."
    s = slide("How often did loans charge off?", "Problem", "metrics/portfolio.json")
    text(
        s, 0.76, 1.95, 5.5, 1.05, f"{k['default_rate']:.1%}", 64, TEAL, True, "Georgia"
    )
    text(s, 0.8, 3.13, 4.9, 0.85, "of analyzed loans charged off", 25, NAVY)
    text(
        s,
        6.2,
        2.08,
        6.0,
        2.35,
        f"Out of {int(k['loans']):,} loans with a known outcome, {int(k['defaults']):,} charged off and {int(k['paid']):,} were fully repaid.",
        26,
        INK,
    )
    foot(
        s,
        "A charge-off means the lender judged collection unlikely. Later recoveries can still reduce the loss.",
    )
    s = slide(
        "Three questions for a loan reviewer",
        "Business objectives",
        "metrics/test_metrics.json",
    )
    table(
        s,
        0.75,
        1.98,
        11.8,
        3.72,
        ["Question", "What to count", "Why it matters"],
        [
            [
                "Which defaults did we catch?",
                "Defaults flagged out of all defaults",
                "Shows how many cases a reviewer could investigate",
            ],
            [
                "How many flags were useful?",
                "Defaults among flagged loans",
                "Shows how much review time goes to false alarms",
            ],
            [
                "Can we trust a probability?",
                "Predicted versus observed rates",
                "Checks whether a 20% estimate corresponds to about 20 defaults per 100 loans",
            ],
        ],
        [0.28, 0.33, 0.39],
    )
    s = slide(
        "How we tested predictions on later loans",
        "Methodology",
        "sql/data_extraction.sql and src/train.py",
    )
    steps = [
        "Source files",
        "Select loans",
        "Training",
        "Adjust scores",
        "Choose rule",
        "Final test",
    ]
    for i, label in enumerate(steps):
        x = 0.75 + i * 2.03
        n = s.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(x),
            Inches(2.45),
            Inches(1.75),
            Inches(1.1),
        )
        n.fill.solid()
        n.fill.fore_color.rgb = color(PALE)
        n.line.color.rgb = color(TEAL)
        n.text = label
        para = n.text_frame.paragraphs[0]
        para.font.name = "Aptos"
        para.font.size = Pt(17)
        para.font.color.rgb = color(NAVY)
        if i < len(steps) - 1:
            text(s, x + 1.77, 2.68, 0.28, 0.4, "›", 22, TEAL, True)
    text(
        s,
        0.8,
        4.22,
        11.8,
        1.25,
        "We kept loans from each month together. We chose the model and review cutoff before checking the outcomes of the final group.",
        23,
    )
    s = slide("Tools behind the analysis", "Technology", "requirements.txt and main.py")
    table(
        s,
        0.75,
        1.92,
        11.8,
        3.7,
        ["Work", "Implementation"],
        [
            ["Import and query", "pandas, NumPy and indexed SQLite tables"],
            [
                "Statistics and visual analysis",
                "SciPy, Statsmodels, Matplotlib and Seaborn",
            ],
            [
                "Model and policy",
                "Scikit-learn pipelines, joblib and configuration in YAML",
            ],
            ["Review and reporting", "Streamlit, Plotly, Jupyter and python-pptx"],
        ],
        [0.35, 0.65],
    )
    s = slide("Which loans count in the study?", "Dataset", "metrics/data_quality.json")
    table(
        s,
        0.75,
        1.85,
        7.0,
        3.83,
        ["Population", "Records"],
        [
            ["Accepted loans with valid IDs", f"{info['valid_accepted_ids']:,}"],
            ["Accepted loans in the study sample", f"{info['retained']:,}"],
            [
                "Old enough for follow-up, with a known outcome",
                f"{info['cohort_rows']:,}",
            ],
            ["Rejected applications profiled separately", f"{info['rejected_rows']:,}"],
        ],
        [0.72, 0.28],
    )
    text(
        s,
        8.06,
        2.10,
        4.39,
        3.42,
        f"Eligible originations end in {info['maturity_cutoff']}, allowing a common {CFG['max_term_months']}-month window for both terms. Rejected applications lack repayment outcomes.",
        21,
    )
    s = slide(
        "How the dashboard totals stay consistent",
        "Database",
        "sql/create_tables.sql, sql/data_extraction.sql, sql/risk_analysis_queries.sql",
    )
    narrative(
        s,
        "One list of eligible loans",
        f"The indexed loans table keeps {info['retained']:,} records. A cohort view applies the maturity and target rules once. All portfolio totals and segment tables query that view.",
    )
    foot(
        s, "Monthly SQL uses a window function to accumulate lending volume over time."
    )
    s = slide(
        "How we kept hindsight out of the score",
        "Data preparation",
        "metrics/missing_values.csv and metrics/feature_audit.csv",
    )
    table(
        s,
        0.75,
        1.87,
        11.8,
        4.05,
        ["Issue", "Treatment"],
        [
            [
                "Unresolved loan status",
                "Leave out loans whose final outcome is unknown.",
            ],
            [
                "Missing or invalid measures",
                "Normalize types and dates. Learn numerical medians on training loans.",
            ],
            [
                "Extreme observations",
                "Check unusually high and low values. Keep them when they are valid.",
            ],
            [
                "Offer and servicing information",
                "Exclude grade, installment, interest, balances and repayment history from applicant scoring.",
            ],
        ],
        [0.32, 0.68],
    )
    s = slide(
        "Charge-offs were less frequent at higher credit scores",
        "Portfolio",
        "metrics/sql_by_fico_band.csv",
    )
    f = csv("sql_by_fico_band")
    graph(
        s,
        0.8,
        1.88,
        7.6,
        4.05,
        f.segment,
        {"Charge-off rate": f.default_rate},
        percent=True,
    )
    text(
        s,
        8.65,
        2.10,
        3.95,
        3.85,
        f"The observed rate was {f.iloc[0].default_rate:.1%} in the {f.iloc[0].segment} band (n={int(f.iloc[0].n):,}) and {f.iloc[-1].default_rate:.1%} in the {f.iloc[-1].segment} band (n={int(f.iloc[-1].n):,}).",
        22,
    )
    foot(
        s,
        "FICO is a bureau credit score. Each bar shows the share of loans in that score range that charged off.",
    )
    s = slide(
        "Which details helped the model rank risk?",
        "Risk factors",
        "metrics/selected_permutation.csv",
    )
    im = csv("selected_permutation").head(5)
    graph(
        s,
        0.75,
        1.81,
        8.0,
        4.36,
        im.feature.map(lambda x: LABELS.get(x, x.replace("_", " "))),
        {"Drop in average precision": im.ap_drop},
        XL_CHART_TYPE.BAR_CLUSTERED,
    )
    text(
        s,
        9.0,
        2.0,
        3.42,
        3.98,
        "A longer bar means the model had more trouble finding defaults when that detail was randomly reassigned between borrowers.",
        19,
    )
    s = slide(
        "How do borrower details relate to default odds?",
        "Statistical findings",
        "metrics/odds_ratios.csv",
    )
    stats = csv("odds_ratios").iloc[:4]
    table(
        s,
        0.75,
        1.86,
        11.8,
        3.4,
        ["Borrower detail", "Increase", "Change in odds", "95% range of change"],
        [
            [
                LABELS.get(r.feature, r.feature),
                f"{r.increment:g}",
                f"{r.odds_ratio - 1:+.0%}",
                f"{r.lower_95 - 1:+.0%} to {r.upper_95 - 1:+.0%}",
            ]
            for r in stats.itertuples()
        ],
        [0.39, 0.17, 0.2, 0.24],
    )
    foot(
        s,
        "Odds compare the chances of default and repayment. Each estimate holds the other included borrower details fixed.",
    )
    s = slide(
        "What the score can know about a borrower",
        "Feature engineering",
        "src/feature_engineering.py and src/preprocessing.py",
    )
    table(
        s,
        0.75,
        1.85,
        11.8,
        3.64,
        ["Input", "Calculation"],
        [
            ["FICO midpoint", "Average of the two origination FICO bounds"],
            ["Loan burden", "Requested principal divided by positive annual income"],
            [
                "Credit history",
                "Months from earliest credit line to issue month, expressed in years",
            ],
            [
                "Credit profile",
                "Open-to-total account ratio, delinquency and bankruptcy indicators",
            ],
        ],
        [0.34, 0.66],
    )
    foot(
        s,
        "Zero denominators become missing. Training and inference share the complete feature pipeline.",
    )
    s = slide(
        "Five ways to estimate default risk",
        "Model development",
        "metrics/model_comparison.csv and metrics/tuning.csv",
    )
    sp = meta["split"]
    narrative(
        s,
        "The simplest model gives everyone the same risk.",
        "Four models also use borrower details. We trained them on older loans, adjusted their probabilities on later loans, then compared them on a separate group.",
    )
    foot(
        s,
        f"Train {sp['train']['n']:,}   /   Calibrate {sp['calibration']['n']:,}   /   Validate {sp['validation']['n']:,}   /   Test {sp['test']['n']:,}",
    )
    s = slide(
        f"Why select {meta['model'].lower()}?",
        "Model comparison",
        "metrics/model_comparison.csv",
    )
    mc = csv("model_comparison")
    table(
        s,
        0.75,
        1.82,
        11.8,
        3.79,
        ["Model", "Defaults caught", "False alarms", "Missed defaults", "Assumed cost"],
        [
            [
                r.model,
                f"{r.tp:,}",
                f"{r.fp:,}",
                f"{r.fn:,}",
                f"{r.cost:,}",
            ]
            for r in mc.itertuples()
        ],
        [0.35, 0.17, 0.15, 0.16, 0.17],
    )
    foot(
        s,
        f"The selected model kept validation ranking, probability error and assumed cost within preset tolerances. The rule favors a simpler model when results are close.",
    )
    s = slide(
        "How many defaults did the model catch?",
        "Test performance",
        "metrics/curves.json and metrics/test_metrics.json",
    )
    roc = read(MET / "curves.json")["test"]["roc"]
    idx = np.linspace(0, len(roc["x"]) - 1, min(101, len(roc["x"]))).astype(int)
    xy = XyChartData()
    series = xy.add_series("Test ROC")
    for i in idx:
        series.add_data_point(roc["x"][i], roc["y"][i])
    chart = s.shapes.add_chart(
        XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS,
        Inches(0.7),
        Inches(1.88),
        Inches(6.1),
        Inches(3.78),
        xy,
    ).chart
    for ax, lab in [
        (chart.category_axis, "False positive rate"),
        (chart.value_axis, "True positive rate"),
    ]:
        ax.minimum_scale = 0
        ax.maximum_scale = 1
        ax.has_title = True
        ax.axis_title.text_frame.text = lab
    chart.has_legend = False
    table(
        s,
        7.12,
        2.1,
        5.41,
        2.46,
        ["Outcome", "Unflagged", "Flagged"],
        [
            ["Paid", f"{t['tn']:,}", f"{t['fp']:,}"],
            ["Default", f"{t['fn']:,}", f"{t['tp']:,}"],
        ],
        [0.38, 0.31, 0.31],
    )
    foot(
        s,
        f"Of {t['events']:,} defaults, {t['tp']:,} were flagged ({t['recall']:.1%}). Of all flagged loans, {t['precision']:.1%} actually charged off.",
    )
    s = slide(
        f"Why flag a loan at a {t['threshold']:.0%} estimated chance?",
        "Threshold policy",
        "metrics/threshold_grid.csv and metrics/policies.csv",
    )
    th = csv("threshold_grid")
    sub = th.iloc[::4]
    graph(
        s,
        0.75,
        1.84,
        7.85,
        3.98,
        [f"{x:.2f}" for x in sub.threshold],
        {"Scenario cost": sub.cost},
        XL_CHART_TYPE.LINE,
    )
    pol = csv("policies").set_index("policy")
    text(
        s,
        8.85,
        2.01,
        3.6,
        4.04,
        f"Validation cost was {int(pol.loc['cost', 'cost']):,} units at {t['threshold']:.2f}, compared with {int(pol.loc['default', 'cost']):,} at 0.50. A missed default carries {CFG['false_negative_cost']} units and a false alarm {CFG['false_positive_cost']}.",
        20,
    )
    foot(
        s,
        "These assumed costs illustrate a tradeoff. Actual financial savings require measured economics.",
    )
    s = slide(
        "Why did this applicant receive this estimate?",
        "Interpretation",
        "src/risk_scoring.py and metrics/logistic_coefficients.csv",
    )
    narrative(
        s,
        "One change at a time",
        "For example, the dashboard can replace the requested loan amount with the typical amount in the training data. It keeps the other details fixed and shows how much the estimate changes.",
    )
    foot(
        s,
        "Several inputs can describe the same risk, so their individual changes can overlap.",
    )
    s = slide(
        "How to explore the dashboard",
        "Dashboard",
        "dashboard/app.py and screenshots/executive_overview.png",
    )
    shot = ROOT / "screenshots/executive_overview.png"
    if shot.is_file():
        with Image.open(shot) as pic:
            ratio = pic.width / pic.height
        height = min(4.75, 8.15 / ratio)
        s.shapes.add_picture(
            str(shot), Inches(0.76), Inches(1.7), height=Inches(height)
        )
        text(
            s,
            8.52,
            2.12,
            3.94,
            3.64,
            "Start with the outcomes bar. Filter by year or loan purpose to compare groups. Then open the predictor and change the loan amount on an example profile.",
            20,
        )
    else:
        narrative(
            s,
            "Eight local views",
            "Portfolio filters and held-out metrics share the workspace with individual scoring, batch uploads, explanations and downloadable reports.",
        )
    s = slide(
        "How much work would the flags create?",
        "Business implications",
        "metrics/test_metrics.json and model_card.md",
    )
    narrative(
        s,
        f"{(t['tp'] + t['fp']) / t['n']:.1%} sent to enhanced review",
        f"Reviewers would receive {t['tp'] + t['fp']:,} flags across {t['n']:,} loans. Of those flags, {t['fp']:,} were on loans that borrowers ultimately repaid. The rule also missed {t['fn']:,} defaults.",
    )
    foot(
        s,
        "Excluding protected attributes cannot establish fairness. Real lending decisions require qualified oversight.",
    )
    s = slide(
        "What needs checking before real-world use",
        "Conclusion",
        "model_card.md and executive_summary.md",
    )
    table(
        s,
        0.75,
        1.88,
        11.8,
        3.74,
        ["Open question", "Next evidence"],
        [
            [
                "Does it work on recent loans?",
                "Test on recent loans with enough time for repayment, using only what was known when each decision was made.",
            ],
            [
                "Will enhanced review help?",
                "Measure actual intervention cost, recoveries, workload and borrower impact.",
            ],
            [
                "Who bears the errors?",
                "Check who gets flagged unnecessarily and whose defaults are missed. Use groups large enough for a reliable comparison.",
            ],
        ],
        [0.41, 0.59],
    )
    foot(s, "Current use: educational analysis and human review demonstrations.")
    # Start with the portfolio and review decision, then provide methods and implementation.
    order = [1, 2, 6, 9, 10, 11, 12, 3, 4, 13, 14, 15, 16, 19, 17, 18, 8, 7, 5, 20]
    speaker = [
        "Introduce the question: if a team has limited review time, which historical loans would the model have flagged?",
        "Read the two outcome counts aloud. A charge-off is the outcome used throughout the study.",
        "The final group includes loans old enough to have completed either loan term. Rejected applicants have no observed repayments.",
        "Read from the lowest score band to the highest. Each bar has its own denominator.",
        "The experiment breaks the link between a borrower detail and the original loan, then measures how much ranking deteriorates.",
        "Explain odds using a simple example: one default and four repayments give default odds of one to four. An odds change differs from a change in percentage points.",
        "Only information available near application time enters the primary score. Pricing and later payments would give the model information the reviewer did not yet have.",
        "Catching more defaults and keeping the review queue small are two different goals.",
        "The final test period was set aside until both the model and cutoff were chosen.",
        "The constant prediction is the benchmark. More complex candidates must earn their extra complexity on later loans.",
        "Each row uses its own validation cutoff. The selection also checks average precision, ROC-AUC and probability calibration.",
        f"Start at the bottom row of the table. On the curve, higher means more defaults caught and farther right means more repaying borrowers flagged. The test ROC-AUC was {t['roc_auc']:.3f} and average precision was {t['average_precision']:.3f}.",
        "Cost units are assumptions for comparing review policies. They do not measure actual dollar savings.",
        "A flag is a request for review. Both unnecessary flags and missed defaults matter.",
        "Changing one input illustrates how the fitted model behaves. Changing it in real life need not produce the same effect.",
        "Demonstrate the filters, then open a fictional applicant profile. The same saved model scores individual and batch inputs.",
        "Missing-value rules are fitted on training loans only. Active loans do not count as successful repayments.",
        "Every dashboard total starts with the same eligible loans. This makes filters and breakdowns easier to reconcile.",
        "The full project runs locally. The notebooks, queries and reports allow a reviewer to repeat the analysis.",
        "Close by distinguishing the historical evidence from the work needed before a current lending pilot.",
    ]
    ids = p.slides._sldIdLst
    original = list(ids)
    for i in original:
        ids.remove(i)
    for number, old in enumerate(order, 1):
        ids.append(original[old - 1])
        pg = p.slides[number - 1]
        for shape in pg.shapes:
            if (
                shape.has_text_frame
                and shape.left > Inches(12)
                and shape.top > Inches(6.8)
            ):
                shape.text_frame.paragraphs[0].runs[0].text = str(number)
        notes = pg.notes_slide.notes_text_frame
        notes.text = speaker[number - 1] + "\n\n" + notes.text
    p.save(REPORT / "Loan_Default_Risk_Prediction.pptx")
