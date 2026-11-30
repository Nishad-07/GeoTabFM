"""Builds report/GeoTabFM_Report.pdf from the result tables and figures.

    python report/build_report.py
"""
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_colab_smoke"
TAB, FIG = RES / "tables", RES / "figures"
LOCAL_FIG = ROOT / "results" / "figures"
REPO = "https://github.com/Nishad-07/GeoTabFM"

# ------------------------------------------------------------------------------------------------- theme
NAVY = colors.HexColor("#0B2545")
TEAL = colors.HexColor("#13807A")
TEAL_LIGHT = colors.HexColor("#E6F2F1")
GREY = colors.HexColor("#5B6770")
GREY_LIGHT = colors.HexColor("#F3F5F7")
RULE = colors.HexColor("#C9D1D9")
AMBER_LIGHT = colors.HexColor("#FFF6E5")
AMBER = colors.HexColor("#C77700")
PAGE_W, PAGE_H = A4
M = 1.9 * cm
TEXT_W = PAGE_W - 2 * M

ss = getSampleStyleSheet()
BASE = "Helvetica"
H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY, spaceBefore=8, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=TEAL, spaceBefore=8, spaceAfter=4, keepWithNext=1)
H3 = ParagraphStyle("H3", fontName="Helvetica-Bold", fontSize=10.2, leading=13, textColor=NAVY, spaceBefore=6, spaceAfter=3)
B = ParagraphStyle("B", fontName=BASE, fontSize=9.2, leading=12.4, alignment=TA_JUSTIFY, spaceAfter=4, textColor=colors.HexColor("#1D232A"))
BL = ParagraphStyle("BL", parent=B, leftIndent=14, bulletIndent=3, spaceAfter=3)
CAP = ParagraphStyle("CAP", fontName="Helvetica-Oblique", fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=GREY,
                     spaceBefore=3, spaceAfter=7)
CELL = ParagraphStyle("CELL", fontName=BASE, fontSize=8.1, leading=9.8, alignment=TA_LEFT)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
CODE = ParagraphStyle("CODE", fontName="Courier", fontSize=7.3, leading=8.7, textColor=colors.HexColor("#1D232A"))
SMALL = ParagraphStyle("SMALL", parent=B, fontSize=8.8, leading=12, alignment=TA_LEFT)

fig_no = [0]
tab_no = [0]


# ------------------------------------------------------------------------------------------------- helpers
def P(t, s=B):
    return Paragraph(t, s)


def bullets(items, style=BL):
    return [Paragraph(i, style, bulletText="▪") for i in items]


def section(num, title):
    p = Paragraph(f"{num}&nbsp;&nbsp;{title}", H1)
    p._toc = (0, f"{num}  {title}")
    bar = Table([[""]], colWidths=[TEXT_W], rowHeights=[2.2])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL), ("LINEBELOW", (0, 0), (-1, -1), 0, TEAL)]))
    return [CondPageBreak(3.5 * cm), p, bar, Spacer(1, 6)]


def sub(num, title):
    p = Paragraph(f"{num}&nbsp;&nbsp;{title}", H2)
    p._toc = (1, f"{num}  {title}")
    return p


def cell(v, header=False):
    if isinstance(v, (Paragraph, Image, Drawing)):
        return v
    return Paragraph(str(v), CELLB if header else CELL)


def table(rows, widths, caption=None, highlight_rows=(), align_right_from=1):
    data = [[cell(c, i == 0) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY),
          ("LINEBELOW", (0, 0), (-1, 0), 1.2, TEAL),
          ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
    for i in range(1, len(rows)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), GREY_LIGHT))
    for i in highlight_rows:
        st.append(("BACKGROUND", (0, i), (-1, i), TEAL_LIGHT))
    t.setStyle(TableStyle(st))
    out = [t]
    if caption:
        tab_no[0] += 1
        out.append(P(f"<b>Table {tab_no[0]}.</b> {caption}", CAP))
    return KeepTogether(out) if len(rows) <= 9 else out    # long tables may split across pages


def fig(path, width_cm, caption):
    path = Path(path)
    if not path.exists():
        return []
    img = Image(str(path))
    r = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * r
    fig_no[0] += 1
    return [KeepTogether([img, P(f"<b>Figure {fig_no[0]}.</b> {caption}", CAP)])]


def figs_side(items, caption, total_w=None):
    """Figures side by side with one caption."""
    cells = []
    total_w = total_w or TEXT_W
    w = total_w / len(items) - 0.3 * cm
    for path in items:
        img = Image(str(path))
        r = img.imageHeight / img.imageWidth
        img.drawWidth, img.drawHeight = w, w * r
        cells.append(img)
    t = Table([cells], colWidths=[total_w / len(items)] * len(items))
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    fig_no[0] += 1
    return [KeepTogether([t, P(f"<b>Figure {fig_no[0]}.</b> {caption}", CAP)])]


def callout(title, text, kind="info"):
    bg, edge = (TEAL_LIGHT, TEAL) if kind == "info" else (AMBER_LIGHT, AMBER)
    t = Table([[Paragraph(f"<font color='#{edge.hexval()[2:]}'><b>{title}</b></font><br/>{text}",
                          ParagraphStyle("co", parent=B, fontSize=9.4, leading=13, spaceAfter=0))]],
              colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3.5, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return KeepTogether([Spacer(1, 3), t, Spacer(1, 8)])


def code(text, caption=None):
    pre = Preformatted(text.strip("\n"), CODE)
    t = Table([[pre]], colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), GREY_LIGHT), ("BOX", (0, 0), (-1, -1), 0.5, RULE),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, NAVY),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    out = [t]
    if caption:
        out.append(P(caption, CAP))
    else:
        out.append(Spacer(1, 8))
    return KeepTogether(out)


def f3(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


# ------------------------------------------------------------------------------------------------- diagram
def pipeline_diagram():
    w, h = TEXT_W, 4.9 * cm
    d = Drawing(w, h)
    stages = [("Data", "load + harmonise\n7 yearly sheets"), ("Clean", "audited steps\n+ features"),
              ("Splits", "S1 S2 S3\nS4 S5"), ("Models", "baselines\nTFMs, A1-A5"), ("Runner", "cache + log\nevery run"),
              ("Report", "tables, stats\nfigures, maps")]
    n = len(stages)
    bw, bh, gap = (w - (n - 1) * 0.55 * cm) / n, 2.1 * cm, 0.55 * cm
    y = h - bh - 0.5 * cm
    for i, (t, s) in enumerate(stages):
        x = i * (bw + gap)
        fill = NAVY if i in (0, 5) else TEAL
        d.add(Rect(x, y, bw, bh, rx=6, ry=6, fillColor=fill, strokeColor=None))
        d.add(String(x + bw / 2, y + bh - 0.6 * cm, t, fontName="Helvetica-Bold", fontSize=10.5,
                     fillColor=colors.white, textAnchor="middle"))
        for j, line in enumerate(s.split("\n")):
            d.add(String(x + bw / 2, y + bh - 1.15 * cm - j * 0.38 * cm, line, fontName=BASE, fontSize=7.6,
                         fillColor=colors.white, textAnchor="middle"))
        if i < n - 1:
            ax = x + bw + 0.07 * cm
            ay = y + bh / 2
            d.add(Line(ax, ay, ax + gap - 0.2 * cm, ay, strokeColor=GREY, strokeWidth=1.4))
            d.add(Polygon([ax + gap - 0.14 * cm, ay, ax + gap - 0.32 * cm, ay + 0.1 * cm, ax + gap - 0.32 * cm, ay - 0.1 * cm],
                          fillColor=GREY, strokeColor=None))
    # bottom band: configuration + artefacts
    by = 0.1 * cm
    bands = [("configs/project.yaml  -  features, thresholds, profiles (smoke / quick / full), model lists", NAVY),
             ("results/runs/*.json  +  results/preds/*.parquet  -  one cached record per (model, task, split, fold)", TEAL)]
    for k, (txt, col) in enumerate(bands):
        yy = by + (1 - k) * 1.05 * cm
        d.add(Rect(0, yy, w, 0.8 * cm, rx=4, ry=4, fillColor=colors.white, strokeColor=col, strokeWidth=1))
        d.add(String(w / 2, yy + 0.27 * cm, txt, fontName="Courier", fontSize=7.8, fillColor=col, textAnchor="middle"))
    return d


def splits_diagram():
    w, h = TEXT_W, 4.3 * cm
    d = Drawing(w, h)
    rows = [("S1 random, grouped by well", [0.2] * 5, "within-basin interpolation (optimistic)"),
            ("S2 spatial blocks", None, "new areas; block = variogram range"),
            ("S3 temporal", "time", "train 2016-2022, test 2023"),
            ("S4 transfer", "transfer", "other basins (+k wells) -> target basin")]
    lw = 4.6 * cm
    barw = 6.4 * cm
    for i, (name, kind, note) in enumerate(rows):
        y = h - (i + 1) * 0.98 * cm
        d.add(String(0, y + 0.18 * cm, name, fontName="Helvetica-Bold", fontSize=8.5, fillColor=NAVY))
        x0 = lw
        if name.startswith("S1"):
            import random
            rnd = random.Random(3)
            for k in range(28):
                col = TEAL if rnd.random() < 0.2 else colors.HexColor("#B7C4CF")
                d.add(Rect(x0 + k * barw / 28, y, barw / 28 - 1, 0.55 * cm, fillColor=col, strokeColor=None))
        elif name.startswith("S2"):
            for k in range(7):
                col = TEAL if k == 2 else colors.HexColor("#B7C4CF")
                d.add(Rect(x0 + k * barw / 7, y, barw / 7 - 2, 0.55 * cm, fillColor=col, strokeColor=None))
        elif name.startswith("S3"):
            for k in range(7):
                col = TEAL if k == 6 else colors.HexColor("#B7C4CF")
                d.add(Rect(x0 + k * barw / 7, y, barw / 7 - 2, 0.55 * cm, fillColor=col, strokeColor=None))
                d.add(String(x0 + k * barw / 7 + barw / 14, y + 0.17 * cm,
                             ["16", "18", "19", "20", "21", "22", "23"][k], fontName=BASE, fontSize=6.5,
                             fillColor=colors.white, textAnchor="middle"))
        else:
            d.add(Rect(x0, y, barw * 0.66, 0.55 * cm, fillColor=colors.HexColor("#B7C4CF"), strokeColor=None))
            d.add(String(x0 + barw * 0.33, y + 0.17 * cm, "other basins", fontName=BASE, fontSize=7, fillColor=NAVY,
                         textAnchor="middle"))
            d.add(Rect(x0 + barw * 0.68, y, barw * 0.32, 0.55 * cm, fillColor=TEAL, strokeColor=None))
            d.add(String(x0 + barw * 0.84, y + 0.17 * cm, "target", fontName=BASE, fontSize=7, fillColor=colors.white,
                         textAnchor="middle"))
        d.add(String(lw + barw + 0.4 * cm, y + 0.18 * cm, note, fontName=BASE, fontSize=8, fillColor=GREY))
    d.add(Rect(lw, 0.05 * cm, 0.35 * cm, 0.3 * cm, fillColor=TEAL, strokeColor=None))
    d.add(String(lw + 0.5 * cm, 0.1 * cm, "test", fontName=BASE, fontSize=7.5, fillColor=GREY))
    d.add(Rect(lw + 1.6 * cm, 0.05 * cm, 0.35 * cm, 0.3 * cm, fillColor=colors.HexColor("#B7C4CF"), strokeColor=None))
    d.add(String(lw + 2.1 * cm, 0.1 * cm, "train", fontName=BASE, fontSize=7.5, fillColor=GREY))
    return d


# ------------------------------------------------------------------------------------------------- document
class Doc(BaseDocTemplate):
    def __init__(self, fn, **kw):
        super().__init__(fn, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=2.3 * cm, bottomMargin=2 * cm, **kw)
        frame = Frame(M, 2 * cm, TEXT_W, PAGE_H - 4.3 * cm, id="body", leftPadding=0, rightPadding=0)
        cover = Frame(0, 0, PAGE_W, PAGE_H, id="cover", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate("cover", [cover], onPage=draw_cover),
                               PageTemplate("body", [frame], onPageEnd=draw_body)])
        self.current_section = ""
        self.page_section = ""

    def handle_documentBegin(self):
        self.current_section = ""
        self.page_section = ""
        super().handle_documentBegin()

    def handle_pageBegin(self):
        self.page_section = self.current_section
        super().handle_pageBegin()

    def afterFlowable(self, f):
        if hasattr(f, "_toc"):
            level, text = f._toc
            self.notify("TOCEntry", (level, text, self.page))
            if level == 0:
                self.current_section = text
                if not self.page_section:
                    self.page_section = text


def draw_cover(c, doc):
    c.saveState()
    c.setFillColor(NAVY)
    c.rect(0, PAGE_H * 0.42, PAGE_W, PAGE_H * 0.58, stroke=0, fill=1)
    c.setFillColor(TEAL)
    c.rect(0, PAGE_H * 0.42 - 0.35 * cm, PAGE_W, 0.35 * cm, stroke=0, fill=1)
    # decorative dots: a stylised well network
    import random
    rnd = random.Random(7)
    for _ in range(140):
        x, y = rnd.uniform(0, PAGE_W), rnd.uniform(PAGE_H * 0.44, PAGE_H)
        c.setFillColor(colors.Color(0.07 + 0.3 * rnd.random(), 0.5 + 0.3 * rnd.random(), 0.48, alpha=0.18))
        r = rnd.uniform(1.2, 4.2)
        c.circle(x, y, r, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#9FD3CF"))
    c.setFont("Helvetica-Bold", 10)
    c.drawString(M, PAGE_H - 2.6 * cm, "ADVANCED LEARNING PARADIGMS FOR AI  ·  PROJECT REPORT")
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 44)
    c.drawString(M, PAGE_H - 6.4 * cm, "GeoTabFM")
    c.setFont("Helvetica", 17)
    c.drawString(M, PAGE_H - 7.7 * cm, "Tabular foundation models for predicting")
    c.drawString(M, PAGE_H - 8.5 * cm, "groundwater salinity across Indian river basins")
    c.setFillColor(colors.HexColor("#C9E4E2"))
    c.setFont("Helvetica", 10.5)
    c.drawString(M, PAGE_H - 10.0 * cm, "TabPFN  ·  TabICL  ·  TabFM   versus   LightGBM  ·  XGBoost  ·  CatBoost  ·  RF")
    c.drawString(M, PAGE_H - 10.6 * cm, "Spatial-block, temporal and cross-basin validation on 82,256 well-years (2016–2023)")
    # team block
    y0 = PAGE_H * 0.42 - 2.0 * cm
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(M, y0, "TEAM")
    team = [("Nishad Gaikwad", "23MA10038"), ("Rohan Anvekar", "23MA10052"), ("Manmath Mishra", "23EC10043"),
            ("Nitin Tiwari", "23AG36022")]
    for i, (n, r) in enumerate(team):
        x = M + (i % 2) * 8.4 * cm
        y = y0 - 1.0 * cm - (i // 2) * 1.25 * cm
        c.setFillColor(TEAL)
        c.rect(x, y - 0.15 * cm, 0.12 * cm, 0.9 * cm, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#1D232A"))
        c.setFont("Helvetica-Bold", 12)
        c.drawString(x + 0.4 * cm, y + 0.32 * cm, n)
        c.setFillColor(GREY)
        c.setFont("Helvetica", 9.5)
        c.drawString(x + 0.4 * cm, y - 0.08 * cm, f"Roll no. {r}")
    y1 = y0 - 4.4 * cm
    c.setStrokeColor(RULE)
    c.line(M, y1, PAGE_W - M, y1)
    c.setFont("Helvetica-Bold", 9.5)
    c.setFillColor(NAVY)
    c.drawString(M, y1 - 0.7 * cm, "Code and data")
    c.drawString(M + 8.4 * cm, y1 - 0.7 * cm, "Submitted")
    c.setFont("Helvetica", 9.5)
    c.setFillColor(TEAL)
    c.drawString(M, y1 - 1.2 * cm, REPO)
    c.linkURL(REPO, (M, y1 - 1.35 * cm, M + 7.5 * cm, y1 - 0.95 * cm))
    c.setFillColor(colors.HexColor("#1D232A"))
    c.drawString(M + 8.4 * cm, y1 - 1.2 * cm, "30 November 2026")
    c.setFillColor(GREY)
    c.setFont("Helvetica", 8)
    c.drawString(M, 1.5 * cm, "Results reported here are from the GPU run on the Narmada basin; every number is regenerated by the code in the repository.")
    c.restoreState()


def draw_body(c, doc):
    c.saveState()
    c.setStrokeColor(TEAL)
    c.setLineWidth(1.2)
    c.line(M, PAGE_H - 1.55 * cm, PAGE_W - M, PAGE_H - 1.55 * cm)
    c.setFont("Helvetica-Bold", 8.5)
    c.setFillColor(NAVY)
    c.drawString(M, PAGE_H - 1.35 * cm, "GeoTabFM")
    c.setFont("Helvetica", 8.5)
    c.setFillColor(GREY)
    c.drawString(M + 1.7 * cm, PAGE_H - 1.35 * cm, "Project report  ·  Advanced Learning Paradigms for AI")
    if doc.page_section:
        c.drawRightString(PAGE_W - M, PAGE_H - 1.35 * cm, doc.page_section)
    c.setStrokeColor(RULE)
    c.setLineWidth(0.5)
    c.line(M, 1.45 * cm, PAGE_W - M, 1.45 * cm)
    c.setFont("Helvetica", 8.5)
    c.drawString(M, 1.0 * cm, "Gaikwad · Anvekar · Mishra · Tiwari")
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 9)
    c.drawRightString(PAGE_W - M, 1.0 * cm, f"{doc.page}")
    c.restoreState()


# ------------------------------------------------------------------------------------------------- content
def results_tables():
    t1 = pd.read_csv(TAB / "main_T1_narmada.csv")
    t2 = pd.read_csv(TAB / "main_T2_narmada.csv")
    order = ["mean", "ridge", "idw", "knn_geo", "rf", "lgbm_default", "lgbm", "xgb", "catboost", "tabicl", "tabpfn",
             "tabfm", "tabfm_ens"]
    names = {"mean": "Mean", "ridge": "Ridge", "idw": "IDW", "knn_geo": "Geo-kNN", "rf": "Random forest",
             "lgbm_default": "LightGBM (default)", "lgbm": "LightGBM (tuned)", "xgb": "XGBoost", "catboost": "CatBoost",
             "tabicl": "TabICL", "tabpfn": "TabPFN", "tabfm": "TabFM", "tabfm_ens": "TabFM-ensemble"}

    def best(df, split, col, low=True):
        v = df[df.split == split].set_index("model")[col].astype(float)
        return v.idxmin() if low else v.idxmax()

    rows1 = [["Model", "S1 RMSE", "S1 R²", "S2 RMSE", "S2 R²", "S3 RMSE", "S3 R²", "S2 MAE (µS/cm)"]]
    for m in order:
        g = t1[t1.model == m].set_index("split")
        r = [names[m]]
        for s in ("S1", "S2", "S3"):
            v = f3(g.loc[s, "rmse"])
            r += [f"<b>{v}</b>" if m == best(t1, s, "rmse") else v, f3(g.loc[s, "r2"])]
        r.append(f3(g.loc["S2", "mae_uS"], 0))
        rows1.append(r)
    rows2 = [["Model", "S1 ROC", "S1 PR", "S2 ROC", "S2 PR", "S3 ROC", "S3 PR", "S3 Brier"]]
    for m in order:
        g = t2[t2.model == m].set_index("split")
        r = [names[m]]
        for s in ("S1", "S2", "S3"):
            for col in ("roc_auc", "pr_auc"):
                v = f3(g.loc[s, col])
                r.append(f"<b>{v}</b>" if m == best(t2, s, col, low=False) else v)
        r.append(f3(g.loc["S3", "brier"]))
        rows2.append(r)
    fm_rows = [i + 1 for i, m in enumerate(order) if m in ("tabicl", "tabpfn", "tabfm", "tabfm_ens")]
    return rows1, rows2, fm_rows


def build():
    out = ROOT / "report" / "GeoTabFM_Report.pdf"
    doc = Doc(str(out), title="GeoTabFM - project report", author="Gaikwad, Anvekar, Mishra, Tiwari")
    s = [NextPageTemplate("body"), PageBreak()]

    # ---------------------------------------------------------------- contents + abstract
    toc = TableOfContents()
    toc.tableStyle = TableStyle([("TOPPADDING", (0, 0), (-1, -1), 0.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)])
    toc.levelStyles = [ParagraphStyle("t0", fontName="Helvetica-Bold", fontSize=9.8, leading=15, textColor=NAVY,
                                      leftIndent=0, firstLineIndent=0),
                       ParagraphStyle("t1", fontName=BASE, fontSize=8.6, leading=11, textColor=GREY, leftIndent=18,
                                      firstLineIndent=0)]
    s += [P("Contents", H1), Table([[""]], colWidths=[TEXT_W], rowHeights=[2.2],
                                   style=[("BACKGROUND", (0, 0), (-1, -1), TEAL)]), Spacer(1, 8), toc, PageBreak()]

    s += [P("Abstract", H1), Table([[""]], colWidths=[TEXT_W], rowHeights=[2.2],
                                   style=[("BACKGROUND", (0, 0), (-1, -1), TEAL)]), Spacer(1, 8),
          P("Groundwater electrical conductivity (EC) is the standard field proxy for salinity and decides whether a "
            "well is fit for drinking or irrigation. Many Indian river basins, however, have only a few hundred measured "
            "wells per year, which makes data-hungry models fragile exactly where predictions are most needed. This project "
            "asks whether <i>tabular foundation models</i> (TFMs) — transformers pre-trained once on millions of synthetic "
            "tables that then predict a new table by in-context learning, without any training — can beat the "
            "gradient-boosted trees that dominate environmental machine learning today."),
          P("We built <b>GeoTabFM</b>, a reproducible Python pipeline that cleans and audits a national dataset of "
            "<b>82,256 well-year records from 35,396 wells in 20 basins (2016–2023)</b>, defines three tasks (EC "
            "regression, high-salinity classification and an exploratory task), and evaluates TabPFN, TabICL and TabFM "
            "against eight baselines under five leakage-safe validation schemes: grouped-random, spatial-block, temporal, "
            "cross-basin transfer and sample-efficiency curves. On top of the zero-shot models we test an adaptation "
            "ladder (retrieval, cross-basin augmentation, fine-tuning, stacking), and we evaluate prediction-interval "
            "calibration, salinity-risk maps and feature importance."),
          P("On the Narmada basin the foundation models obtain the best average rank (TabPFN 1.67 versus 7.67 for tuned "
            "LightGBM). They lower spatial-block RMSE by about 4 %, zero-shot cross-basin transfer error by 13 % and the error "
            "with only 100 training wells by 17 %, and their 90 % prediction intervals cover 89–90 % of unseen wells "
            "against 82–85 % for quantile GBMs. None of the adaptation strategies improved on zero-shot TabPFN. Because "
            "the GPU run used one fold per split, the results are directional; the repository implements the full "
            "multi-fold protocol with significance tests."),
          callout("Key findings at a glance",
                  "① Foundation models are at least as accurate as tuned boosting within a basin and clearly better when "
                  "data are scarce or must transfer from other basins. ② Their uncertainty estimates are close to "
                  "nominal, boosting intervals are over-confident. ③ Zero-shot in-context learning was not improved by "
                  "fine-tuning, retrieval or stacking at this data size. ④ Elevation is the dominant predictor of "
                  "salinity in Narmada.")]

    # ---------------------------------------------------------------- 1 introduction
    s += section("1", "Introduction and motivation")
    s += [P("India is the world's largest user of groundwater, and in large parts of the country the water is "
            "increasingly saline. High salinity damages crops and soils, makes water unpalatable, and is often a sign of "
            "deeper problems such as sea-water intrusion along the coast, evaporative concentration in arid regions, "
            "water-logging in canal commands, or geogenic salts in hard-rock aquifers. The Central Ground Water Board "
            "monitors water quality at tens of thousands of wells, but these are point measurements: planners need maps, "
            "i.e. predictions at places that were not sampled, together with an honest estimate of how wrong those "
            "predictions might be."),
          P("Two families of methods are commonly used for this task. Geostatistics (kriging, inverse-distance weighting) "
            "interpolates between nearby wells and ignores environmental drivers. Machine-learning regression on "
            "covariates — climate, terrain, soil, land use and groundwater depth — is more flexible, and gradient-"
            "boosted decision trees such as LightGBM, XGBoost and CatBoost are the de-facto standard. Boosting, however, "
            "learns only from the local data, needs hyper-parameter tuning, and is known to extrapolate poorly to regions "
            "whose covariates differ from the training set."),
          P("A new learning paradigm has recently appeared for tabular data. <b>Tabular foundation models</b> such as "
            "TabPFN (Hollmann et al., 2025), TabICL (Qu et al., 2025) and TabFM are transformers that are pre-trained once "
            "on millions of synthetically generated prediction problems. At use time the whole training table is passed "
            "as <i>context</i> and predictions for new rows come out of a single forward pass, exactly like in-context "
            "learning in large language models. No gradient step is taken on the user's data, no tuning is required, and "
            "the model outputs a full predictive distribution rather than a point estimate. Benchmarks show these models "
            "matching or beating tuned boosting on small and medium tables."),
          P("Groundwater salinity is an attractive and demanding test case for this paradigm. Basins are small data "
            "sets (a few hundred to a few thousand wells), the data are spatially and temporally correlated so that naive "
            "validation is misleading, there are strong distribution shifts between basins, and decision makers need "
            "calibrated uncertainty. If foundation models help anywhere in environmental mapping, they should help here; "
            "if they do not, it is equally useful to know why."),
          callout("Research question",
                  "Can pre-trained tabular foundation models predict groundwater salinity across Indian river basins better "
                  "than tuned gradient boosting — in particular when few wells are measured, and when a model must be "
                  "transferred from other basins — and are their uncertainty estimates trustworthy?")]

    # ---------------------------------------------------------------- 2 objectives
    s += section("2", "Objectives")
    s += [P("The project was organised around four objectives, each with a concrete, testable outcome."),
          table([["#", "Objective", "What we measure", "Experiment"],
                 ["O1", "<b>Benchmark</b> TabPFN, TabICL and TabFM against mean, ridge, IDW, geographic kNN, random "
                        "forest, LightGBM (default and tuned), XGBoost and CatBoost.",
                  "RMSE, R², MAE, Spearman; ROC-AUC, PR-AUC, Brier; average rank, Wilcoxon tests",
                  "S1, S2, S3 splits; tasks T1, T2, T3"],
                 ["O2", "<b>Transfer</b>: predict a basin from other basins with zero or a few local wells, and measure "
                        "sample efficiency.", "RMSE and R² versus k target wells and training-set size",
                  "S4 transfer, S5 learning curves"],
                 ["O3", "<b>Adapt</b>: test whether retrieval, cross-basin augmentation, feature choices, fine-tuning or "
                        "stacking add value over zero-shot in-context learning.", "ΔRMSE against the zero-shot model (A0)",
                  "Adaptation ladder A1–A5"],
                 ["O4", "<b>Trust and explain</b>: calibrated intervals, salinity-risk maps, residual diagnostics and "
                        "feature importance.", "80/90 % coverage, interval width, pinball loss, reliability, SHAP and "
                        "permutation importance", "S2/S3 predictions"]],
                [1.0 * cm, 6.6 * cm, 5.4 * cm, 3.8 * cm], "Project objectives and how each was evaluated."),
          P("Beyond the scientific questions, an engineering objective was to make every number in this report "
            "reproducible from the repository by a single command, with no silent failures: every cleaning step is "
            "counted, every run is cached and logged, and model-version fall-backs are recorded next to the results.")]

    # ---------------------------------------------------------------- 3 team
    s += section("3", "Team members and roles")
    s += [P("All four members took part in the weekly discussions, the design of the experiments and the presentation. "
            "The primary responsibilities were divided as follows."),
          table([["Member", "Roll no.", "Role", "Main contributions"],
                 ["<b>Nishad Gaikwad</b>", "23MA10038", "Project lead, modelling",
                  "Overall pipeline architecture and the cached, restartable experiment runner; integration of the foundation "
                  "models (TabPFN incl. version fall-back, TabICL, TabFM); adaptation ladder (retrieval, fine-tuning, "
                  "stacking); GPU runs on Colab; GitHub repository and code review."],
                 ["<b>Rohan Anvekar</b>", "23MA10052", "Data engineering",
                  "Harmonising the seven yearly sheets; the audited cleaning steps (sentinels, swapped coordinates, "
                  "duplicates, recomputed aridity, basin-label recovery); feature engineering; exploratory analysis and "
                  "basin cards used to choose proxy basins."],
                 ["<b>Manmath Mishra</b>", "23EC10043", "Validation and baselines",
                  "Leakage-safe split design (variogram-sized spatial blocks, temporal and transfer splits, learning "
                  "curves); classical baselines and LightGBM tuning with grouped inner CV; metrics and statistical tests "
                  "(Wilcoxon, Holm, Nemenyi); unit tests."],
                 ["<b>Nitin Tiwari</b>", "23AG36022", "Evaluation and interpretation",
                  "Uncertainty evaluation (interval coverage, calibration), salinity-risk and residual maps, area of "
                  "applicability, feature importance and its hydrogeological interpretation; writing of the report and "
                  "the presentation."]],
                [3.0 * cm, 2.0 * cm, 2.9 * cm, 8.9 * cm], "Team members, roles and contributions.")]

    # ---------------------------------------------------------------- 4 background
    s += section("4", "Background")
    s += [sub("4.1", "Groundwater salinity and EC"),
          P("Electrical conductivity measures how well water conducts electricity, which is proportional to the "
            "concentration of dissolved ions; as a rule of thumb, total dissolved solids (mg/L) ≈ 0.64 × EC "
            "(µS/cm). The Bureau of Indian Standards puts the acceptable limit of TDS for drinking water at 500 mg/L "
            "and the permissible limit, in the absence of an alternative source, at 2,000 mg/L. For irrigation, water "
            "above roughly 2,250 µS/cm is classed as high-salinity hazard. We therefore use <b>EC &gt; 2,000 "
            "µS/cm</b> as the threshold for a ‘high-salinity’ well. Salinity is driven by climate (aridity "
            "and evaporation), terrain (low-lying discharge zones), geology, distance to the sea, depth to the water table "
            "and human activity, which is why these appear as covariates."),
          sub("4.2", "Gradient-boosted trees"),
          P("Gradient boosting builds an additive ensemble of shallow decision trees, each fitted to the residuals of the "
            "previous ones. LightGBM (leaf-wise growth, histogram splits), XGBoost and CatBoost (ordered boosting) are "
            "strong, fast and handle missing values natively. Their weaknesses are relevant here: piece-wise constant "
            "predictions that cannot extrapolate, a dependence on tuning, and no built-in predictive uncertainty "
            "(intervals require separate quantile models)."),
          sub("4.3", "Tabular foundation models and in-context learning"),
          P("A prior-data fitted network (PFN) is trained to approximate Bayesian prediction: during pre-training it sees "
            "millions of small synthetic datasets drawn from a prior over data-generating processes (random structural "
            "causal models, trees, noise) and learns to predict held-out rows given the rest. At inference the real "
            "training set is the context; the transformer attends from each test row to the training rows and outputs a "
            "predictive distribution. Because the model has learned ‘how to learn’ from many problems, it acts as "
            "a strong prior and is especially effective with little data."),
          table([["Model", "Architecture idea", "Output", "Context limit (practical)"],
                 ["TabPFN v2", "Alternating attention over rows and features; trained on SCM-based synthetic priors",
                  "Binned predictive distribution (mean, quantiles)", "~10,000 rows, 500 features"],
                 ["TabICL v2", "Column-wise then row-wise embedding, followed by an ICL transformer; scales to larger tables",
                  "Mean and quantiles", "~100,000 rows"],
                 ["TabFM 1.0", "Large pre-trained tabular transformer with test-time ensembling (feature shuffles, "
                               "optional feature crosses, NNLS blending)", "Point prediction / class probabilities",
                  "GPU-bound (6.6 GB weights)"]],
                [2.2 * cm, 7.4 * cm, 4.2 * cm, 3.0 * cm], "The three foundation models compared in this project."),
          sub("4.4", "Spatial validation"),
          P("Wells close to each other have similar EC (spatial autocorrelation). If test wells have training neighbours "
            "a few hundred metres away, a random split mostly measures interpolation and overstates how well a model "
            "predicts new areas (Roberts et al., 2017). Spatial-block cross-validation holds out whole geographic blocks; "
            "a common rule is to make blocks at least as large as the range of the variogram, the distance beyond which "
            "observations are no longer correlated. Similarly, a temporal hold-out tests forecasting to a new year. The "
            "<i>area of applicability</i> framework (Meyer and Pebesma, 2021) quantifies how far a prediction location "
            "is from the training data in feature space through a dissimilarity index (DI).")]

    # ---------------------------------------------------------------- 5 model, data, setup
    s += section("5", "Model, datasets and setup")
    s += [sub("5.1", "Dataset"),
          P("The data is a national groundwater workbook with one sheet per year (2000–2023). Sheets 2000–2015 "
            "contain only covariates; <b>EC is available for 2016 and 2018–2023</b> (the 2017 sheet is empty), so these "
            "seven years form the modelling set. The column order, names and units differ between sheets (e.g. "
            "‘Elevation (m)’ vs ‘Elevation(m)’, extra unnamed label columns in 2020 and 2021), so all headers "
            "are mapped to canonical names before stacking."),
          table([["Quantity", "Value"],
                 ["Site-year records after cleaning", "82,256"], ["Unique wells", "35,396"],
                 ["Sampling years", "2016, 2018, 2019, 2020, 2021, 2022, 2023"], ["River basins", "20 (+36 rows ‘unknown’)"],
                 ["EC median / maximum", "800 / 47,670 µS/cm"], ["Records with EC > 2,000 / > 3,000 µS/cm", "13.2 % / 6.7 %"],
                 ["Covariates", "21 raw + 9 engineered"]], [8 * cm, 8.8 * cm], "Summary of the cleaned dataset."),
          P("EC is strongly right-skewed (Figure 1), so the regression target is <b>log1p(EC)</b>; all RMSE values in this "
            "report are therefore on the log scale (an RMSE of 0.45 corresponds to a typical multiplicative error of about "
            "±57 %).")]
    s += fig(LOCAL_FIG / "eda_ec_distribution.png", 12.5, "Distribution of EC (left) and of the modelling target log1p(EC) (right).")
    s += [table([["Group", "Features"],
                 ["Location", "latitude, longitude; rotated coordinates at 30°, 60°, 120°, 150° (engineered)"],
                 ["Terrain", "elevation (m); distance to shoreline (km)"],
                 ["Climate", "min / max temperature, annual rainfall, potential evapotranspiration, aridity index (recomputed)"],
                 ["Groundwater", "depth to water level in Jan, Apr, Aug, Nov (m below ground); mean depth and Apr–Nov "
                                 "fluctuation (engineered)"],
                 ["Soil and geology", "sand, silt, clay (%); soil-texture class; rock type"],
                 ["Human", "land use / land cover class; population density and its logarithm"],
                 ["Time", "year"]], [3.3 * cm, 13.5 * cm], "Covariates used by all models (T1, T2)."),
          sub("5.2", "Tasks"),
          table([["Task", "Target", "Type", "Metrics"],
                 ["T1", "log1p(EC)", "Regression", "RMSE, R², MAE (µS/cm), Spearman ρ, 80/90 % coverage, width, pinball"],
                 ["T2", "EC > 2,000 µS/cm", "Binary classification (imbalanced)", "ROC-AUC, PR-AUC, Brier, F1 at prevalence"],
                 ["T3", "Apr − Nov depth to water (m)", "Regression (exploratory)", "RMSE, R², MAE, Spearman; "
                                                                                       "groundwater-depth covariates removed"]],
                [1.2 * cm, 3.8 * cm, 4.2 * cm, 7.6 * cm], "Prediction tasks."),
          sub("5.3", "Study basins"),
          P("The final target basin was being confirmed with our supervisor during the project, so the pipeline is "
            "basin-agnostic and a basin is selected by a configuration key. We developed on two proxy basins with "
            "contrasting character: <b>Narmada</b> (2,102 rows, central India, mostly fresh water, 6.4 % of wells above "
            "2,000 µS/cm) and <b>Mahi</b> (4,500 rows, semi-arid Gujarat/Rajasthan, 37 % saline). The results in "
            "Section 8 are for Narmada."),
          sub("5.4", "Computational setup"),
          table([["Item", "Setting"],
                 ["GPU run", "Google Colab, NVIDIA Tesla T4 (15 GB), 2 vCPU, 12 GB RAM, Python 3.13"],
                 ["Key packages", "tabpfn 9.2, tabicl 2.2, tabfm 1.0.1, lightgbm 4.6, xgboost 3.4, catboost 1.2, "
                                  "scikit-learn 1.6, torch 2.11"],
                 ["Weights used", "TabPFN v2 (v3/v3.5 licence not accepted for our token, fall-back logged); TabICL "
                                  "regressor/classifier v2-20260212; TabFM 1.0.1"],
                 ["Profile", "smoke: Narmada, one fold per split, seed 0, 4 TFM estimators, 8 tuning trials for LightGBM"],
                 ["Local development", "Windows laptop, CPU-only PyTorch; TFMs run on CPU, TabFM skipped (needs CUDA)"]],
                [3.3 * cm, 13.5 * cm], "Hardware, software and run profile.")]

    # ---------------------------------------------------------------- 6 approach and system design
    s += section("6", "Approach and system design")
    s += [P("GeoTabFM is organised as an installable Python package plus thin command-line scripts. Data flows in one "
            "direction, from the raw workbook to a processed parquet file, through the split builders and models into a "
            "cache of run records, from which all tables and figures are generated (Figure 2)."),
          KeepTogether([pipeline_diagram(),
                        P(f"<b>Figure {fig_no[0] + 1}.</b> System design of the GeoTabFM pipeline.", CAP)])]
    fig_no[0] += 1
    s += [sub("6.1", "Repository structure"),
          code("""
GeoTabFM/
|-- configs/project.yaml        features, EC threshold, profiles (smoke/quick/full), models per group
|-- data/raw/                   national workbook (2000-2023 sheets)
|-- src/geotabfm/
|   |-- config.py               config + results paths ($GEOTABFM_RESULTS for Google Drive)
|   |-- data/load.py            read + harmonise the yearly sheets
|   |-- data/clean.py           audited cleaning steps, basin slugs, site ids, dedupe
|   |-- data/features.py        engineered features, task definitions T1/T2/T3
|   |-- spatial.py              projection, empirical variogram, range fit, dissimilarity index
|   |-- splits.py               S1..S5 split builders
|   |-- models/base.py          registry, Ctx, SkipModel
|   |-- models/baselines.py     mean, ridge, IDW, kNN, RF, LightGBM (+tuning), XGBoost, CatBoost
|   |-- models/tfm.py           TabPFN (version fall-back), TabICL, TabFM
|   |-- models/adapt.py         adaptation ladder A1-A5
|   |-- metrics.py  stats.py  interpret.py  runner.py
|-- scripts/                    check_env, build_data, eda, basin_card, run_experiment, make_report
|-- tests/                      unit tests (cleaning, splits, metrics, models)
|-- notebooks/                  Colab notebook used for the GPU run
|-- results_colab_smoke/        tables + figures of the GPU run      report/  this report
""", "Listing 1. Repository layout."),
          sub("6.2", "Data loading and cleaning"),
          P("<font face='Courier'>load.py</font> normalises every header (lower-case, alphanumerics only) and maps it to a "
            "canonical name; unknown columns are dropped and reported. <font face='Courier'>clean.py</font> then applies "
            "the steps of Table 8 per year, each through an <font face='Courier'>Auditor</font> that records rows before, "
            "rows after and rows affected. A well is identified by its coordinates rounded to two decimals (about 1 km), "
            "because the same well is reported with slightly different coordinates in different years; rows sharing a "
            "(well, year) are aggregated with the median EC."),
          table([["Step", "Rule", "Rows affected"],
                 ["Invalid EC", "non-numeric, missing or ≤ 0 → drop", "622 non-numeric in 2023; 17 others"],
                 ["Sentinels", "values ≤ −999 → missing", "18–75 rows per year"],
                 ["Swapped coordinates", "lat looks like a longitude and vice versa → swap", "7 (2022)"],
                 ["Outside India", "outside 6–37.5°N, 68–97.5°E → drop", "26"],
                 ["Zeros meaning missing", "sand = silt = clay = 0; rain, PET or AI = 0 → missing", "36"],
                 ["Shoreline distance", "> 1,600 km is impossible in India → missing", "0"],
                 ["Aridity index", "recomputed as rain / (365 × PET); 2023 median was 0.05 vs 0.69", "all rows"],
                 ["Duplicates", "same (well, year) → median EC", "2,310"],
                 ["Blank basin label", "from sub-basin name, else nearest labelled well ≤ 25 km", "293 (257 recovered)"]],
                [3.5 * cm, 9.0 * cm, 4.3 * cm], "Audited cleaning steps (full log in results/tables/data_audit.md)."),
          P("The aridity correction illustrates why the audit matters: the 2023 column was on a different scale (median "
            "0.05 against 0.65–0.90 in other years), which would have made ‘year’ and ‘aridity’ "
            "spuriously predictive in the temporal split. The recomputed index is consistent across years (median "
            "0.60–0.83)."),
          sub("6.3", "Feature engineering"),
          P("Rotated coordinates (x·cosθ + y·sinθ for θ = 30°, 60°, 120°, 150°) let "
            "axis-aligned trees split along oblique directions (Møller et al., 2020). The mean depth to water and the "
            "April–November fluctuation summarise the four seasonal depths, population density is log-transformed, "
            "and soil texture and rock classes are rounded to integers because they were stored as averaged floats.")]
    s += figs_side([LOCAL_FIG / "eda_ec_map.png", LOCAL_FIG / "eda_correlations.png"],
                   "Left: log1p(EC) at all wells, 2016–2023. Right: Spearman correlation of each feature with log EC.",
                   total_w=14 * cm)
    s += [sub("6.4", "Leakage-safe splits"),
          P("All split builders return <font face='Courier'>Fold(split, fold_id, train, test, meta)</font> objects so that "
            "every model sees identical data. Figure 4 sketches the five schemes."),
          KeepTogether([splits_diagram(), P(f"<b>Figure {fig_no[0] + 1}.</b> Validation schemes (teal = test).", CAP)])]
    fig_no[0] += 1
    s += [*bullets(["<b>S1</b>: 5-fold CV grouped by well, with the group order shuffled per seed.",
                    "<b>S2</b>: an exponential variogram is fitted to log EC; its practical range, clipped to 10–150 km, "
                    "sets the size of square blocks, which are assigned to 5 folds by GroupKFold. If a basin has fewer than "
                    "10 non-empty blocks, k-means clusters of coordinates are used instead.",
                    "<b>S3</b>: train on all years before 2023 and test on 2023; rolling origins 2020–2022 in the full "
                    "profile; a fold is skipped (and logged) if it has fewer than 30 test or 100 training rows.",
                    "<b>S4</b>: 3,000 rows sampled from all other basins, plus k ∈ {0, 25, 50, 100, 200} target wells; "
                    "test on the remaining target wells. Three variants: source only, source + target, target only.",
                    "<b>S5</b>: random subsets of n rows of the first S2 training fold, evaluated on its test fold."]),
          code("""
def spatial_blocks(df, target="log_ec"):
    xy = spatial.to_km(df["lat"], df["lon"])                    # equirectangular projection
    c, g, _ = spatial.empirical_variogram(xy, df[target].values)
    rng_km = spatial.fit_range_km(c, g)                          # exponential model, practical range
    block = float(np.clip(rng_km, cfg["block_km_min"], cfg["block_km_max"]))
    blocks = grid_id(xy, block)                                  # square blocks of that size
    if n_unique(blocks) < 2 * N_FOLDS:                           # small basin -> k-means fallback
        blocks = KMeans(n_clusters, random_state=0).fit_predict(xy)
    return blocks, dict(method=..., block_km=round(block), variogram_range_km=round(rng_km))
""", "Listing 2. Spatial-block construction (src/geotabfm/splits.py, simplified)."),
          sub("6.5", "Models"),
          P("Every model is a function registered under a name with the signature <font face='Courier'>fn(kind, Xtr, "
            "ytr, Xte, ctx) → dict(pred | proba, q05, q10, q50, q90, q95, info)</font>. The context object carries "
            "coordinates (for IDW and kNN), groups (for grouped tuning), the run profile, the seed and, for cross-basin "
            "rungs, the national table. This uniform interface lets the runner treat a geostatistical interpolator, a "
            "tuned GBM and a transformer identically."),
          table([["Model", "Configuration"],
                 ["Mean", "training mean / prevalence"],
                 ["Ridge / logistic", "median imputation, standardisation, RidgeCV over 13 α values"],
                 ["IDW / Geo-kNN", "12 neighbours, power 2 / 10 neighbours, uniform, in projected km"],
                 ["Random forest", "500 trees, min leaf 2, max_features 0.5 (balanced class weights for T2)"],
                 ["LightGBM (tuned)", "random search (8–20 trials) over trees, learning rate, leaves, min child "
                                      "samples, subsampling, L2; inner 3-fold CV grouped by well; quantile models for intervals"],
                 ["XGBoost / CatBoost", "500 trees, lr 0.05, depth 6 / 1,000 iterations, lr 0.05, depth 6; multi-quantile "
                                        "objectives for intervals"],
                 ["TabPFN", "4 estimators, v3.5 → v2 fall-back, one forward pass returns mean and 5 quantiles"],
                 ["TabICL", "4 estimators, v2 checkpoints, mean + quantiles"],
                 ["TabFM / TabFM-ens", "8 estimators / 32 estimators with feature crosses and NNLS blending (CUDA only)"]],
                [3.5 * cm, 13.3 * cm], "Model configurations."),
          code("""
def tabpfn_fit_predict(kind, Xtr, ytr, Xte, ctx, versions=("v3.5", "v2")):
    for v in versions:                       # newest weights first
        try:
            m = TabPFNRegressor.create_default_for_version(ModelVersion(v), n_estimators=4, device=device())
            m.fit(Xtr, ytr); break
        except Exception as e:
            if not is_licence_error(e): raise          # real errors are never swallowed
            _REJECTED.add(v)                           # remember, do not ask again in this process
    info["fallback"] = f"{versions[0]} licence/token rejected -> {v}"   # stored with every result
    o = m.predict(Xte, output_type="main", quantiles=[.05, .1, .5, .9, .95])
    return dict(pred=o["mean"], **{qkey(q): a for q, a in zip(quantiles, o["quantiles"])}, info=info)
""", "Listing 3. TabPFN wrapper with logged version fall-back (src/geotabfm/models/tfm.py, simplified)."),
          sub("6.6", "Adaptation ladder"),
          P("Starting from zero-shot TabPFN (A0), each rung adds one adaptation idea so its effect can be isolated:"),
          table([["Rung", "Idea", "Implementation"],
                 ["A1 retrieval", "local context is more relevant than all data", "test wells clustered into groups of "
                  "~50; each group uses its 512 geographically nearest training wells as context (control: random 512)"],
                 ["A1 cross-basin", "more context from similar settings", "+2,000 random rows from other basins"],
                 ["A1 features", "do engineered features help?", "raw features only (also for LightGBM)"],
                 ["A2 fine-tune", "adapt weights to this basin", "FinetunedTabPFNRegressor, 3 epochs, lr 1e-5"],
                 ["A3 lite fine-tune", "cheaper, safer fine-tuning", "TabICL with column and row encoders frozen"],
                 ["A4 cross-basin FT", "learn the regional prior", "TabPFN fine-tuned on the S4 training data"],
                 ["A5 stacking", "combine complementary errors", "non-negative linear blend of TabPFN and LightGBM "
                                                                  "out-of-fold predictions (5 grouped folds)"]],
                [3.0 * cm, 4.6 * cm, 9.2 * cm], "Adaptation ladder."),
          sub("6.7", "Experiment runner, statistics and reporting"),
          P("<font face='Courier'>run_experiment.py --group &lt;g&gt; --basin &lt;b&gt; --profile &lt;p&gt;</font> builds "
            "the folds for an experiment group and runs every (model, task, fold). Each run writes a JSON record (status, "
            "metrics, timings, peak GPU memory, context size, weights used) and a parquet file with per-well predictions. "
            "A run whose record says <i>ok</i> or <i>skipped</i> is not repeated, so a Colab disconnect costs only the "
            "run in progress. <font face='Courier'>make_report.py</font> never trains anything: it reads the cached runs "
            "and produces mean ± sd tables, pooled out-of-fold AUCs, Wilcoxon signed-rank tests against the best GBM "
            "with Holm correction, average ranks with the Nemenyi critical difference, transfer and learning curves, "
            "coverage tables, the adaptation ladder and the cost table."),
          code("""
python scripts/check_env.py                       # versions + toy test of every model
python scripts/build_data.py --basin all          # clean data, audit, split diagnostics
python scripts/eda.py                             # exploratory figures
python -m pytest -q tests                         # unit tests
python scripts/run_experiment.py --group baselines,tfm,curves,transfer,adapt,t3,interpret \\
                                 --basin target --profile smoke      # or quick / full
python scripts/make_report.py                     # every table and figure from the cache
""", "Listing 4. End-to-end reproduction.")]

    # ---------------------------------------------------------------- 7 correctness and testing
    s += section("7", "Correctness and testing")
    s += [P("Benchmarks are only as trustworthy as the code that produces them. We used five layers of checks."),
          sub("7.1", "Unit tests"),
          table([["Test", "What it checks"],
                 ["test_basin_slug", "free-text basin labels from different years map to the same slug (e.g. "
                                     "‘East flowing rivers between Mahanadi and Godavari’ → efr_mahanadi_godavari)"],
                 ["test_clean_swaps_and_drops", "non-numeric and negative EC are dropped; swapped lat/lon are corrected "
                                                "and end up inside India"],
                 ["test_splits_are_leakage_free", "S1: no well is in both train and test; S2: every row is tested exactly "
                                                  "once; S3: all training years precede the test year"],
                 ["test_metrics_and_baseline", "perfect predictions give RMSE 0, R² 1 and ROC-AUC 1; IDW returns one "
                                               "prediction per test well"]],
                [5.2 * cm, 11.6 * cm], "Unit tests (tests/test_pipeline.py); all pass."),
          code("""
$ python -m pytest -q tests
....                                                                     [100%]
4 passed in 3.49s
""", None),
          sub("7.2", "Data audit"),
          P("Every cleaning step writes its before/after counts to <font face='Courier'>data_audit.md</font>; the audit "
            "was reviewed by hand and is reproduced in Table 8. The provided and recomputed aridity indices are compared "
            "year by year, which is how the 2023 scale error was found."),
          sub("7.3", "Environment and model smoke test"),
          P("<font face='Courier'>check_env.py</font> prints hardware and package versions and runs every model on a "
            "300/100-row toy problem before any real experiment. The output of the GPU session is shown below; it "
            "confirmed that all models produce predictions of the right shape and revealed the TabPFN licence issue "
            "before the main run."),
          table([["Model", "Task", "Status", "Seconds", "Detail"],
                 ["lgbm_default", "regression / classification", "ok", "3.6 / 0.1", "pred, proba"],
                 ["tabfm", "regression / classification", "ok", "211.7 / 101.5", "device cuda, v1.0.1 (includes download)"],
                 ["tabpfn", "regression / classification", "ok", "4.5 / 3.2", "fallback v3.5 → v2; mean + 5 quantiles"],
                 ["tabpfn_ood", "regression / classification", "skipped", "1.5 / 1.5", "v3 licence not accepted"],
                 ["tabicl", "regression / classification", "ok", "2.4 / 2.2", "v2 checkpoints, mean + quantiles"]],
                [2.4 * cm, 4.0 * cm, 1.6 * cm, 2.3 * cm, 6.5 * cm], "Toy smoke test of every model on the T4 GPU."),
          sub("7.4", "Failure handling and provenance"),
          *bullets(["Exceptions inside a run are caught, stored with their traceback and counted as <i>failed</i>; models "
                    "that cannot run in an environment raise <font face='Courier'>SkipModel</font> and are counted as "
                    "<i>skipped</i>. Nothing disappears silently: the GPU run reports 7 failed/skipped runs (six TabPFN-v3 "
                    "runs without licence and the A4 fine-tune on v3), all listed in <font face='Courier'>"
                    "failed_or_skipped_runs.csv</font>.",
                    "The weights actually used (and any fall-back) are stored with every run and summarised in a table, "
                    "so results from different model versions are never compared by accident.",
                    "Seeds are fixed for splits, sub-sampling, tuning and models; spatial blocks are deterministic."]),
          sub("7.5", "Sanity checks on the results"),
          *bullets(["The mean predictor has R² ≈ 0 and ROC-AUC = 0.5 on every split, as it must.",
                    "The spatial split gives the highest error for every model, as expected: it is the only split in "
                    "which test wells have no nearby training wells.",
                    "For T2, a spatial fold can contain almost no saline wells; such folds return NaN AUCs instead of "
                    "misleading values, and pooled out-of-fold AUCs are reported alongside.",
                    "On a local CPU re-run with the repository code, TabPFN and TabICL again beat tuned LightGBM on the "
                    "random split of Narmada (RMSE 0.425 and 0.427 vs 0.440), reproducing the direction of the GPU result."])]

    # ---------------------------------------------------------------- 8 results
    s += section("8", "Results")
    s += [callout("How to read these results",
                  "All numbers are from the GPU smoke run on the Narmada basin with one fold per split (S1 seed 0, S2 fold "
                  "0, S3 hold-out 2023) and one seed. They show consistent directions but are not yet significance-tested; "
                  "see Section 9.", kind="warn")]
    r1, r2, fm_rows = results_tables()
    w = [3.2 * cm] + [1.7 * cm] * 6 + [2.4 * cm]
    s += [sub("8.1", "Benchmark: EC regression (T1)"),
          table(r1, w, "T1 regression of log1p(EC) on Narmada. Lowest RMSE per split in bold; foundation models shaded.",
                highlight_rows=fm_rows),
          P("All three foundation models beat every baseline on the random split (TabPFN, TabFM and TabFM-ens 0.435–"
            "0.436 vs 0.457 for the best baseline, random forest). On the hardest, spatial split TabPFN is best with RMSE "
            "0.494 and R² 0.37, against 0.515 for tuned LightGBM and 0.509 for random forest — about <b>4 % lower "
            "error</b> and a mean absolute error of 426 instead of 441 µS/cm. On the temporal split TabFM-ens (0.431) "
            "and TabFM (0.433) are best, with TabPFN close behind (0.434). Default LightGBM is consistently worse than "
            "tuned LightGBM, showing that the GBM baselines needed the tuning budget that the foundation models do not."),
          table([["Rank", "Model", "Avg. rank", "Median ΔRMSE vs tuned LightGBM"],
                 ["1", "TabPFN", "1.67", "−0.0214"], ["2", "TabFM-ensemble", "2.33", "−0.0225"],
                 ["3", "TabFM", "3.33", "−0.0204"], ["4", "Random forest", "3.67", "−0.0061"],
                 ["5", "TabICL", "4.33", "−0.0115"], ["6", "IDW", "7.33", "+0.0001"], ["7", "LightGBM (tuned)", "7.67", "0"],
                 ["8", "CatBoost", "8.00", "−0.0013"], ["9", "XGBoost", "9.00", "−0.0006"],
                 ["10", "Ridge / LightGBM default", "10.00", "+0.0085 / +0.0071"], ["12", "Geo-kNN", "10.67", "+0.0213"],
                 ["13", "Mean", "13.00", "+0.1100"]],
                [1.4 * cm, 5.0 * cm, 2.6 * cm, 7.8 * cm],
                "Average rank over the three T1 split-folds and paired difference to tuned LightGBM (negative = better).",
                highlight_rows=[1, 2, 3, 5])]
    s += [sub("8.2", "High-salinity classification (T2)"),
          table(r2, [3.2 * cm] + [1.7 * cm] * 6 + [2.4 * cm],
                "T2 classification of wells with EC > 2,000 µS/cm. Best value per column in bold.", highlight_rows=fm_rows),
          P("Narmada has few saline wells (4–10 % per fold), so PR-AUC is the more informative metric. TabPFN has "
            "the best ROC-AUC and PR-AUC on both the spatial split (0.913 / 0.552) and the temporal split (0.922 / 0.711), "
            "against 0.911 / 0.481 and 0.904 / 0.561 for tuned LightGBM. On the random split simple inverse-distance "
            "weighting is already very strong (ROC-AUC 0.910), showing that much of the salinity signal is spatially "
            "smooth; the advantage of covariate-based models appears when nearby wells are not available."),
          sub("8.3", "Transfer to an unseen basin (O2)"),
          table([["Model", "0 target wells: RMSE", "R²", "+50 wells: RMSE", "R²", "50 wells only: RMSE"],
                 ["LightGBM (default)", "0.537", "−0.109", "0.495", "0.083", "0.519"],
                 ["TabPFN", "0.483", "0.104", "0.472", "0.166", "0.498"],
                 ["TabICL", "0.497", "0.051", "0.470", "0.173", "0.516"],
                 ["TabFM", "<b>0.469</b>", "<b>0.154</b>", "<b>0.465</b>", "<b>0.190</b>", "0.503"],
                 ["TabPFN cross-basin FT (A4)", "0.483", "0.104", "0.469", "0.175", "0.500"]],
                [4.4 * cm, 3.0 * cm, 1.6 * cm, 2.8 * cm, 1.6 * cm, 3.4 * cm],
                "Transfer into Narmada from 3,000 rows of other basins (S4).", highlight_rows=[4]),
          P("Trained only on other basins, LightGBM is worse than predicting the mean (R² −0.11): its trees "
            "encode thresholds learned in other hydrogeological settings that do not hold in Narmada. All foundation models "
            "keep a positive R², and TabFM reaches RMSE 0.469, <b>13 % below LightGBM</b>. Adding 50 local wells helps "
            "every model, and combining other basins with local wells is always better than the 50 local wells alone — "
            "the regional data act as a useful prior even for boosting.")]
    s += figs_side([FIG / "transfer_narmada.png", FIG / "learning_curves_narmada.png"],
                   "Left: transfer into Narmada versus number of target wells. Right: sample-efficiency curves on the "
                   "spatial fold.", total_w=14 * cm)
    s += [sub("8.4", "Sample efficiency"),
          table([["Training wells", "LightGBM", "TabPFN", "TabICL", "TabFM", "Best FM vs LightGBM"],
                 ["100", "0.777 (R² −0.56)", "0.674", "0.687", "<b>0.644</b> (R² −0.07)", "−17 %"],
                 ["500", "0.582 (R² 0.13)", "<b>0.527</b> (R² 0.28)", "0.576", "0.566", "−9 %"],
                 ["~1,700 (full fold)", "0.515", "<b>0.494</b>", "0.510", "0.513", "−4 %"]],
                [3.2 * cm, 3.3 * cm, 3.0 * cm, 2.0 * cm, 3.0 * cm, 2.3 * cm], "RMSE versus training-set size (S5)."),
          P("The advantage of the foundation models shrinks as data grow: −17 % at 100 wells, −9 % at 500 and "
            "−4 % with the full fold. With 100 wells LightGBM is far worse than the mean (R² −0.56), while "
            "TabFM is close to it — the pre-trained prior prevents over-fitting when data are scarce."),
          sub("8.5", "Adaptation ladder (O3)"),
          table([["Rung", "Variant", "RMSE", "A0 RMSE", "Δ vs A0", "Fit time (s)"],
                 ["A1 retrieval", "geo-nearest 512 context", "0.513", "0.494", "+0.019", "~0"],
                 ["A1 retrieval", "random 512 context", "0.517", "0.494", "+0.023", "~0"],
                 ["A1 cross-basin", "+2,000 rows other basins", "0.511", "0.494", "+0.017", "4.2"],
                 ["A1 features", "raw features only (TabPFN)", "0.500", "0.494", "+0.006", "2.8"],
                 ["A1 features", "raw features only (LightGBM)", "0.542", "0.533", "+0.009", "1.7"],
                 ["A2 fine-tune", "TabPFN, 3 epochs", "0.494", "0.494", "+0.000", "17.1"],
                 ["A3 lite fine-tune", "TabICL, ICL block only", "0.505", "0.510", "−0.005", "10.2"],
                 ["A5 stacking", "TabPFN + LightGBM", "0.503", "0.494", "+0.009", "8.3"]],
                [3.0 * cm, 4.8 * cm, 1.7 * cm, 1.9 * cm, 2.0 * cm, 2.4 * cm],
                "Adaptation strategies on the spatial split (negative Δ = better than zero-shot).", highlight_rows=[7]),
          P("No rung improved on zero-shot TabPFN. Retrieval of the 512 nearest wells is better than a random 512 "
            "(0.513 vs 0.517), so geography matters, but both are worse than using the whole fold (~1,700 rows) as "
            "context: at this size the full training set fits in the context window and there is nothing to gain by "
            "discarding rows. Adding other basins dilutes the local signal. Three epochs of fine-tuning leave TabPFN "
            "unchanged and only the light TabICL fine-tune gives a small gain (−0.005). Stacking TabPFN with "
            "LightGBM puts most of the weight on TabPFN and still loses slightly on the held-out block. Engineered features "
            "help both TabPFN and LightGBM a little."),
          sub("8.6", "Uncertainty and calibration (O4)"),
          table([["Model", "80 % coverage", "90 % coverage", "80 % width", "90 % width"],
                 ["TabPFN", "0.786", "0.893", "1.151", "1.494"], ["TabICL", "0.765", "0.900", "1.130", "1.498"],
                 ["LightGBM (quantile)", "0.741", "0.850", "1.084", "1.393"], ["XGBoost (quantile)", "0.732", "0.819", "1.069", "1.368"],
                 ["CatBoost (quantile)", "0.703", "0.838", "1.014", "1.397"]],
                [4.4 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm],
                "Empirical coverage of prediction intervals on the spatial split (nominal 0.80 and 0.90).", highlight_rows=[1, 2])]
    s += figs_side([FIG / "coverage_narmada.png", FIG / "calibration_narmada.png"],
                   "Left: interval coverage by model. Right: reliability of TabFM's high-salinity probabilities on the 2023 "
                   "hold-out.", total_w=11.5 * cm)
    s += [P("The foundation models' intervals are close to nominal: their 90 % intervals contain 89–90 % of "
            "wells in an unseen spatial block. The quantile GBMs under-cover (82–85 % at 90 %, 70–74 % at 80 %): "
            "they are over-confident precisely when extrapolating to new areas, and their intervals are only about 7 % "
            "narrower. For decision-making this matters more than a few per cent of RMSE. The classification probabilities "
            "are reasonably calibrated in the range where the data are dense, with very few wells predicted above 0.4."),
          sub("8.7", "Maps and spatial diagnostics")]
    s += fig(FIG / "risk_map_narmada.png", 13.5, "Salinity-risk map, P(EC > 2,000 µS/cm) for the 2023 hold-out "
             "(TabFM, lowest Brier score on the temporal split).")
    s += [P("The risk map is the practical product of the project: it flags the wells most likely to be unsafe for "
            "drinking or irrigation in the year that was not used for training, and can be used to prioritise "
            "re-sampling. The residual variograms (Figure 8) show that modelling removes part of the spatial structure "
            "of log EC: up to about 100 km the semivariance of the TabPFN residuals (0.18–0.20) is lower than that of "
            "raw log EC (0.24) and of LightGBM residuals, i.e. TabPFN explains more of the spatially structured "
            "variation. The error-versus-dissimilarity plot shows the expected area-of-applicability behaviour: the mean "
            "absolute error grows from 0.29 for test wells whose covariates resemble the training data (DI ≈ 0.2) to "
            "about 0.4–0.5 for dissimilar wells.")]
    s += figs_side([FIG / "residual_variogram_narmada.png", FIG / "aoa_narmada.png"],
                   "Left: empirical variograms of log EC and of model residuals on the spatial test fold. Right: TabPFN "
                   "error versus dissimilarity index (area of applicability).", total_w=13.5 * cm)
    s += [sub("8.8", "Feature importance")]
    s += fig(FIG / "importance_narmada.png", 15, "Feature importance on the spatial-block fold: LightGBM SHAP and "
                                                 "permutation importance for LightGBM and TabPFN.")
    s += [P("The models agree on the dominant driver: <b>elevation</b> is the most important feature for LightGBM "
            "(mean |SHAP| 0.089, permutation 0.038) and for TabPFN (permutation 0.084). It is followed by a rotated "
            "coordinate (120°, i.e. the north-west–south-east position along the valley), minimum temperature, "
            "population density and PET. Hydrogeologically this is plausible: salts accumulate in low-lying discharge "
            "areas of the valley floor and in warmer, more evaporative parts of the basin, while the uplands and the "
            "Vindhya–Satpura flanks are recharge zones with fresh water. TabPFN relies on fewer features than "
            "LightGBM, consistent with its stronger implicit regularisation."),
          sub("8.9", "Exploratory task T3 and computational cost"),
          table([["Model", "RMSE (m)", "R²", "Spearman"],
                 ["IDW", "3.561", "−0.452", "0.173"], ["LightGBM", "3.176", "−0.156", "0.104"],
                 ["TabICL", "3.477", "−0.384", "0.054"], ["TabPFN", "3.122", "−0.116", "0.158"]],
                [5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm],
                "T3: seasonal water-table fluctuation without groundwater covariates (spatial split)."),
          P("T3 is not predictable from climate, terrain and soil alone (all R² negative), so we do not draw "
            "conclusions from it beyond noting that TabPFN degrades least."),
          table([["Model", "Fit (s)", "Predict (s)", "Peak VRAM (MB)", "Note"],
                 ["Mean / IDW / kNN / Ridge", "≤ 0.03", "≤ 0.01", "0", "CPU"],
                 ["LightGBM (tuned) / XGBoost", "1.0 / 5.1", "0.01", "0", "CPU; tuning search not included"],
                 ["CatBoost / Random forest", "10.5 / 14.4", "0.01 / 0.17", "0", "CPU"],
                 ["TabICL", "0.7", "0.5", "4,367", "T4 GPU"],
                 ["TabPFN", "2.6", "2.5", "4,090", "T4 GPU"],
                 ["TabFM / TabFM-ens", "0.2 / 85.3", "18.5 / 21.7", "5,317 / 4,414", "T4 GPU"],
                 ["TabPFN fine-tune (A2) / cross-basin (A4)", "17.1 / 39.6", "2.9 / 10.7", "1,528 / 1,043", "T4 GPU"]],
                [5.2 * cm, 2.4 * cm, 2.4 * cm, 2.8 * cm, 4.0 * cm], "Median cost per run on Narmada (~1,700 training rows).")]

    # ---------------------------------------------------------------- 9 discussion
    s += section("9", "Discussion and limitations")
    s += [sub("9.1", "Where foundation models help, and why"),
          P("Within a basin with ~1,700 training wells, the foundation models are modestly better than well-tuned boosting "
            "(≈4 % RMSE on spatial blocks). Their advantage grows sharply when data are scarce (−17 % at 100 wells) "
            "or come from elsewhere (−13 % in zero-shot transfer, where LightGBM is worse than the mean). This is exactly "
            "what one expects if pre-training acts as a strong, smooth prior: with little local evidence the prior dominates "
            "and prevents the over-fitting that piece-wise constant trees suffer; with more data the local evidence takes "
            "over and the methods converge. For groundwater monitoring, the scarce-data regime is the important one."),
          sub("9.2", "Uncertainty is the most practical advantage"),
          P("Near-nominal interval coverage without any extra modelling is arguably more valuable than the accuracy gain. "
            "Quantile boosting needs one model per quantile, can produce crossing quantiles (we sort them), and "
            "under-covers on new areas. A salinity map whose 90 % intervals really contain 90 % of the truth can be used "
            "directly to decide where to sample next."),
          sub("9.3", "Why adaptation did not help"),
          P("Adaptation methods are designed for settings where the training set is larger than the context window or "
            "differs from the pre-training prior. Narmada is small enough that the full fold fits in context, so retrieval "
            "can only remove information, and three epochs of fine-tuning on ~1,700 rows are not enough to move a model "
            "pre-trained on millions of tasks. These rungs may matter for the large basins (Ganga, 24,307 rows) and should "
            "be re-tested there."),
          sub("9.4", "Limitations"),
          *bullets(["<b>Statistical power.</b> The GPU run used one fold per split and one seed, so the Wilcoxon test has "
                    "three pairs and cannot produce a p-value, and the Nemenyi critical difference (10.5 ranks) is larger "
                    "than any observed gap. The differences are consistent in sign across splits, but formally untested.",
                    "<b>One basin.</b> Results are for Narmada, a mostly fresh-water basin; Mahi (37 % saline) and the "
                    "confirmed target basin may behave differently.",
                    "<b>Model versions.</b> TabPFN ran with v2 weights because the v3/v3.5 licence was not accepted for our "
                    "token; newer weights advertised for distribution shift (tabpfn_ood) were skipped.",
                    "<b>Covariate quality.</b> Several covariates are coarse gridded products (climate, soil), shoreline "
                    "distances in the source were inconsistent, and the 2023 aridity column needed recomputation; residual "
                    "errors in the source data limit achievable accuracy.",
                    "<b>Spatial blocks.</b> In several basins the fitted variogram had no clear sill, so the block size hit "
                    "its 150 km cap; the S2 difficulty therefore depends on that design choice.",
                    "<b>Classification threshold.</b> 2,000 µS/cm is a reasonable but not unique choice; at 3,000 "
                    "µS/cm Narmada would have very few positives."])]

    # ---------------------------------------------------------------- 10 future work
    s += section("10", "Future work")
    s += [table([["Direction", "Plan"],
                 ["Full protocol", "Run the full profile (5 folds × 3 seeds, S3 rolling origins) on the confirmed target "
                                   "basin, Mahi and Mahanadi to obtain Wilcoxon p-values with Holm correction and stable "
                                   "average ranks; the code and configuration are ready."],
                 ["Newer weights", "Accept the TabPFN v3/v3.5 licence and re-run, including the distribution-shift variant."],
                 ["Transfer at scale", "More target-well budgets and repeats; nationwide leave-one-basin-out transfer; "
                                       "cross-basin fine-tuning with longer schedules."],
                 ["Large basins", "Re-test retrieval and fine-tuning on Ganga and Mahanadi, where the data exceed the "
                                  "context window."],
                 ["Spatio-temporal modelling", "Use earlier EC measurements of the same well as features (lagged EC) for "
                                               "forecasting; add the 2000–2015 covariate history."],
                 ["Better covariates", "Recompute shoreline distance from a coastline dataset; add geology, canal "
                                       "command areas and remote-sensing indices."],
                 ["Decision support", "Wall-to-wall risk maps on a regular grid with intervals and area-of-applicability "
                                      "masks; adaptive sampling that targets the most uncertain locations."]],
                [3.6 * cm, 13.2 * cm], "Planned extensions.")]

    # ---------------------------------------------------------------- 11 availability
    s += section("11", "Code and data availability")
    s += [P(f"All code, the raw data, configuration, tests, the Colab notebook, cached result tables and figures, and "
            f"this report are available in the public repository <link href='{REPO}' color='#13807A'><b>{REPO}</b></link>."),
          table([["Item", "Location in the repository"],
                 ["Source code (Python package)", "src/geotabfm/"], ["Command-line scripts", "scripts/"],
                 ["Raw dataset (Excel workbook)", "data/raw/IndiaData2000_23_27_3_26_withECsub2021.xlsx"],
                 ["Configuration and run profiles", "configs/project.yaml"], ["Unit tests", "tests/"],
                 ["Colab notebook (GPU run, with outputs)", "notebooks/GeoTabFM_Colab.ipynb"],
                 ["Results of the GPU run (tables, figures)", "results_colab_smoke/"],
                 ["Data audit and EDA from the current code", "results/tables/, results/figures/"],
                 ["Report and presentation", "report/ (this PDF is built by report/build_report.py)"]],
                [6.4 * cm, 10.4 * cm], "Where to find each artefact."),
          P("<b>Requirements.</b> Python ≥ 3.10 with the packages in <font face='Courier'>requirements.txt</font> "
            "(TabFM additionally needs a CUDA GPU: <font face='Courier'>requirements-colab.txt</font>). TabPFN v3/v3.5 "
            "weights need a free Prior Labs token (<font face='Courier'>TABPFN_TOKEN</font>); without it the code uses "
            "the open v2 weights and records this. The data are groundwater-quality monitoring records of the Central "
            "Ground Water Board compiled with public covariate layers, provided to us for this course project.")]

    # ---------------------------------------------------------------- 12 AI statement
    s += section("12", "Statement on the use of AI tools")
    s += [P("AI assistants (ChatGPT and Claude) were used in a limited, supporting role during this project: to look up "
            "the programming interfaces of the TabPFN and TabICL libraries, for help in interpreting error messages while "
            "debugging, and for proof-reading the language of this report. The research question, data cleaning decisions, "
            "validation design, choice of models and experiments, the analysis and all conclusions are the team's own work. "
            "Every number in this report was produced by our code and runs and checked by the team.")]

    # ---------------------------------------------------------------- references
    ref_h = Paragraph("References", H1)
    ref_h._toc = (0, "References")
    s += [CondPageBreak(6 * cm), ref_h, Table([[""]], colWidths=[TEXT_W], rowHeights=[2.2],
                                               style=[("BACKGROUND", (0, 0), (-1, -1), TEAL)]), Spacer(1, 8)]
    refs = [
        "Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., "
        "Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. <i>Nature</i>, 637, 319–326.",
        "Hollmann, N., Müller, S., Eggensperger, K., Hutter, F. (2023). TabPFN: A transformer that solves small tabular "
        "classification problems in a second. <i>ICLR</i>.",
        "Qu, J., Holzmüller, D., Varoquaux, G., Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context "
        "learning on large data. <i>ICML</i>.",
        "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. (2017). LightGBM: A highly efficient "
        "gradient boosting decision tree. <i>NeurIPS</i>.",
        "Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <i>KDD</i>.",
        "Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., Gulin, A. (2018). CatBoost: unbiased boosting with "
        "categorical features. <i>NeurIPS</i>.",
        "Grinsztajn, L., Oyallon, E., Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on "
        "typical tabular data? <i>NeurIPS Datasets and Benchmarks</i>.",
        "Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or "
        "phylogenetic structure. <i>Ecography</i>, 40, 913–929.",
        "Meyer, H., Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial "
        "prediction models. <i>Methods in Ecology and Evolution</i>, 12, 1620–1633.",
        "Møller, A. B., Beucher, A. M., Pouladi, N., Greve, M. H. (2020). Oblique geographic coordinates as covariates "
        "for digital soil mapping. <i>SOIL</i>, 6, 269–289.",
        "Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. <i>JMLR</i>, 7, 1–30.",
        "Bureau of Indian Standards (2012). IS 10500: Drinking water — Specification (second revision).",
        "Central Ground Water Board, Ministry of Jal Shakti, Government of India. Ground water quality monitoring data and "
        "reports."]
    for i, r in enumerate(refs, 1):
        s.append(Paragraph(f"[{i}]&nbsp;&nbsp;{r}", ParagraphStyle("ref", parent=SMALL, leftIndent=20, firstLineIndent=-20,
                                                                   spaceAfter=4)))
    flat = []

    def _flat(x):
        if isinstance(x, list):
            for y in x:
                _flat(y)
        else:
            flat.append(x)
    _flat(s)
    doc.multiBuild(flat)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()
