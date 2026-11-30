"""Builds report/GeoTabFM_Report.pdf from the result tables and figures (python report/build_report.py)."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_colab_smoke"
TAB, FIG = RES / "tables", RES / "figures"
LOCAL_FIG = ROOT / "results" / "figures"
REPO = "https://github.com/Nishad-07/GeoTabFM"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1F3A5F"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=5)
BL = ParagraphStyle("BL", parent=B, leftIndent=12, bulletIndent=2)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
SMALL = ParagraphStyle("S", parent=B, fontSize=8.5, leading=11, alignment=0)


def P(t, s=B):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, BL, bulletText="•") for i in items]


def table(rows, widths=None, header=True, fs=8.5):
    data = [[Paragraph(str(c), SMALL) if isinstance(c, str) and len(c) > 25 else c for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), fs), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#BBBBBB")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def fig(path, width_cm, caption):
    if not Path(path).exists():
        return []
    img = Image(str(path))
    r = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * r
    return [KeepTogether([img, P(caption, CAP)])]


def f3(x):
    try:
        return f"{float(x):.3f}"
    except (TypeError, ValueError):
        return "–"


def results_tables():
    t1 = pd.read_csv(TAB / "main_T1_narmada.csv")
    t2 = pd.read_csv(TAB / "main_T2_narmada.csv")
    order = ["mean", "ridge", "idw", "knn_geo", "rf", "lgbm_default", "lgbm", "xgb", "catboost", "tabicl", "tabpfn",
             "tabfm", "tabfm_ens"]
    rows1 = [["Model", "S1 RMSE", "S1 R²", "S2 RMSE", "S2 R²", "S3 RMSE", "S3 R²", "S2 cov90"]]
    for m in order:
        g = t1[t1.model == m].set_index("split")
        rows1.append([m] + sum([[f3(g.loc[s, "rmse"]), f3(g.loc[s, "r2"])] for s in ("S1", "S2", "S3")], [])
                     + [f3(g.loc["S2", "cov90"]) if g.loc["S2", "cov90"] != "TBD" else "–"])
    rows2 = [["Model", "S1 ROC", "S1 PR", "S2 ROC", "S2 PR", "S3 ROC", "S3 PR", "S3 Brier"]]
    for m in order:
        g = t2[t2.model == m].set_index("split")
        rows2.append([m] + sum([[f3(g.loc[s, "roc_auc"]), f3(g.loc[s, "pr_auc"])] for s in ("S1", "S2", "S3")], [])
                     + [f3(g.loc["S3", "brier"])])
    return rows1, rows2


def build():
    out = ROOT / "report" / "GeoTabFM_Report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="GeoTabFM project report", author="GeoTabFM team")
    s = []
    s += [Spacer(1, 1.2 * cm),
          P("<b>GeoTabFM</b>", ParagraphStyle("T", parent=H1, fontSize=24, alignment=TA_CENTER, spaceAfter=10)),
          P("Tabular foundation models for predicting groundwater salinity (EC) across Indian river basins",
            ParagraphStyle("ST", parent=B, fontSize=13, alignment=TA_CENTER, leading=17)),
          Spacer(1, 0.4 * cm),
          P("Project report — Advanced Learning Paradigms for AI", ParagraphStyle("c", parent=B, alignment=TA_CENTER)),
          Spacer(1, 0.6 * cm)]
    s += [table([["Team member", "Roll no.", "Role in the project"],
                 ["Nishad Gaikwad", "23MA10038",
                  "Project lead. Designed the overall pipeline and the cached experiment runner; integrated the foundation "
                  "models (TabPFN, TabICL, TabFM) and the adaptation ladder (retrieval, fine-tuning, stacking); ran the GPU "
                  "experiments on Colab; maintained the GitHub repository."],
                 ["Rohan Anvekar", "23MA10052",
                  "Data engineering. Harmonised the yearly sheets, wrote and audited the cleaning steps (sentinels, swapped "
                  "coordinates, duplicates, aridity recomputation, basin recovery), feature engineering and EDA; basin cards."],
                 ["Manmath Mishra", "23EC10043",
                  "Validation and baselines. Designed the leakage-safe splits (spatial blocks sized by the variogram, "
                  "temporal, transfer, learning curves); implemented and tuned the classical baselines; statistical tests."],
                 ["Nitin Tiwari", "23AG36022",
                  "Evaluation and interpretation. Uncertainty/interval calibration, salinity-risk and residual maps, feature "
                  "importance and its hydrogeological interpretation; wrote the report and the presentation."]],
                widths=[3.3 * cm, 2.2 * cm, 11.5 * cm]),
          Spacer(1, 0.5 * cm),
          P(f"<b>Code and data:</b> <link href='{REPO}' color='blue'>{REPO}</link> — the repository contains the full "
            "source code, the raw dataset (<font face='Courier'>data/raw/</font>), configuration, tests, the Colab notebook, "
            "and all result tables and figures used in this report."),
          Spacer(1, 0.3 * cm)]

    s += [P("Abstract", H1),
          P("Groundwater electrical conductivity (EC) is the standard proxy for salinity and decides whether a well is fit "
            "for drinking or irrigation, yet many Indian river basins have only a few hundred measured wells per year. We "
            "test whether <i>tabular foundation models</i> (TFMs) — transformers pre-trained on millions of synthetic tables "
            "that predict by in-context learning — can beat tuned gradient-boosting models on this problem. Using a national "
            "dataset of 82,256 site-year records from about 35,000 wells (2016–2023), we benchmark TabPFN, TabICL and TabFM "
            "against eight baselines under random, spatial-block and temporal validation, and additionally study transfer "
            "into an unseen basin, sample efficiency, adaptation strategies, uncertainty calibration and feature importance. "
            "On the Narmada basin the foundation models give the best average rank (TabPFN 1.67 vs. 7.67 for tuned LightGBM), "
            "reduce spatial-block RMSE by about 4 %, reduce zero-shot cross-basin transfer error by 13 % and error with only "
            "100 training wells by 17 %, and produce 90 % prediction intervals that are close to nominal coverage. None of the "
            "adaptation strategies improved on zero-shot TabPFN. Results are from a single fold per split and are therefore "
            "directional; the code supports the full multi-fold protocol.")]

    s += [P("1. Introduction and objectives", H1),
          P("Salinisation of groundwater is a serious problem in the arid north-west and in coastal and canal-irrigated "
            "parts of India. Mapping EC between monitoring wells is usually done with geostatistics (kriging, IDW) or with "
            "machine learning on environmental covariates, where gradient-boosted trees are the de-facto standard. Recently, "
            "TFMs such as TabPFN (Hollmann et al., 2025), TabICL (Qu et al., 2025) and TabFM have shown that a single "
            "pre-trained network can match tuned GBMs on small tables without any training. Small data is exactly the "
            "situation in many basins, which motivates this project. Our objectives were:"),
          *bullets(["<b>O1 Benchmark</b> — compare TabPFN, TabICL and TabFM with mean, ridge, IDW, geographic kNN, random "
                    "forest, LightGBM (default and tuned), XGBoost and CatBoost under honest, leakage-safe validation.",
                    "<b>O2 Transfer</b> — predict a basin from <i>other</i> basins with zero or few local wells.",
                    "<b>O3 Adapt</b> — test whether retrieval of local context, cross-basin augmentation, fine-tuning or "
                    "stacking add value over zero-shot in-context learning.",
                    "<b>O4 Trust and explain</b> — calibrated prediction intervals, a salinity-risk map and feature importance."])]

    s += [P("2. Dataset", H1),
          P("The data is a national groundwater-quality workbook with one sheet per year. Sheets 2000–2015 contain only "
            "covariates; EC is available for 2016 and 2018–2023 (the 2017 sheet is empty). After cleaning we obtain "
            "<b>82,256 site-year records from 35,396 wells in 20 river basins</b> (seven sampling years). EC is highly skewed: "
            "median 800 µS/cm, maximum 47,670 µS/cm, 13.2 % of records exceed 2,000 µS/cm and 6.7 % exceed 3,000 µS/cm. "
            "We therefore model log1p(EC). (The current repository version identifies a well by rounding its coordinates "
            "to about 1 km, which gives 82,115 records and 32,175 wells; the difference is below 0.2 % of the records.)"),
          P("<b>Features (21 raw + 9 engineered).</b> Latitude, longitude, elevation, minimum/maximum temperature, annual "
            "rainfall, potential evapotranspiration (PET), aridity index, depth to water level in January, April, August "
            "and November, sand/silt/clay fractions, soil texture class, rock type, land use/land cover, population "
            "density, distance to the shoreline and year. Engineered: four rotated coordinates (30°, 60°, 120°, 150°), mean "
            "depth to water, seasonal fluctuation (April − November depth), log population density and rounded soil/rock classes."),
          P("<b>Cleaning.</b> Every step is logged with before/after counts (<font face='Courier'>results/tables/"
            "data_audit.md</font>):"),
          *bullets(["−9999 sentinel values set to missing (52–75 rows per year);",
                    "latitude/longitude swapped in the source (7 rows in 2022) and out-of-India coordinates dropped (26 rows);",
                    "622 non-numeric EC entries in 2023 and a few missing/non-positive EC values removed;",
                    "zeros that mean ‘missing’ (sand = silt = clay = 0, rain/PET/AI = 0) set to missing; shoreline distances "
                    "above 1,600 km treated as invalid;",
                    "the 2023 aridity column was on a different scale (median 0.05 versus about 0.69 when recomputed), so "
                    "aridity was recomputed as rain / (365 × PET) for all years;",
                    "2,310 duplicate (well, year) rows aggregated with the median EC; 293 blank basin labels recovered from "
                    "the sub-basin name (132) or the nearest labelled well (125), 36 left as ‘unknown’."]),
          P("<b>Study basins.</b> The final target basin was still being confirmed with our supervisor, so the pipeline is "
            "basin-agnostic. We developed on <b>Narmada</b> (2,102 rows, 6.4 % of wells above 2,000 µS/cm) and <b>Mahi</b> "
            "(4,500 rows, 37 % saline) as proxy basins; the results below are for Narmada.")]
    s += fig(LOCAL_FIG / "eda_ec_map.png", 9.5, "Figure 1. log1p(EC) at all wells, 2016–2023.")
    s += fig(FIG / "eda_rows_basin_year.png", 11, "Figure 2. Rows per basin and year after cleaning.")

    s += [P("3. Methodology", H1), P("3.1 Tasks and metrics", H2),
          *bullets(["<b>T1 – regression</b> of log1p(EC): RMSE, R², MAE in µS/cm, Spearman ρ; for models that output "
                    "quantiles also 80 %/90 % interval coverage, interval width and pinball loss.",
                    "<b>T2 – classification</b> of high-salinity wells (EC &gt; 2,000 µS/cm): ROC-AUC, PR-AUC, Brier score and "
                    "F1 when flagging the top-prevalence fraction.",
                    "<b>T3 – exploratory</b>: seasonal water-table fluctuation predicted without any groundwater-level covariates."]),
          P("3.2 Leakage-safe validation", H2),
          P("Neighbouring wells are correlated and the same well appears in several years, so a naive random split "
            "overstates accuracy. We use five split types:"),
          *bullets(["<b>S1</b> random 5-fold CV grouped by well (no well in both train and test);",
                    "<b>S2</b> spatial-block CV: whole geographic blocks are held out; the block size is the practical range of "
                    "an exponential variogram fitted to log EC, clipped to 10–150 km (k-means clusters for small basins);",
                    "<b>S3</b> temporal: train on earlier years, test on 2023 (plus rolling origins 2020–2022);",
                    "<b>S4</b> transfer: train on 3,000 rows sampled from all other basins, optionally plus k wells of the "
                    "target basin, and test on the remaining target wells;",
                    "<b>S5</b> sample efficiency: random subsets (n = 50 … 1,000) of an S2 training fold, same test fold."]),
          P("3.3 Models", H2),
          P("<b>Baselines:</b> global mean; ridge (logistic for T2) with median imputation; inverse-distance weighting "
            "(12 neighbours, power 2) and geographic kNN; random forest (500 trees); LightGBM with default settings and "
            "tuned by random search with inner 3-fold CV grouped by well; XGBoost; CatBoost. Prediction intervals for the "
            "GBMs come from quantile objectives. <b>Foundation models</b> are used zero-shot (no gradient updates): "
            "<b>TabPFN</b> (v3.5 requested; the licence was not registered for our token, so the code fell back to the open "
            "v2 weights and logged it), <b>TabICL</b> v2 and <b>TabFM</b> 1.0.1 (default and a 32-member ensemble). "
            "TabPFN and TabICL return quantiles directly."),
          P("<b>Adaptation ladder</b> (built on zero-shot TabPFN = A0): A1 retrieval of the 512 geographically nearest "
            "training wells as context (vs. a random 512), cross-basin augmentation with 2,000 rows from other basins, raw "
            "features only; A2 full fine-tuning of TabPFN; A3 light fine-tuning of TabICL with frozen column/row encoders; "
            "A4 TabPFN fine-tuned on the cross-basin transfer data; A5 non-negative stacking of TabPFN and LightGBM on "
            "out-of-fold predictions."),
          P("3.4 Statistics, interpretation and implementation", H2),
          P("Models are compared with paired Wilcoxon signed-rank tests against the best GBM (Holm correction), average "
            "ranks and the Nemenyi critical difference. Feature importance uses LightGBM TreeSHAP and permutation "
            "importance (RMSE increase) for LightGBM and TabPFN on spatial folds. The code is a Python package "
            "(<font face='Courier'>src/geotabfm</font>) with a configuration file, run profiles (smoke / quick / full), a "
            "restartable runner that caches every run and logs every failure, unit tests for the cleaning, splits and "
            "metrics, and a script that rebuilds all tables and figures from the cached runs. GPU runs were done on a "
            "Colab Tesla T4.")]

    s += [PageBreak(), P("4. Results", H1),
          P("The numbers below are from the Colab T4 <i>smoke</i> run on Narmada: one fold per split, one seed. They are "
            "therefore directional — Section 5 discusses what this means for significance.")]
    r1, r2 = results_tables()
    w = [2.8 * cm] + [1.75 * cm] * 7
    s += [P("4.1 Benchmark (O1)", H2),
          KeepTogether([table(r1, w), P("Table 1. T1 regression of log1p(EC) on Narmada (lower RMSE is better). S1 random "
                                       "grouped, S2 spatial-block, S3 temporal (test 2023).", CAP)]), Spacer(1, 4),
          P("All three foundation models beat every baseline on the random split. On the hardest, spatial split TabPFN "
            "is best (RMSE 0.494, R² 0.37) against 0.515 for tuned LightGBM and 0.509 for random forest — about 4 % lower "
            "error. On the temporal split TabFM-ensemble (0.431) and TabFM (0.433) are best, with TabPFN close (0.434). "
            "Across the three split-folds TabPFN has the best average rank (1.67), followed by TabFM-ens (2.33), TabFM "
            "(3.33) and random forest (3.67); tuned LightGBM ranks 7.67. As expected, errors are lowest on S1 and highest "
            "on S2, confirming that random splits are optimistic for spatial data."),
          KeepTogether([table(r2, w), P("Table 2. T2 high-salinity classification (EC &gt; 2,000 µS/cm).", CAP)]),
          Spacer(1, 4),
          P("For classification the picture is similar but noisier because Narmada has few saline wells (4–10 % per fold). "
            "TabPFN has the best ROC-AUC on S2 (0.913) and S3 (0.922) and the best PR-AUC on both (0.552 and 0.711, "
            "against 0.481 and 0.561 for LightGBM). On the random split simple spatial interpolation (IDW) is already very "
            "strong (ROC 0.910), showing that much of the salinity signal is spatially smooth.")]
    s += fig(FIG / "cd_T1_narmada.png", 11, "Figure 3. Average ranks of all models over the T1 split-folds.")

    s += [P("4.2 Transfer to a new basin and sample efficiency (O2)", H2),
          table([["Model", "0 target wells: RMSE", "R²", "+50 wells: RMSE", "R²", "50 wells only: RMSE"],
                 ["LightGBM", "0.537", "−0.109", "0.495", "0.083", "0.519"],
                 ["TabPFN", "0.483", "0.104", "0.472", "0.166", "0.498"],
                 ["TabICL", "0.497", "0.051", "0.470", "0.173", "0.516"],
                 ["TabFM", "<b>0.469</b>", "<b>0.154</b>", "<b>0.465</b>", "<b>0.190</b>", "0.503"],
                 ["TabPFN fine-tuned (A4)", "0.483", "0.104", "0.469", "0.175", "0.500"]],
                [4 * cm, 3 * cm, 1.6 * cm, 3 * cm, 1.6 * cm, 3.2 * cm]),
          P("Table 3. Transfer into Narmada from 3,000 rows of other basins.", CAP),
          P("Trained only on other basins, LightGBM is worse than predicting the mean (R² −0.11) — it extrapolates poorly "
            "to a different hydrogeology — while all foundation models keep a positive R². TabFM reaches RMSE 0.469, "
            "<b>13 % below LightGBM</b>. Adding 50 local wells helps every model, and combining other basins with local "
            "wells is always better than using the 50 local wells alone. In the learning-curve experiment, with only 100 "
            "training wells TabFM reaches RMSE 0.644 against 0.777 for LightGBM (<b>17 % lower</b>); with 500 wells TabPFN "
            "is best (0.527 vs 0.582).")]
    s += fig(FIG / "transfer_narmada.png", 8.2, "Figure 4. Transfer into Narmada.")
    s += fig(FIG / "learning_curves_narmada.png", 8.2, "Figure 5. Sample-efficiency curves (S2 fold).")

    s += [P("4.3 Adaptation ladder (O3)", H2),
          table([["Rung", "Model", "RMSE", "A0 RMSE", "Δ vs A0", "fit time (s)"],
                 ["A1 retrieval", "geo-nearest 512 context", "0.513", "0.494", "+0.019", "~0"],
                 ["A1 retrieval", "random 512 context", "0.517", "0.494", "+0.023", "~0"],
                 ["A1 cross-basin", "+2,000 rows other basins", "0.511", "0.494", "+0.017", "4.2"],
                 ["A1 features", "raw features only (TabPFN)", "0.500", "0.494", "+0.006", "2.8"],
                 ["A2 fine-tune", "TabPFN full fine-tune", "0.494", "0.494", "+0.000", "17.1"],
                 ["A3 lite fine-tune", "TabICL, ICL block only", "0.505", "0.510", "−0.005", "10.2"],
                 ["A5 stacking", "TabPFN + LightGBM", "0.503", "0.494", "+0.009", "8.3"]],
                [3 * cm, 4.6 * cm, 1.6 * cm, 1.8 * cm, 1.8 * cm, 2.2 * cm]),
          P("Table 4. Adaptation strategies on the spatial split (negative Δ = better than zero-shot).", CAP),
          P("No adaptation improved on zero-shot TabPFN. Restricting the context to 512 nearby wells loses information, "
            "adding other basins dilutes the local signal, and three epochs of fine-tuning leave the model essentially "
            "unchanged. Only the light TabICL fine-tune gained slightly (−0.005). With ~1,700 training rows the full "
            "training set already fits in the context window, so zero-shot in-context learning appears close to what this "
            "data supports. The engineered features help both TabPFN and LightGBM a little.")]

    s += [P("4.4 Uncertainty, risk map and interpretation (O4)", H2),
          table([["Model", "80 % coverage", "90 % coverage", "90 % width"],
                 ["TabPFN", "0.786", "0.893", "1.49"], ["TabICL", "0.765", "0.900", "1.50"],
                 ["LightGBM (quantile)", "0.741", "0.850", "1.39"], ["XGBoost (quantile)", "0.732", "0.819", "1.37"],
                 ["CatBoost (quantile)", "0.703", "0.838", "1.40"]], [4.5 * cm, 3 * cm, 3 * cm, 3 * cm]),
          P("Table 5. Empirical interval coverage on the spatial split (nominal 0.80 / 0.90).", CAP),
          P("The foundation models' predictive distributions are close to nominal (90 % intervals cover 89–90 % of "
            "held-out wells), whereas the quantile GBMs under-cover (82–85 %), i.e. they are over-confident when "
            "extrapolating to unseen areas, at the price of only slightly narrower intervals. The salinity-risk map "
            "(probability of EC &gt; 2,000 µS/cm for 2023) uses the model with the lowest Brier score on the temporal "
            "hold-out (TabFM).")]
    s += fig(FIG / "risk_map_narmada.png", 10, "Figure 6. Salinity-risk map for the 2023 hold-out, Narmada.")
    s += [P("Feature importance is consistent between LightGBM (SHAP and permutation) and TabPFN (permutation): "
            "<b>elevation</b> is clearly the most important variable, followed by a rotated coordinate (120°), minimum "
            "temperature, population density and PET. Physically this matches the expectation that low-lying, warmer "
            "and drier areas accumulate salts, and that salinity is spatially structured. The exploratory task T3 "
            "(water-table fluctuation without groundwater covariates) gave negative R² for all models (best TabPFN "
            "−0.12), so we do not draw conclusions from it.")]
    s += fig(FIG / "importance_narmada.png", 12, "Figure 7. Feature importance on the spatial-block fold.")
    s += [P("4.5 Cost", H2),
          P("On a T4 GPU, TabPFN fits and predicts in ~2.5 s each (4.1 GB peak VRAM), TabICL in under 1 s, TabFM needs "
            "~18 s to predict (5.3 GB) and the TabFM ensemble ~85 s to fit. CPU baselines take 0.01–15 s, but the tuned "
            "LightGBM requires a hyper-parameter search that the foundation models do not need.")]

    s += [P("5. Discussion and limitations", H1),
          *bullets(["<b>Where foundation models help.</b> The gains are modest within a basin (≈ 4 % on S2) but large when "
                    "data are scarce or come from elsewhere (13 % zero-shot transfer, 17 % at 100 wells). This is in line "
                    "with pre-training acting as a strong prior, and it is precisely the setting of poorly monitored basins.",
                    "<b>Calibration</b> is a practical advantage: intervals near nominal coverage make the risk maps usable "
                    "for prioritising sampling.",
                    "<b>Significance.</b> The smoke run has one fold per split, so the Wilcoxon test has only three pairs and "
                    "cannot give a p-value (Nemenyi CD = 10.5 ranks). The differences are consistent in sign across the three "
                    "splits, but they should be confirmed with the full profile (5 folds × 3 seeds, two basins), which the "
                    "repository implements.",
                    "<b>Weights.</b> TabPFN ran with v2 weights because the v3/v3.5 licence was not accepted for our token; "
                    "the fallback is recorded in every run.",
                    "<b>Scope.</b> One proxy basin; the confirmed target basin can be run with one command by setting "
                    "<font face='Courier'>target_basin</font> in the configuration."])]
    s += [P("6. Conclusion", H1),
          P("We built a reproducible, leakage-aware benchmark for groundwater-salinity prediction in India and showed that "
            "zero-shot tabular foundation models are at least as accurate as tuned gradient boosting, clearly better when "
            "few local wells are available or a model must transfer from other basins, and better calibrated. Fine-tuning, "
            "retrieval and stacking did not add value at this data size. Future work is the full multi-fold run on the "
            "confirmed target basin with significance testing, the v3 TabPFN weights, and larger transfer studies.")]

    s += [P("7. Declaration on the use of AI tools", H1),
          P("AI assistants (ChatGPT and Claude) were used in a limited, supporting role: to look up the APIs of the "
            "TabPFN/TabICL libraries, for help when debugging errors, and for proof-reading the language of this report. "
            "The problem formulation, data cleaning decisions, validation design, experiments, analysis and conclusions "
            "are the team's own, and all reported numbers come from our code and runs.")]

    s += [P("References", H1),
          *[P(r, SMALL) for r in [
              "Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. Nature 637, 319–326.",
              "Qu, J., Holzmüller, D., Varoquaux, G., Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context "
              "learning on large data. ICML.",
              "Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS.",
              "Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or "
              "phylogenetic structure. Ecography 40, 913–929.",
              "Meyer, H., Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial "
              "prediction models. Methods in Ecology and Evolution 12, 1620–1633.",
              "Møller, A. B. et al. (2020). Oblique geographic coordinates as covariates for digital soil mapping. SOIL 6, 269–289.",
              "Central Ground Water Board (CGWB), Ministry of Jal Shakti — groundwater quality monitoring data."]]]

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
        c.drawString(2 * cm, 1.1 * cm, "GeoTabFM — project report")
        c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{d.page}")
        c.restoreState()
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()
