# Thesis figures

One notebook per thesis section. All of them import `figlib.py` (pulled from GitHub in the first cell), so style,
statistics, loaders and saving are identical everywhere. Open a notebook in Colab from branch `main` and run it from the top.

| Notebook | Thesis figures | Contents |
|---|---|---|
| `F0_check_inputs` | — | which input files exist, and which notebook makes any that are missing |
| `F1_methods` | Figs. 1–3 | SP and TS pipeline for one voxel; SP controls (SF levels, gray background); TS higher-order components |
| `F2_model_validation` | Figs. 5–6 | reproduction of Henderson et al. (2023); whole-data R², SP vs TS, higher-order gain |
| `F3_voxel_quality` | Figs. 7–9, 19 | TS − SP on single sessions; voxel quality by region; fit vs voxel quality; adjacent-session fit (Roth & Merriam Fig. 1E) |
| `F4_single_voxel_drift` | Figs. 10–12 | single-voxel drift (cvR², Pearson r), SP vs TS; SP controls |
| `F5_population_drift` | Figs. 4, 13–14 | drift-matrix schematic; population drift, SP vs TS; SP controls |
| `F6_rdm_drift` | Figs. 15–18 | the four RDM analyses (1 − r or Euclidean × Spearman or RMSE), SP vs TS; SP controls |
| `F7_checks` | Figs. 20–21 | session-quality controls; scale of the Euclidean RDMs |
| `F8_checks` | — | predictor-count check of rank-order RDM drift (reported in the text); other checks exploratory |
| `F9_fit_stability` | — | exploratory: why single-session TS fits generalize worse than SP |

**Per-ROI layout:** rows V1–hV4 = mean session × session matrix | measure vs session lag | session-order permutation test;
bottom row = drift between ROIs (drift strength r and relative slope; Friedman, pairwise Wilcoxon with FDR in the JSON).
**Conditions:** main text = SP raw, TS k1 raw; appendix = SP zeroMean, equalStd, gray background, matched voxel count, 6 SF levels
(`figlib.CONDITIONS`). TS matched voxels is not used (SP-only control, decision log #58).

**Statistics (decision log #58):** drift = Pearson r between the off-diagonal session-pair values and session lag, sign so
positive = more drift; 1000 session orders identical for all subjects; one-sided p = (k+1)/(N+1); FDR-BH across ROIs.

**Outputs:** `V1_Drift/thesis_figures/<notebook>/`, each figure as PNG (300 dpi) + PDF + CSV (plotted numbers) + JSON
(configuration and statistics). Summaries are cached in `V1_Drift/thesis_figures/cache/`; set `fl.RECOMPUTE = True` after new runs.

**Style:** bold titles, nothing below 8 pt at the 6.3-inch text width, SP red (circles), TS blue (squares),
ROIs a gray ramp (V1 darkest). Change it in `figlib.py` only.

Older plotting notebooks (`SP_Model/7_plots`, `TS_Model/notebooks/TS_Plots`, `analysis/thesis_figures`) are kept as history; their figures are replaced by these notebooks.
