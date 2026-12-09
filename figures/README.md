# Thesis figures

One notebook per thesis section. All of them import `figlib.py` (pulled from GitHub in the first cell), so style,
statistics, loaders and saving are identical everywhere. Open a notebook in Colab from branch `main` and run it from the top.

| Notebook | Section | Figures |
|---|---|---|
| `F0_check_inputs` | — | which input files exist, and which notebook makes any that are missing |
| `F1_methods` | Methods | Fig. 1 SP vs TS pipeline; S7 SP controls (SF levels, background); S8 TS higher-order PCs |
| `F2_model_validation` | Results | Fig. 2 whole-data R², SP vs TS; S1 check against Henderson et al. (2023) |
| `F3_voxel_quality` | Results | S3 voxel quality by ROI; S4–S6 voxel quality and SP vs TS; adjacent-session fit (Roth & Merriam Fig. 1E) |
| `F4_single_voxel_drift` | Results | per-ROI drift (cvR², Pearson r) per condition; Fig. 3 SP vs TS; Fig. 6 SP controls |
| `F5_population_drift` | Results | per-ROI population drift per condition; Fig. 4 SP vs TS; S2 all vs matched voxels; lag-1 reliability |
| `F6_rdm_drift` | Results | per-ROI drift for the 4 RDM analyses per condition; Fig. 5 SP vs TS; Fig. 7 normalization; lag-1 reliability |

**Per-ROI layout:** rows V1–hV4 = mean session × session matrix | measure vs session lag | session-order permutation test;
bottom row = drift between ROIs (drift strength r and relative slope; Friedman, pairwise Wilcoxon with FDR in the JSON).
**Conditions:** main text = SP raw, TS k1 raw; appendix = SP zeroMean, equalStd, gray background, matched voxel count, 6 SF levels
(`figlib.CONDITIONS`). TS matched voxels is not used (SP-only control, decision log #58).

**Statistics (decision log #58):** drift = Pearson r between the off-diagonal session-pair values and session lag, sign so
positive = more drift; 1000 session orders identical for all subjects; one-sided p = (k+1)/(N+1); FDR-BH across ROIs.

**Outputs:** `V1_Drift/thesis_figures/<notebook>/`, each figure as PNG (300 dpi) + PDF + CSV (plotted numbers) + JSON
(configuration and statistics). Summaries are cached in `V1_Drift/thesis_figures/cache/`; set `fl.RECOMPUTE = True` after new runs.

**Style:** bold titles, nothing below 8 pt at the 6.3-inch text width, SP black (circles), TS blue (squares),
ROIs a grey ramp (V1 darkest). Change it in `figlib.py` only.

Older plotting notebooks (`SP_Model/7_plots`, `TS_Model/notebooks/TS_Plots`, `analysis/thesis_figures`) are kept as history; their figures are replaced by these notebooks.
