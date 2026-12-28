# SP_Model: steerable-pyramid encoding model

Steerable-pyramid (SP) encoding model, following Roth and Merriam (2023): each image is decomposed with a steerable pyramid ([pyrtools](https://pyrtools.readthedocs.io/en/latest/); four orientations, four spatial-frequency levels, one-octave bandwidth); the absolute value of each band, plus the low- and high-pass residuals, is pooled with each voxel's NSD pRF (18 predictors), and each voxel is fitted with OLS separately in every session.

Roth, Z. N., & Merriam, E. P. (2023). Representations in human primary visual cortex drift over time. *Nature Communications, 14*, 4422. https://doi.org/10.1038/s41467-023-40144-w

## Notebooks (run in order)

| Step | Notebook | Purpose |
|---:|---|---|
| 0 | `0_nsd_steerable_pipeline.ipynb` | Preprocess NSD images (256 × 256 px, red fixation marker, BT.709 grayscale) and compute the steerable-pyramid outputs |
| 1 | `1_nsd_prf_sampling_from_pyramid.ipynb` | Pool the pyramid outputs with each voxel's NSD pRF |
| 2 | `2_nsd_regresion_prf_split.ipynb` | Session-wise OLS fits and cross-session predictions; response normalizations (raw, zeroMean, equalStd) |
| 3 | `3_Combine_Session__ROIs.ipynb` | Combine session and ROI outputs |
| 4 | `4_Save_Permutations_for_Session_Drift.ipynb` | Session-order permutations for single-voxel drift |
| 5 | `5_sim_pop_response_expand.ipynb` | Simulated population responses to 100 images |
| 6 | `6_save_perm_pop_expand.ipynb` | Population and RDM drift with permutations |
| 7 | `7_plots.ipynb` | Earlier plots (the thesis figures are made in `../figures/`) |
| 8 | `8_SP_wholedata_validation.ipynb` | One fit on all sessions, validated on the shared-1000 images, as in Henderson et al. (2023) |

`upload_pyr_files_to_drive.py` is a helper for uploading pyramid outputs to Google Drive.

## Image configurations (with / without background)

Notebooks 2–8 start with a configuration cell (`ACTIVE_CONFIG`) that must match the one used for pRF sampling
(`1_nsd_prf_sampling_from_pyramid.ipynb`):

| `ACTIVE_CONFIG` | pRF samples | results |
|---|---|---|
| `256_no_background` | `V1_Drift/prfsample_expand` | `V1_Drift/repDrift_expand` |
| `256_with_background` | `V1_Drift/prfsample_expand_with_background` | `V1_Drift/repDrift_expand_with_background` |
| `256_no_background_6levels` | `V1_Drift/prfsample_expand_6levels` | `V1_Drift/repDrift_expand_6levels` |

All paths are built from `PRF_ROOT` / `RES_ROOT`, so the two configurations never read or overwrite each other's
files; figures from notebook 7 go to `V1_Drift/plots/..._with_background` for the background configuration.
The regression (notebook 2) stops if a pRF-sampling file's `backgroundSize` attribute does not match `ACTIVE_CONFIG`.
`256_no_background_6levels` is the six-level control (six spatial-frequency levels, 26 predictors).
