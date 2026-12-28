# Representational drift in human visual cortex (V1–hV4)

Analysis code for the MSc thesis *Representational Drift across Models and Regions in the Human Visual Cortex* (Amit Yelin, Bar-Ilan University, 2026; supervisor: Dr. Zvi N. Roth).

The thesis asks whether the representational drift that Roth and Merriam (2023) found in human V1 also occurs in V2, V3 and hV4, at which level it appears (single voxels, population responses, representational geometry), and whether it depends on the feature space used to model the responses. It uses the first 30 sessions of the Natural Scenes Dataset (NSD; Allen et al., 2022) and two encoding models:

- **SP** — a steerable-pyramid model of orientation and spatial-frequency filter outputs (18 predictors), as in Roth and Merriam (2023);
- **TS** — the texture-statistics model of Henderson et al. (2023), reduced to 58 predictors (49 lower-order statistics and the first principal component of each of the nine higher-order groups).

Each model is fitted separately to every session (OLS) and tested on every other session; drift is the correlation between a cross-session measure and session lag, tested with session-order permutations.

## Repository structure

| Folder | Contents |
|---|---|
| `SP_Model/` | Steerable-pyramid pipeline, notebooks 0–8 in order: features, pRF pooling, session-wise regression, permutations, simulated population responses, whole-data validation (see `SP_Model/README.md`) |
| `TS_Model/` | Texture-statistics model: `texturemodel/` is a modified copy of the code of Henderson et al. (2023); `notebooks/` holds fitting, PCA, diagnostics and population simulation (see `TS_Model/README.md`) |
| `analysis/` | Cross-model analyses (single-voxel drift, population and RDM drift with matched voxel counts) |
| `figures/` | One notebook per thesis section; all import `figlib.py` (see `figures/README.md`) |
| `nsd/` | NSD experiment-design and ROI files used by the code |

## Data

NSD data are not distributed here. They are available at <http://naturalscenesdataset.org> after agreeing to the NSD terms of use. The notebooks were run in Google Colab with the data on Google Drive; paths are set at the top of each notebook and must be changed for another environment. Feature extraction and the session-wise fits need substantial storage and compute.

## Reproducing the thesis figures

1. Run the SP pipeline (`SP_Model/`, notebooks 0–6 and 8) and the TS pipeline (`TS_Model/`, see its README).
2. Run `figures/F0_check_inputs.ipynb` to confirm that all inputs exist.
3. Run the figure notebooks `figures/F1`–`F9`.

## References

- Allen, E. J., et al. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. *Nature Neuroscience, 25*, 116–126. https://doi.org/10.1038/s41593-021-00962-x
- Henderson, M. M., Tarr, M. J., & Wehbe, L. (2023). A texture statistics encoding model reveals hierarchical feature selectivity across human visual cortex. *Journal of Neuroscience, 43*(22), 4144–4161. https://doi.org/10.1523/JNEUROSCI.1822-22.2023 — original code: <https://github.com/mmhenderson/texturemodel>
- Roth, Z. N., & Merriam, E. P. (2023). Representations in human primary visual cortex drift over time. *Nature Communications, 14*, 4422. https://doi.org/10.1038/s41467-023-40144-w
