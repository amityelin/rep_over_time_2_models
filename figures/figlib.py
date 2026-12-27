import textwrap
"""figlib: shared code for the thesis figure notebooks (figures/F*.ipynb).

Everything that must be identical across figures lives here: paths, palette and text sizes, statistics
(drift r, session-order permutations, FDR, between-ROI tests), data loaders with caching, saving
(PNG + PDF + CSV of plotted numbers + JSON of configuration and statistics), and the shared figure layouts.
Each notebook: pulls this repo, mounts Drive, `import figlib as fl; from figlib import *`, then fl.set_section("F4_...").
Change settings with fl.<NAME> = value (e.g. fl.RECOMPUTE = True), not with a bare assignment.
"""
# ==== Configuration ====
import os, glob, json, pickle, time, warnings
import numpy as np, h5py, matplotlib as mpl, matplotlib.pyplot as plt
import pandas as pd
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---- inputs (read-only) ----
FITS     = "/content/drive/MyDrive/V2_drift/texturemodel/model_fits/"             # TS fits (whole-data + FAST_CROSS_SESSION)
ROIS_DIR = "/content/drive/MyDrive/V2_drift/nsd/rois/"                            # Henderson ROI info + noise ceilings
NSD      = "/content/drive/MyDrive/V1_Drift/NSD/"                                 # prf-visualrois, pRF R2
SP_SESS  = "/content/drive/MyDrive/V1_Drift/repDrift_expand/"                     # SP session-wise + permPop (+ matchVox/)
SP_WHOLE = SP_SESS + "wholedata/"
SP_SESS_6LEV = "/content/drive/MyDrive/V1_Drift/repDrift_expand_6levels/"              # SP control: 4 ori x 6 SF
SP_SESS_BG   = "/content/drive/MyDrive/V1_Drift/repDrift_expand_with_background/"     # SP control: image on gray background                                                 # SP whole-data fits
TS_POP   = "/content/drive/MyDrive/V2_drift/texturemodel/drift_results/population_permutations/"  # TS permPop
TS_EXCL  = "exclAbs100/"   # TS voxels with |simulated response| > 100% excluded (save_perm_pop_TS EXCL_ABS_PCT); "" = none

# ---- outputs ----
FIG_ROOT = "/content/drive/MyDrive/V1_Drift/thesis_figures/"  # one subfolder per notebook (set_section); PNG 300 dpi + PDF + CSV + JSON
OUT   = FIG_ROOT                                                # current output folder (set by set_section)
CACHE = FIG_ROOT + "cache/"                                     # computed summaries shared by all notebooks; delete a file to recompute it

def set_section(name):
    """Send this notebook's figures to FIG_ROOT/<name>/."""
    global OUT
    OUT = FIG_ROOT + name + "/"; os.makedirs(OUT, exist_ok=True); print("figures ->", OUT)

# ---- analysis settings (final configuration) ----
ROIS     = ["V1", "V2", "V3", "hV4"]
CODES    = {"V1": [1, 2], "V2": [3, 4], "V3": [5, 6], "hV4": [7]}
SP_VREG  = {"V1": 1, "V2": 2, "V3": 3, "hV4": 4}
SUBJECTS = list(range(1, 9))
NSESS, NPERM, MATCH_SEED = 30, 1000, 0
TS_TAG   = "k1"                                               # TS configuration: 49 LL + 1 PC per HL group (58 predictors)
TS_PRF   = "nsd_size_grid5"                                        # TS pRF matching: "nsd_grid5" (sigma = size*sqrt(n), old) or "nsd_size_grid5" (sigma = size; switch when all 32 refits are done, log #66)
TS_POP_SUFFIX = "" if TS_PRF == "nsd_grid5" else "_nsdsize"   # TS population files of the new pRF matching (simulate_population_TS / save_perm_pop_TS, PRF_MODEL)
SP_POP_ZSTR = ""                                              # normalization used for SP notebook 6 runs ("" = raw)

# ---- style: one colour per model, used in every figure (validated palette, CVD-safe) ----
# Neutral palette: SP black, TS blue; controls and references in greys and lighter blues.
# Markers carry identity as well as colour (SP circle, TS square; other series o, s, D, ^ by position).
COL = {"SP": "#B2182B", "TS": "#0072B2",                                                   # models: SP deep red, TS blue, in EVERY figure
       "Henderson": "#8c8c8c", "TS_herpRF": "#56B4E9",                                     # validation figure only (TS variants: grey / light blue)
       "SP 6 levels": "#67001F", "SP background": "#8c8c8c", "SP matched voxels": "#E3828C", # SP-control figure only (SP variants: light red / grey)
       "SP zeroMean": "#E3828C", "SP equalStd": "#8c8c8c"}                                   # normalization figure only
MARK = {"SP": "o", "TS": "s", "SP 6 levels": "D"}                                   # other series: o, s, ^, D by position
LABEL = {"SP": "Steerable pyramid (SP), 18 predictors", "TS": "Texture statistics (TS), 58 predictors",
         "SP 6 levels": "SP, 6 spatial-frequency levels (26 predictors)"}   # legends: words a new reader understands
mpl.rcParams.update({
    # Text sizes for a 6.3-inch figure: nothing below 8 pt; titles bold.
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "figure.titlesize": 11, "figure.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.6,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#222222", "text.color": "#222222", "savefig.dpi": 300, "pdf.fonttype": 42,
})
W_FULL = 6.3                                                    # inches, A4 text width (16 cm)



# ==== Shared helpers: statistics, saving, small plotting utilities ====
lag = np.abs(np.subtract.outer(np.arange(NSESS), np.arange(NSESS))); OFF = lag > 0
_rng = np.random.default_rng(0); PERMS = [_rng.permutation(NSESS) for _ in range(NPERM)]

def lag_corr(G):
    """Roth & Merriam: Pearson r between a session x session matrix and session lag (off-diagonal entries)."""
    return np.corrcoef(G[OFF], lag[OFF])[0, 1]

def lag_curve(G):
    return np.array([np.nanmean(G[lag == d]) for d in range(1, NSESS)])

def group_test(Gs, sign):
    """Drift strength per subject (sign * r; positive = more drift), group mean, one-sided permutation p
    (session order permuted identically for all subjects)."""
    subj = np.array([sign * lag_corr(G) for G in Gs])
    null = np.array([np.mean([sign * lag_corr(G[np.ix_(p, p)]) for G in Gs]) for p in PERMS])
    obs = subj.mean()
    return dict(subj=subj, mean=obs, p=(np.sum(null >= obs) + 1) / (len(null) + 1))

def fdr_bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."

def sem(a, axis=0):
    a = np.asarray(a, float); return np.nanstd(a, axis=axis, ddof=1) / np.sqrt(np.sum(np.isfinite(a), axis=axis))

SHOW_TITLES = False                                             # figure titles live in the thesis captions, not in the images

def _drop_titles(fig):
    """Remove the figure title (suptitle, or a bold >= 11.5 pt centred text at the very top) before saving; the bounding
    box is tight, so the freed space is cropped. Block headers and smaller subtitles stay."""
    if getattr(fig, "_keep_title", False): return                          # drift and control figures keep a title naming level and measure
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove(); fig._suptitle = None
    for t in list(fig.texts):
        x, y = t.get_position()
        if t.get_fontsize() >= 11.5 and t.get_fontweight() in ("bold", 700) and y >= 0.975 and t.get_ha() == "center":
            t.remove()

def save_fig(fig, name, meta, rows):
    """PNG (300 dpi) + PDF + CSV of every plotted number + JSON with the full configuration (traceability)."""
    os.makedirs(OUT, exist_ok=True)
    if not SHOW_TITLES: _drop_titles(fig)
    for ax_ in fig.axes:                                                     # every default numeric axis: no trailing zeros (0.30 -> 0.3), real minus
        for a_ in (ax_.xaxis, ax_.yaxis):
            if type(a_.get_major_formatter()) is mpl.ticker.ScalarFormatter and a_.get_scale() == "linear":
                a_.set_major_formatter(TICKFMT)
    fig.savefig(OUT + name + ".png", bbox_inches="tight"); fig.savefig(OUT + name + ".pdf", bbox_inches="tight")
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))          # union of columns (rows of different panels)
        import csv                                                       # quoted fields: model names contain commas
        with open(OUT + name + ".csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(keys)
            for r in rows: w.writerow([r.get(k, "") for k in keys])
    meta = dict(meta, created=time.strftime("%Y-%m-%d %H:%M"), subjects=SUBJECTS, rois=ROIS)
    with open(OUT + name + ".json", "w") as f: json.dump(meta, f, indent=1, default=str)
    print("saved:", OUT + name + ".{png,pdf,csv,json}")

def bars_with_subjects(ax, xs, values_by_series, colors, labels, width=None, hatch=None):
    """Bar = mean across subjects, error bar = SEM, dots = subjects (no colour-only identity: legend + labels)."""
    k = len(values_by_series); width = width or 0.8 / k
    for j, (vals, c, lab) in enumerate(zip(values_by_series, colors, labels)):
        pos = np.asarray(xs) + (j - (k - 1) / 2) * width
        mu = [np.nanmean(v) if v is not None else np.nan for v in vals]
        er = [sem(v) if v is not None else np.nan for v in vals]
        h_ = hatch[j] if isinstance(hatch, (list, tuple)) else hatch
        if h_:                                   # hatched series: white fill, stripes and outline in the series colour
            ax.bar(pos, mu, width * 0.88, facecolor="white", edgecolor=c, hatch=h_, linewidth=0.9, label=lab, zorder=2)
        else:
            ax.bar(pos, mu, width * 0.88, color=c, label=lab, edgecolor="white", linewidth=0.8, zorder=2)
        ax.errorbar(pos, mu, yerr=er, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=0, zorder=3)
        for p_, v in zip(pos, vals):
            if v is None: continue
            jit = np.linspace(-width * 0.22, width * 0.22, len(v))
            ax.plot(p_ + jit, v, "o", ms=2.6, mfc="white", mec="#444444", mew=0.6, zorder=4)
    ax.axhline(0, color="#444444", lw=0.6, zorder=1)
    ax.set_xticks(xs); ax.set_xticklabels(ROIS)
    return [np.asarray(xs) + (j - (k - 1) / 2) * width for j in range(k)]

RECOMPUTE = False      # True: ignore cached summaries (e.g. after new runs finished)

def cached(name, fn):
    # summaries computed with the old TS pRF matching keep their old names; new ones get a suffix, so nothing stale is loaded
    path = CACHE + name + ("" if TS_PRF == "nsd_grid5" else "_" + TS_PRF) + ".pkl"
    if os.path.exists(path) and not RECOMPUTE:
        with open(path, "rb") as f: print("loaded cache:", path); return pickle.load(f)
    out = fn()
    with open(path, "wb") as f: pickle.dump(out, f)
    return out


# ==== Data loaders (each result is cached in OUT/cache/) ====
import nibabel as nib

def flat(v): v = v[0] if isinstance(v, (list, tuple)) else v; return np.asarray(v).ravel().astype(int)
def col0(x): x = np.asarray(x); return x[:, 0] if x.ndim > 1 else x

# ---------- whole-data validation R2 (Henderson Fig. 3B voxels: NC > 0.01, no category-ROI overlap) ----------
def _my_fit(s, roi, folder, n_ok):
    for fn in sorted(glob.glob(FITS + f"S{s:02d}/" + folder.format(roi=roi) + "/*/all_fit_params.npy"),
                     key=os.path.getmtime, reverse=True):
        d = np.load(fn, allow_pickle=True).item()
        if n_ok(np.asarray(d["best_params"][1]).shape[1]): return dict(zip(flat(d["voxel_index"]), col0(d["val_r2"])))
def _her_fit(s, roi):
    fn = FITS + f"MAGGIES/S{s:02d}/all_fit_params.npy"
    if os.path.exists(fn):
        d = np.load(fn, allow_pickle=True).item(); return dict(zip(flat(d["voxel_index"]), col0(d["val_r2"])))
def _sp_fit(s, roi):
    fn = SP_WHOLE + f"SP_wholedata_sub{s}.npy"
    if os.path.exists(fn):
        d = np.load(fn, allow_pickle=True).item()[roi]; return dict(zip(d["voxel_index"], d["val_r2"]))
WHOLE_MODELS = {
    "Henderson et al. (2023), TS":      _her_fit,
    "TS, Henderson pRFs (validation)":  lambda s, r: _my_fit(s, r, "texture_pyramid_OLS_4ori_4sf_pcaHL_HendersonGroups_{roi}_pca95_use_henderson_grid5_pRFs", lambda n: n > 60),
    "TS, Henderson features, NSD pRFs": lambda s, r: _my_fit(s, r, "texture_pyramid_OLS_4ori_4sf_pcaHL_HendersonGroups_{roi}_pca95_use_" + TS_PRF + "_pRFs", lambda n: n > 60),
    "TS k1 (58), NSD pRFs":             lambda s, r: _my_fit(s, r, "texture_pyramid_OLS_4ori_4sf_pcaHL_HendersonGroups_{roi}_k1_use_" + TS_PRF + "_pRFs", lambda n: n == 58),
    "TS LL only (49), NSD pRFs":        lambda s, r: _my_fit(s, r, "texture_pyramid_OLS_4ori_4sf_pcaHL_HendersonGroups_{roi}_k1_LLonly_use_" + TS_PRF + "_pRFs", lambda n: n == 49),
    "SP (18), NSD pRFs":                _sp_fit,
}
def load_wholedata():
    out = {m: np.full((len(SUBJECTS), 4), np.nan) for m in WHOLE_MODELS}
    for si, s in enumerate(SUBJECTS):
        info = np.load(ROIS_DIR + f"S{s}_voxel_roi_info.npy", allow_pickle=True).item()
        vidx = flat(info["voxel_idx"]); nc = np.load(ROIS_DIR + f"S{s}_noise_ceiling_avgreps.npy") / 100
        ret, face, place, body = (np.asarray(info[k])[vidx] for k in ["roi_labels_retino", "roi_labels_face", "roi_labels_place", "roi_labels_body"])
        categ = np.isin(face, [2, 3]) | np.isin(place, [1, 2, 3]) | np.isin(body, [1])
        for ri, roi in enumerate(ROIS):
            sel = vidx[np.isin(ret, CODES[roi]) & ~categ & (nc > 0.01)]
            for m, load in WHOLE_MODELS.items():
                lk = load(s, roi)
                if lk is None: continue
                v = np.array([lk.get(x, np.nan) for x in sel], float)
                if not m.startswith("Henderson"): v[v < -1] = np.nan      # OLS-unstable voxels excluded (counted in the log)
                out[m][si, ri] = np.nanmean(v)
    return out

# ---------- single-voxel cross-session matrices (Roth & Merriam: pRF R2 > 0 voxels, median per session pair) ----------
def voxel_sets(s, match):
    ld = lambda f: nib.load(NSD + f"subj{s:02d}/func1pt8mm/{f}").get_fdata().ravel()
    vis, pr2 = ld("roi/prf-visualrois.nii.gz"), ld("prf_R2.nii.gz")   # NSD pRF R2 (R2.nii.gz is the GLM R2)
    goods = {roi: np.isin(vis, CODES[roi]) & (pr2 > 0) for roi in ROIS}
    if match:
        n_min = min(int(g.sum()) for g in goods.values())
        for ri, roi in enumerate(ROIS):
            idx = np.random.default_rng([MATCH_SEED, s, ri]).choice(np.flatnonzero(goods[roi]), n_min, replace=False)
            goods[roi] = np.zeros_like(goods[roi]); goods[roi][idx] = True
    return goods

def _ts_sv(s, roi, good):
    fns = glob.glob(FITS + f"S{s:02d}/FAST_CROSS_SESSION/S{s:02d}_{roi}_texture_pyramid_OLS_4ori_4sf_"
                    f"pcaHL_HendersonGroups_{roi}_{TS_TAG}_use_{TS_PRF}_pRFs_*cross_session.h5py")
    if not fns: return None
    with h5py.File(fns[0], "r") as f:
        keep = good[np.asarray(f["voxel_index"]).ravel()]
        return {k: np.nanmedian(np.asarray(f[k][:NSESS, :NSESS, :, 0])[:, :, keep], axis=2) for k in ["val_r2", "val_cc"]}

def _sp_sv(s, roi, good, z, folder=None):
    fn = (folder or SP_SESS) + f"regressPrfSplit_session_v{SP_VREG[roi]}_sub{s}{z}.pkl"
    if not os.path.exists(fn): return None
    with open(fn, "rb") as f: D = pickle.load(f)
    nsd = D["nsd"]; vi = np.concatenate([np.asarray(nsd["roiInd"][rn]).ravel() for rn in D["rois"]]); keep = good[vi]
    out = {}
    for key, name in [("r2oriSplit", "val_r2"), ("pearsonRori", "val_cc")]:
        M = np.concatenate([np.asarray(nsd[key][rn]) for rn in D["rois"]], axis=1)    # [data sess, vox, model sess]
        out[name] = np.nanmedian(M[:NSESS, keep, :NSESS], axis=1).T                  # -> [train, test]
    return out

SV_SOURCES = {   # all raw betas; SP controls only in Figure 5
    "SP": lambda s, r, g: _sp_sv(s, r, g, ""),
    "TS": _ts_sv,
    "SP 6 levels": lambda s, r, g: _sp_sv(s, r, g, "", SP_SESS_6LEV),
    "SP background": lambda s, r, g: _sp_sv(s, r, g, "", SP_SESS_BG),
    "SP zeroMean": lambda s, r, g: _sp_sv(s, r, g, "_zeroMean"),          # normalization figure (SP only)
    "SP equalStd": lambda s, r, g: _sp_sv(s, r, g, "_equalStd"),
}

def load_single_voxel(match):
    res = {}
    for s in SUBJECTS:
        goods = voxel_sets(s, match); print(f"single voxel, S{s}, matched={match}")
        for roi in ROIS:
            for m, fn in SV_SOURCES.items():
                d = fn(s, roi, goods[roi])
                if d is None: continue
                for k, v in d.items(): res.setdefault((m, roi, k), []).append(v)
    return {k: np.array(v) for k, v in res.items()}

# ---------- population / RDM drift (outputs of SP notebook 6 and TS save_perm_pop_TS) ----------
POP_MEASURES = {   # name: (file metric tag, matrix key, permutation key, similarity?)
    "Population response similarity": ("rdmCorrDist_cmpSpearman", "avgImgCorrMat", "imgCorrMatPerm", True),
    "RDM (1−r), Spearman":            ("rdmCorrDist_cmpSpearman", "betweenSessCorr", "betweenSessCorrPerm", True),
    "RDM (Euclidean), RMSE":          ("rdmEuclidean_cmpRMSE", "betweenSessCorr", "betweenSessCorrPerm", False),
    "RDM (1−r), RMSE":                ("rdmCorrDist_cmpRMSE", "betweenSessCorr", "betweenSessCorrPerm", False),
    "RDM (Euclidean), Spearman":      ("rdmEuclidean_cmpSpearman", "betweenSessCorr", "betweenSessCorrPerm", True),
}
def _pop_file(model, s, roi, tag, match, zstr=None, sp_folder=None):
    if model == "SP":
        z = SP_POP_ZSTR if zstr is None else zstr
        return (sp_folder or SP_SESS) + ("matchVox/" if match else "") + f"permPop_N{NPERM}_v{SP_VREG[roi]}_sub{s}{z}_{tag}.npz", "Ori"
    return TS_POP + TS_EXCL + ("matchVox/" if match else "") + f"permPop_TS_{TS_TAG}{TS_POP_SUFFIX}_raw_N{NPERM}_S{s:02d}_{roi}_{tag}.npz", ""

def load_population(match, models=("SP", "TS"), sp_zstr=None, label=None, sp_folder=None):
    """Per model x measure x ROI: per-subject matrices (no permutations needed: the group test re-permutes).
    The matched-voxel-count control is run for SP only: load_population(True, models=("SP",))."""
    res, missing = {}, []
    for model in models:
        for meas, (tag, key, pkey, is_sim) in POP_MEASURES.items():
            for roi in ROIS:
                Ms = []
                for s in SUBJECTS:
                    fn, suf = _pop_file(model, s, roi, tag, match, sp_zstr, sp_folder)
                    if not os.path.exists(fn): missing.append(os.path.basename(fn)); continue
                    with np.load(fn, allow_pickle=True) as d: Ms.append(np.asarray(d[key + suf], float))
                if Ms: res[(label or model, meas, roi)] = np.array(Ms)
    if missing: print(f"population, matched={match}: {len(missing)} files missing, e.g. {missing[:3]}")
    return res


# ==== Figure functions ====
from matplotlib.ticker import MaxNLocator

def _fig_legend(fig, models, colors, labels, y=1.0):
    handles = [plt.Line2D([], [], color=colors[m], lw=2.2) for m in models]
    fig.legend(handles, [labels[m] for m in models], loc="lower center", ncol=len(models),
               bbox_to_anchor=(0.5, y), fontsize=9, handlelength=1.8, columnspacing=1.6)

def _tick(v, _=None):
    """Axis tick label: full precision of the tick, no trailing zeros, real minus (0.30 -> 0.3, -0.045 -> −0.045)."""
    if abs(v) < 1e-12: return "0"
    t = f"{v:.6f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:.0f}"   # 6 decimals: 0.00025 stays 0.00025, not 0.0003
    return t.replace("-", "−")
TICKFMT = mpl.ticker.FuncFormatter(_tick)

def model_base(m):
    """Base model of a series name ('TS…' -> TS, everything else -> SP)."""
    return "TS" if str(m).startswith("TS") else "SP"

def model_ramp(m):
    """Region shades of a model colour: V1 darkest -> hV4 lightest (as in Fig. S4)."""
    c = np.array(mpl.colors.to_rgb(COL[model_base(m)])); k, w = np.zeros(3), np.ones(3)
    return {"V1": mpl.colors.to_hex(0.65 * c + 0.35 * k), "V2": mpl.colors.to_hex(c),
            "V3": mpl.colors.to_hex(0.75 * c + 0.25 * w), "hV4": mpl.colors.to_hex(0.5 * c + 0.5 * w)}

def _cmap_grey_diag(name="viridis"):
    cm = mpl.colormaps[name].copy(); cm.set_bad("#d9d9d9"); return cm          # diagonal (NaN) in grey, as in Fig. 2

def _lag_axes(ax, title=None, ylabel=None):
    ax.set_xlim(0.5, NSESS - 0.5); ax.set_xticks([1, 10, 20, 29])
    ax.yaxis.set_major_locator(MaxNLocator(4))
    if title: ax.set_title(title)
    if ylabel: ax.set_ylabel(ylabel)

def _curve(ax, Gs, color, label):
    C = np.array([lag_curve(G) for G in Gs]); x = np.arange(1, NSESS)
    mu, se = np.nanmean(C, 0), sem(C)
    ax.fill_between(x, mu - se, mu + se, color=color, alpha=0.18, lw=0)
    ax.plot(x, mu, color=color, label=label)
    return mu, se

PANEL_FS = 12                                                   # panel letters (A, B, ...): bold, 12 pt

def _panel_label(ax, s):
    label_panels(ax.figure, [(ax, s)])

def label_panels(fig, pairs, pad_pt=3, align=False, above=False):
    """Bold panel letters (A, B, ...): each just left of the panel's full extent (tick labels, axis label, title and
    texts included), top-aligned with that extent. Call once the layout is final (after titles, before saving)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted(); pad = pad_pt * fig.dpi / 72
    pairs = [(ax, s) for ax, s in pairs if ax is not None and s]
    tbs = [ax.get_tightbbox(r) for ax, _ in pairs]
    ytop = max((tb.y1 for tb in tbs), default=0)                             # align=True: one height for a row of panels
    for (ax, s), tb in zip(pairs, tbs):
        if above:                                                            # above the panel's extent, left-aligned with it (dense layouts)
            x, y = inv.transform((tb.x0, (ytop if align else tb.y1) + pad))
            fig.text(x, y, s, ha="left", va="bottom", fontsize=PANEL_FS, fontweight="bold", color="#111111")
        else:
            x, y = inv.transform((tb.x0 - pad, ytop if align else tb.y1))
            fig.text(x, y, s, ha="right", va="top", fontsize=PANEL_FS, fontweight="bold", color="#111111")

def fmt_p(p, n_perm=1000):
    """'p ≤ 0.001' at the permutation floor 1/(N+1), otherwise 'p = x'."""
    return f"p ≤ {1 / (n_perm + 1):.3f}" if np.isfinite(p) and p <= 1 / (n_perm + 1) + 1e-12 else f"p = {p:.2g}"

def _sig_text(ax, x, y, txt):
    ax.text(x, y, txt, ha="center", va="bottom", fontsize=8.5, color="#222222")

# ---------- Figure 2: whole-data validation R2, SP vs TS ----------
def figure1(W):
    fig, (ax, axg) = plt.subplots(1, 2, figsize=(W_FULL, 2.9), gridspec_kw=dict(width_ratios=[2, 1], wspace=0.35))
    series = [("SP (18), NSD pRFs", COL["SP"], LABEL["SP"]),
              ("TS LL only (49), NSD pRFs", COL["TS"], "Texture statistics (TS), 49 lower-order predictors only"),   # drawn hatched
              ("TS k1 (58), NSD pRFs", COL["TS"], LABEL["TS"])]
    series = [x for x in series if x[0] in W]
    xs = np.arange(4)
    pos = bars_with_subjects(ax, xs, [[W[m][:, ri] for ri in range(4)] for m, _, _ in series],
                             [c for _, c, _ in series], [l for _, _, l in series],
                             hatch=["////" if m.startswith("TS LL") else None for m, _, _ in series])   # TS 49: TS blue, hatched
    her = W.get("Henderson et al. (2023), TS")
    if her is not None and np.isfinite(her).any():                          # published reference, same voxels
        for ri in range(4):
            ax.plot([xs[ri] - 0.38, xs[ri] + 0.38], [np.nanmean(her[:, ri])] * 2, color="#222222", lw=1.0, ls=(0, (3, 2)), zorder=5)
        ax.plot([], [], color="#222222", lw=1.0, ls=(0, (3, 2)), label="Henderson et al. (2023), texture model, ridge regression, Henderson's pRFs (published)")
    rows, ps = [], []
    for ri, roi in enumerate(ROIS):
        a, b = W["TS k1 (58), NSD pRFs"][:, ri], W["SP (18), NSD pRFs"][:, ri]; ok = np.isfinite(a) & np.isfinite(b)
        from scipy.stats import wilcoxon
        p = wilcoxon(a[ok] - b[ok]).pvalue if ok.sum() > 5 else np.nan; ps.append(p)
        for m in W: rows.append(dict(model=m, roi=roi, mean=np.nanmean(W[m][:, ri]), sem=sem(W[m][:, ri]),
                                     **{f"S{s}": W[m][si, ri] for si, s in enumerate(SUBJECTS)}))
    q = fdr_bh(ps)
    top = np.nanmax([W[m] for m in W if not m.startswith("TS, H")]) * 1.06
    for ri in range(4): _sig_text(ax, xs[ri], top, stars(q[ri]) if np.isfinite(q[ri]) else "")
    ax.set_ylabel("validation R² (whole-data fit)"); ax.set_ylim(0, top * 1.12)
    h_, l_ = ax.get_legend_handles_labels(); order = [l_.index(x) for x in [LABEL["SP"], "Texture statistics (TS), 49 lower-order predictors only", LABEL["TS"], "Henderson et al. (2023), texture model, ridge regression, Henderson's pRFs (published)"] if x in l_]
    ax.legend([h_[i] for i in order], [l_[i] for i in order], loc="upper left", bbox_to_anchor=(-0.12, -0.12), ncol=1, fontsize=8.5, frameon=False, handlelength=1.6)   # left-aligned with the panel, runs under the right panel
    ax.set_title("Validation R² (stars: TS 58 vs SP)", fontsize=9.5)
    # right: TS with vs without its 9 higher-order predictors (same voxels and pRFs; only the higher-order PCs differ)
    from scipy.stats import page_trend_test
    C = 100 * (W["TS k1 (58), NSD pRFs"] - W["TS LL only (49), NSD pRFs"]) / W["TS LL only (49), NSD pRFs"]
    bars_with_subjects(axg, np.arange(4), [[C[:, ri] for ri in range(4)]], [COL["TS"]], ["TS, higher-order gain"])
    from scipy.stats import wilcoxon
    pg_ = [wilcoxon(C[:, ri][np.isfinite(C[:, ri])]).pvalue for ri in range(4)]; qg = fdr_bh(pg_)
    topg = np.nanmax(C) * 1.08
    for ri in range(4): _sig_text(axg, ri, topg, stars(qg[ri]))
    Ck = C[np.all(np.isfinite(C), 1)]; page_g = page_trend_test(Ck, predicted_ranks=[1, 2, 3, 4]).pvalue
    axg.set_ylim(0, topg * 1.45); axg.set_ylabel("R² gain of TS 58 over TS 49\n(% of the TS 49 R²)")
    axg.text(0.04, 0.97, ("increase V1 → hV4: " + ("p < 0.001" if page_g < 0.001 else f"p = {page_g:.2g}")), transform=axg.transAxes, ha="left", va="top", fontsize=7.5)
    axg.set_title("TS: higher-order gain", fontsize=9.5)
    fig.tight_layout(); fig.suptitle("Model fit on the whole dataset", y=1.04, fontsize=12, fontweight="bold")
    rows += [dict(model="TS higher-order gain (%)", roi=roi, mean=np.nanmean(C[:, ri]), sem=sem(C[:, ri]),
                  **{f"S{s}": C[si, ri] for si, s in enumerate(SUBJECTS)}) for ri, roi in enumerate(ROIS)]
    meta = dict(figure="Whole-data validation R2, SP vs TS",
                voxels="Henderson Fig. 3B rule: ROI voxels with noise ceiling > 0.01, category-ROI overlap removed; OLS voxels with R2 < -1 excluded",
                fit="all sessions, averaged repetitions, validation on shared-1000 images, OLS, NSD pRFs (TS: aligned to grid 5)",
                test="paired Wilcoxon TS vs SP per ROI across subjects, FDR-BH over 4 ROIs", q_TS_vs_SP=dict(zip(ROIS, q)),
                higher_order_gain=dict(definition="100 x (TS 58 - TS 49 lower-order only) / TS 49, same voxels and pRFs",
                                       test="Wilcoxon vs 0 per ROI, FDR-BH; Page trend V1 < V2 < V3 < hV4", q=dict(zip(ROIS, qg)), page_p=page_g,
                                       mean=dict(zip(ROIS, np.nanmean(C, 0)))))
    label_panels(fig, [(ax, "A"), (axg, "B")], align=True)
    save_fig(fig, "wholedata_fit_SP_TS_and_higher_order_gain", meta, rows); plt.show()
    print("TS vs SP, FDR q per ROI:", {r: round(float(v), 4) for r, v in zip(ROIS, q)})

def figure1_validation(W):
    """Implementation check against Henderson et al. (2023): from her published model to ours, one change per bar.
    The % change of each step (per subject; Wilcoxon vs 0, FDR over steps x ROIs) is printed for the caption, not drawn."""
    V3COL = "#009E73"                                   # bar 3 (and step 2 -> 3): green, so it is not confused with bar 4 (blue)
    series = [("Henderson et al. (2023), TS", COL["Henderson"], "1  Henderson et al. (2023), published: texture model, ridge regression, Henderson's pRFs"),
              ("TS, Henderson pRFs (validation)", COL["TS_herpRF"], "2  This study: same texture model, OLS regression, Henderson's pRFs"),
              ("TS, Henderson features, NSD pRFs", V3COL, "3  This study: same texture model, OLS regression, NSD pRFs"),
              ("TS k1 (58), NSD pRFs", COL["TS"], "4  This study: texture statistics (TS), 58 predictors, OLS regression, NSD pRFs"),
              ("SP (18), NSD pRFs", COL["SP"], "5  This study: steerable pyramid (SP), 18 predictors, OLS regression, NSD pRFs")]
    series = [x for x in series if x[0] in W]
    steps = [("Henderson et al. (2023), TS", "TS, Henderson pRFs (validation)", "1 → 2: ridge → OLS", COL["TS_herpRF"]),   # colour of the bar reached
             ("TS, Henderson pRFs (validation)", "TS, Henderson features, NSD pRFs", "2 → 3: Henderson's → NSD pRFs", V3COL),
             ("TS, Henderson features, NSD pRFs", "TS k1 (58), NSD pRFs", "3 → 4: higher-order PCA (95%) → 1 PC per group (58)", COL["TS"])]
    steps = [x for x in steps if x[0] in W and x[1] in W]
    fig = plt.figure(figsize=(W_FULL, 4.2))
    gs = fig.add_gridspec(1, 1, left=0.1, right=0.98, top=0.88, bottom=0.36)   # one full-width panel, legend below
    ax = fig.add_subplot(gs[0, 0])
    bars_with_subjects(ax, np.arange(4), [[W[m][:, ri] for ri in range(4)] for m, _, _ in series],
                       [c for _, c, _ in series], [l for _, _, l in series], width=0.17)
    ax.set_ylabel("validation R² (whole-data fit)")
    for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, -0.12), ncol=1, frameon=False)
    # % change of each step, per subject (reported in the caption and the text; no panel)
    dvals = [[100 * (W[b][:, ri] - W[a][:, ri]) / W[a][:, ri] for ri in range(4)] for a, b, _, _ in steps]
    from scipy.stats import wilcoxon                                         # each step vs 0: Wilcoxon across subjects, FDR over steps x ROIs
    pst = [wilcoxon(d[ri][np.isfinite(d[ri])]).pvalue if np.isfinite(d[ri]).sum() > 5 else np.nan for d in dvals for ri in range(4)]
    qst = np.array(fdr_bh(pst)).reshape(len(dvals), 4)
    fig.suptitle("Implementation check against Henderson et al. (2023)", fontsize=12, fontweight="bold", y=0.995)
    rows = [dict(model=m, roi=roi, mean=np.nanmean(W[m][:, ri]), sem=sem(W[m][:, ri]),
                 **{f"S{s}": W[m][si, ri] for si, s in enumerate(SUBJECTS)}) for m in W for ri, roi in enumerate(ROIS)]
    rows += [dict(model=f"step {l} (%)", roi=roi, mean=np.nanmean(d[ri]), sem=sem(d[ri]),
                  **{f"S{s}": d[ri][si] for si, s in enumerate(SUBJECTS)}) for (_, _, l, _), d in zip(steps, dvals) for ri, roi in enumerate(ROIS)]
    for m, _, _ in series: print(m, {roi: round(float(np.nanmean(W[m][:, ri])), 3) for ri, roi in enumerate(ROIS)})
    for k_, ((_, _, l, _), d) in enumerate(zip(steps, dvals)):
        print(l, {roi: f"{np.nanmean(d[ri]):+.1f}% (q={qst[k_, ri]:.3f}; {int(np.sum(d[ri] < 0))}/{int(np.isfinite(d[ri]).sum())} lower)" for ri, roi in enumerate(ROIS)})
    save_fig(fig, "FigS1_validation_Henderson", dict(figure="Implementation check against Henderson et al. (2023)",
             steps="not drawn: 100 x (bar k+1 - bar k) / bar k per subject; Wilcoxon vs 0 across subjects, FDR-BH over steps x ROIs; n subjects lower printed",
             q_steps={l: dict(zip(ROIS, map(float, qst[k_]))) for k_, (_, _, l, _) in enumerate(steps)}), rows); plt.show()


# ==================== Poster-layout figures (thesis Figs 3-7) ====================
# One row per measure:
#   [mean 30x30 session matrix, V1, SP] [same, TS] [change from lag 1, SP, by ROI] [same, TS] [drift strength across ROIs, SP vs TS]
ROI_COL = {"V1": "#000000", "V2": "#4d4d4d", "V3": "#858585", "hV4": "#b3b3b3"}   # ordered ROIs: grey ramp, dark -> light

def _drift_stats(get, models, key, sign):
    """Group permutation test per model x ROI, FDR-BH across the 4 ROIs within each model."""
    st = {}
    for m in models:
        res = {roi: group_test(get(m, key, roi), sign) for roi in ROIS if get(m, key, roi) is not None}
        q = fdr_bh([res[r]["p"] for r in res]) if res else []
        for (roi, r), qq in zip(res.items(), q): st[(m, roi)] = dict(r, q=qq)
    return st

def _matrix_panel(ax, Gs, title, cbar_label, axis_labels=True, names=("session", "session")):
    M = np.nanmean(Gs, 0).astype(float); np.fill_diagonal(M, np.nan)
    lo, hi = np.nanpercentile(M, [2, 98])
    im = ax.imshow(M, cmap=_cmap_grey_diag(), vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xticks([0, 29]); ax.set_xticklabels([1, 30]); ax.set_yticks([0, 29]); ax.set_yticklabels([1, 30])
    if axis_labels: ax.set_xlabel(names[0], labelpad=1); ax.set_ylabel(names[1], labelpad=1)
    ax.set_title(f"{title}\n{cbar_label}", fontsize=9.5, linespacing=1.2)
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=8, width=0.5, length=2)
    cb.set_ticks([lo, hi]); cb.ax.set_yticklabels(_short2(lo, hi)); cb.outline.set_linewidth(0.4)
    return M

def _delta_panel(ax, get, model, key, title, ylabel):
    rows = []
    for roi in ROIS:
        Gs = get(model, key, roi)
        if Gs is None: continue
        C = np.array([lag_curve(G) for G in Gs]); C = C - C[:, :1]          # change from lag 1, per subject
        mu, se = np.nanmean(C, 0), sem(C); x = np.arange(1, NSESS)
        cr = model_ramp(model)[roi]                                         # region shade of the model colour
        ax.fill_between(x, mu - se, mu + se, color=cr, alpha=0.15, lw=0)
        ax.plot(x, mu, color=cr, lw=1.3, label=roi)
        rows += [dict(model=model, measure=key, roi=roi, lag=int(l), delta_mean=m_, delta_sem=s_) for l, m_, s_ in zip(x, mu, se)]
    ax.axhline(0, color="#999999", lw=0.5, zorder=0)
    _lag_axes(ax, title=title, ylabel=ylabel); ax.set_xlabel("session lag", labelpad=1)
    return rows

def _roi_compare_panel(ax, st, series, colors, labels, ylabel="drift strength (r)", star_y=None):
    """Poster style: mean ± SEM per ROI, connected across ROIs; faint dots = subjects; stars = FDR-corrected group test."""
    k = len(series); off = np.linspace(-0.16, 0.16, k) if k <= 2 else np.linspace(-0.27, 0.27, k); xs = np.arange(len(ROIS))
    if k == 1: off = [0.0]
    mk = {m: MARK.get(m, "osD^v"[j % 5]) if k <= 2 else "osD^v"[j % 5] for j, m in enumerate(series)}
    rows, tops = [], []
    for j, m in enumerate(series):
        mu = np.array([st[(m, r)]["mean"] if (m, r) in st else np.nan for r in ROIS])
        se = np.array([sem(st[(m, r)]["subj"]) if (m, r) in st else np.nan for r in ROIS])
        for i, r in enumerate(ROIS):
            if (m, r) not in st: continue
            v = st[(m, r)]["subj"]
            ax.plot(np.full(len(v), xs[i] + off[j]), v, mk[m], ms=2.4, color=colors[m], alpha=0.35, mew=0, zorder=2)
            tops.append(np.nanmax(v))
            rows.append(dict(model=m, roi=r, drift_mean=st[(m, r)]["mean"], sem=sem(v), p=st[(m, r)]["p"], q_fdr=st[(m, r)]["q"], n=len(v),
                             **{f"S{SUBJECTS[si]}": vv for si, vv in enumerate(v)}))
        ax.errorbar(xs + off[j], mu, yerr=se, color=colors[m], lw=1.4, marker=mk[m], ms=4.5, capsize=0, elinewidth=1.1,
                    label=labels.get(m, m), zorder=3)
    # significance: one row per series above the data; stars in dark text, each row keyed by the series' own marker (colour only on marks)
    lo, hi = ax.get_ylim(); hi = max(hi, max(tops) if tops else hi)
    band = 0.12 * (hi - lo); ax.set_ylim(lo, hi + band * (k + 0.3))
    for j, m in enumerate(series):
        y = hi + band * (k - j - 0.35)
        ax.plot(-0.62, y, mk[m], ms=4, color=colors[m], clip_on=False, zorder=4)
        for i, r in enumerate(ROIS):
            if (m, r) in st:
                q = st[(m, r)]["q"]
                ax.text(xs[i], y, stars(q), ha="center", va="center", fontsize=8 if k <= 2 else 7.5, color="#222222")
    ax.axhline(0, color="#999999", lw=0.5, zorder=0)
    ax.set_xticks(xs); ax.set_xticklabels(ROIS); ax.set_xlim(-0.8, len(ROIS) - 0.5)
    ax.yaxis.set_major_locator(MaxNLocator(4)); ax.set_ylabel(ylabel); ax.ticklabel_format(axis="y", useOffset=False)
    return rows

def figure_rows(name, rows_spec, get, caption, models=("SP", "TS"), colors=None, labels=None, meta_extra=None,
                title=None, mat_names=("session", "session")):
    """rows_spec: list of dict(title, key, sim (bool), mat_label, delta_label)."""
    colors = colors or COL; labels = labels or LABEL
    n = len(rows_spec); H = 2.25 * n + 0.7; fig = plt.figure(figsize=(W_FULL * 1.25, H))
    gs = fig.add_gridspec(n, 8, width_ratios=[1, 0.3, 1, 0.9, 1.1, 1.1, 0.15, 1.7], wspace=0.45, hspace=1.0,
                          left=0.07, right=0.99, top=1 - 0.95 / H, bottom=0.4 / H)
    COLS = [0, 2, 4, 5, 7]                                     # columns 1, 3 and 6 are spacers
    all_rows, stats_out = [], {}
    for i, spec in enumerate(rows_spec):
        sign = -1.0 if spec["sim"] else 1.0
        st = _drift_stats(get, models, spec["key"], sign); stats_out[spec["title"]] = st
        axes = [fig.add_subplot(gs[i, j]) for j in COLS]
        for j, m in enumerate(models[:2]):
            Gs = get(m, spec["key"], "V1")
            if Gs is not None: _matrix_panel(axes[j], Gs, f"{m}, V1", spec["mat_label"], axis_labels=(j == 0), names=mat_names)
            else: axes[j].axis("off")
        shared = []
        for j, m in enumerate(models[:2]):
            all_rows += _delta_panel(axes[2 + j], get, m, spec["key"], m, spec["delta_label"] if j == 0 else None)
            shared.append(axes[2 + j])
        spans = [np.diff(a.get_ylim())[0] for a in shared]
        if len(shared) == 2 and max(spans) / max(min(spans), 1e-12) < 4:   # same y-scale only when the two models are on comparable scales
            lo = min(a.get_ylim()[0] for a in shared); hi = max(a.get_ylim()[1] for a in shared)
            for a in shared: a.set_ylim(lo, hi)
            shared[1].tick_params(labelleft=False)
        for a in shared: a.yaxis.set_major_formatter(TICKFMT)
        all_rows += [dict(r, measure=spec["title"]) for r in _roi_compare_panel(axes[4], st, list(models), colors, labels)]
        y_head = max(a.get_position().y1 for a in axes) + 0.36 / H
        fig.text(0.01, y_head, spec["title"], fontsize=10.5, fontweight="bold", va="bottom")   # row title (no panel letters)
    h, l = [], []
    for r in ROIS:                                            # column-major: row 1 = SP shades, row 2 = TS shades
        for m in models:
            h.append(plt.Line2D([], [], color=model_ramp(m)[r], lw=1.6, marker=MARK.get(m, "o"), ms=4)); l.append(f"{m}, {r}")
    fig.legend(h, l, loc="upper center", ncol=len(ROIS), bbox_to_anchor=(0.5, 0.0), fontsize=9, frameon=False, columnspacing=1.4)
    if title: fig.suptitle(title, fontsize=12, fontweight="bold", y=1 + 0.05 / H)
    meta = dict(figure=name, layout="per row: mean session matrix V1 (SP, TS) | change from lag 1 by ROI (SP, TS) | drift strength per ROI",
                drift="Pearson r(metric, session lag) over off-diagonal entries, sign so that positive = more drift; mean over subjects",
                test="group permutation test, 1000 session orders identical for all subjects, one-sided; FDR-BH over 4 ROIs per model",
                stats={t: {f"{m} {r}": dict(mean=v["mean"], p=v["p"], q=v["q"]) for (m, r), v in st.items()} for t, st in stats_out.items()},
                **(meta_extra or {}))
    save_fig(fig, name, meta, all_rows); plt.show(); print("Caption draft:", caption)
    return stats_out

def figure_series_grid(name, panels, series, colors, labels, caption, ncol=3, meta_extra=None, title=None):
    """Drift strength per ROI for several series (conditions) side by side. panels: list of (title, get, key, sim)."""
    nrow = int(np.ceil(len(panels) / ncol)); fig, axs = plt.subplots(nrow, ncol, figsize=(W_FULL, 2.0 * nrow + 0.3), squeeze=False)
    all_rows, stats_out = [], {}
    for ax, (ptitle, get, key, sim) in zip(axs.ravel(), panels):
        st = _drift_stats(get, series, key, -1.0 if sim else 1.0); stats_out[ptitle] = st
        all_rows += [dict(r, measure=ptitle) for r in _roi_compare_panel(ax, st, series, colors, labels)]
        ax.set_title(ptitle, fontsize=9.5)
    for ax in axs.ravel()[len(panels):]: ax.axis("off")
    for ax in axs[:, 1:].ravel(): ax.set_ylabel("")
    h = [plt.Line2D([], [], color=colors[m], lw=1.6, marker=(MARK.get(m, "o") if len(series) <= 2 else "osD^v"[j % 5]), ms=4.5)
         for j, m in enumerate(series)]
    plt.tight_layout()
    fig.legend(h, [labels.get(m, m) for m in series], loc="upper center", ncol=min(len(series), 2), bbox_to_anchor=(0.5, 0.0), frameon=False)
    if title: fig.suptitle(title, fontsize=12, fontweight="bold", y=1.04)
    meta = dict(figure=name, test="group permutation test (1000 session orders), FDR-BH over 4 ROIs per series",
                stats={t: {f"{m} {r}": dict(mean=v["mean"], p=v["p"], q=v["q"]) for (m, r), v in st.items()} for t, st in stats_out.items()},
                **(meta_extra or {}))
    save_fig(fig, name, meta, all_rows); plt.show(); print("Caption draft:", caption)
    return stats_out

# ---- data accessors ----
def sv_get(SV):   return lambda m, key, roi: SV.get((m, roi, key))
def pop_get(P):   return lambda m, key, roi: P.get((m, key, roi))

SV_ROWS = [dict(title="cvR²", key="val_r2", sim=True, mat_label="median cvR²", delta_label="Δ cvR² from lag 1"),
           dict(title="Pearson's r", key="val_cc", sim=True, mat_label="median r", delta_label="Δ r from lag 1")]
POP_ROWS = [dict(title="Population response similarity", key="Population response similarity", sim=True,
                 mat_label="similarity (r)", delta_label="Δ similarity from lag 1")]
RDM_ROWS = [dict(title="RDM 1−r, compared with Spearman", key="RDM (1−r), Spearman", sim=True, mat_label="Spearman ρ", delta_label="Δ ρ from lag 1"),
            dict(title="RDM Euclidean, compared with Spearman", key="RDM (Euclidean), Spearman", sim=True, mat_label="Spearman ρ", delta_label="Δ ρ from lag 1"),
            dict(title="RDM 1−r, compared with RMSE", key="RDM (1−r), RMSE", sim=False, mat_label="RMSE", delta_label="Δ RMSE from lag 1"),
            dict(title="RDM Euclidean, compared with RMSE", key="RDM (Euclidean), RMSE", sim=False, mat_label="RMSE", delta_label="Δ RMSE from lag 1")]

def fig3_single_voxel(SV):
    return figure_rows("Fig3_single_voxel_SP_vs_TS", SV_ROWS, sv_get(SV),
        "Single-voxel drift. Rows: cross-session cvR² and Pearson r. (A, B) Mean train × test session matrix in V1 "
        "(median over voxels with NSD pRF R² > 0, mean over 8 subjects). (C, D) Change from lag 1 as a function of session lag, "
        "per ROI (mean ± SEM across subjects). (E) Drift strength per ROI (correlation with lag, positive = more drift); "
        "points, mean ± SEM; faint dots, subjects; stars, group permutation test, FDR-corrected across ROIs.",
        meta_extra=dict(voxels="all ROI voxels with NSD pRF R2 > 0; median across voxels per session pair", betas="raw (single trials)"),
        title="Single-voxel drift in SP and TS", mat_names=("test session", "train session"))

def fig4_population(P):
    return figure_rows("Fig4_population_SP_vs_TS", POP_ROWS, pop_get(P),
        "Population response drift. (A, B) Mean session × session population response similarity in V1 (correlation across voxels of "
        "the simulated responses to the same image, averaged over 100 images; mean over 8 subjects). (C, D) Change from lag 1 per ROI. "
        "(E) Drift strength per ROI, SP vs TS. TS: voxels with simulated responses > 100% signal change excluded.",
        meta_extra=dict(voxels="all voxels; TS: |simulated response| > 100% excluded (exclAbs100)", images="100 simulated images"),
        title="Population drift in SP and TS")

def fig5_rdm(P):
    return figure_rows("Fig5_RDM_SP_vs_TS", RDM_ROWS, pop_get(P),
        "Representational geometry drift. Rows: the four RDM analyses (RDMs from 1−r or Euclidean distance; compared across sessions "
        "with Spearman correlation or RMSE). Columns as in Fig. 4. For RMSE, larger values mean more different RDMs, so drift is an increase.",
        meta_extra=dict(voxels="all voxels; TS: exclAbs100"), title="Representational-geometry drift in SP and TS")

def fig6_sp_controls(SV, SVm):
    """SP controls (single voxel): matched voxel count, 4 x 6 SF levels, images on a gray background."""
    D = dict(SV)
    for roi in ROIS:
        for k in ("val_r2", "val_cc"):
            if ("SP", roi, k) in SVm: D[("SP matched voxels", roi, k)] = SVm[("SP", roi, k)]
    series = [m for m in ["SP", "SP matched voxels", "SP 6 levels", "SP background"] if any((m, r, "val_r2") in D for r in ROIS)]
    n = {m: max(len(D[(m, r, "val_r2")]) for r in ROIS if (m, r, "val_r2") in D) for m in series}
    labels = {"SP": "SP, as in the main analysis (18 predictors)", "SP matched voxels": "SP, matched voxel count across regions",
              "SP 6 levels": "SP, 6 spatial-frequency levels (26 predictors)", "SP background": "SP, images on a gray background"}
    get = sv_get(D)
    return figure_series_grid("Fig6_SP_controls", [("cvR²", get, "val_r2", True), ("Pearson's r", get, "val_cc", True)],
        series, COL, labels, "Single-voxel drift strength for the SP model and its controls: matched voxel count (every ROI subsampled to the "
        "subject's smallest ROI), six spatial-frequency levels, and images on a gray background. Mean ± SEM; faint dots, subjects; "
        "stars, FDR-corrected group permutation test.", ncol=2, title="Single-voxel drift in the SP control analyses")

def fig7_normalization(SVn, Pn):
    """SP response normalization (raw, zeroMean, equalStd): single voxel, population and the four RDM analyses."""
    series = ["SP", "SP zeroMean", "SP equalStd"]
    labels = {"SP": "raw", "SP zeroMean": "session mean removed (zeroMean)", "SP equalStd": "variance equalized (equalStd)"}
    gp = pop_get(Pn)
    panels = [("Single voxel: cvR²", sv_get(SVn), "val_r2", True), ("Population similarity", gp, "Population response similarity", True)] + \
             [(r["title"].replace(", compared with", " /"), gp, r["key"], r["sim"]) for r in RDM_ROWS]
    return figure_series_grid("Fig7_SP_normalization", panels, series, COL, labels,
        "Drift strength under response normalization (SP model). Removing each voxel's session mean abolishes single-voxel and population "
        "drift and the rank-based 1−r RDM drift; Euclidean RDMs are unchanged by mean removal by construction. Mean ± SEM; faint dots, "
        "subjects; stars, FDR-corrected group permutation test.", ncol=3, title="Drift under response normalization (SP)")

def figS2_sp_matched(P, Pm):
    """Supplementary: SP population and RDM drift, all voxels vs matched voxel count."""
    D = dict(P)
    for (m, meas, roi), v in Pm.items():
        if m == "SP": D[("SP matched voxels", meas, roi)] = v
    gp = pop_get(D); series = ["SP", "SP matched voxels"]
    labels = {"SP": "all voxels", "SP matched voxels": "matched voxel count"}
    panels = [("Population similarity", gp, "Population response similarity", True)] + \
             [(r["title"].replace(", compared with", " /"), gp, r["key"], r["sim"]) for r in RDM_ROWS]
    return figure_series_grid("FigS2_SP_matched_population_RDM", panels, series, COL, labels,
        "SP population and RDM drift with all voxels and with every ROI subsampled to the subject's smallest ROI (one seeded draw).", ncol=3,
        title="SP population and RDM drift with matched voxel count")


# ==== Is there drift? One figure per measure x condition (per ROI), plus drift between ROIs ====
# Works for single voxel (SV dicts) and population / RDM (P dicts): get(model, key, roi) -> per-subject session x session matrices.
# Rows V1, V2, V3, hV4: mean session x session matrix | measure vs session lag | session-order permutation test.
# Bottom row: drift between ROIs, with only the comparisons that are valid across ROIs (see BETWEEN_ROI_NOTE).
from scipy.stats import friedmanchisquare, wilcoxon

BETWEEN_ROI_NOTE = (
    "Between-ROI comparison. (1) Drift strength r (correlation of the measure with session lag) is unit-free, so it can be "
    "compared across ROIs, but measurement noise lowers |r|: an ROI with less reliable responses shows a weaker r even with the "
    "same underlying drift. ROI differences in r therefore mean 'drift is easier to detect', not necessarily 'drift is faster'. "
    "(2) The raw slope (change in the measure per session) is in the units of the measure and depends on each ROI's fit level, "
    "so it is not compared across ROIs. (3) The relative slope (slope divided by the adjacent-session value, i.e. the fraction of "
    "the adjacent-session fit lost per session) is comparable across ROIs for Pearson r, which is positive; it is undefined for "
    "cvR2, whose median can be zero or negative. Tests: Friedman across the 4 ROIs (8 subjects); pairwise Wilcoxon signed-rank, "
    "FDR-BH over the 6 pairs (with 8 subjects the smallest possible two-sided p is 0.0078).")

# permuted lag matrices: G[p][:, p] against lag is the same as G against lag[q][:, q], q = inverse of p
_LAGP = np.array([lag[np.ix_(np.argsort(p), np.argsort(p))][OFF] for p in PERMS], float)
_LAGP = (_LAGP - _LAGP.mean(1, keepdims=True)) / _LAGP.std(1, keepdims=True)

def subject_nulls(Gs, sign):
    """Per-subject observed drift strength and its null (same 1000 session orders for every subject)."""
    obs, null = [], []
    for G in Gs:
        v = np.asarray(G, float)[OFF]
        if not np.all(np.isfinite(v)):                                      # rare: fall back to the explicit loop
            obs.append(sign * lag_corr(G)); null.append([sign * lag_corr(G[np.ix_(p, p)]) for p in PERMS]); continue
        z = (v - v.mean()) / v.std()
        obs.append(sign * np.corrcoef(v, lag[OFF])[0, 1]); null.append(sign * (_LAGP @ z) / len(z))
    return np.array(obs), np.array(null)                                    # (nsub,), (nsub, nperm)

def relative_slope(G):
    """Slope of the measure vs session lag divided by the mean adjacent-session (lag 1) value."""
    c = lag_curve(G); x = np.arange(1, NSESS)
    return np.polyfit(x, c, 1)[0] / c[0] if c[0] > 0 else np.nan

def _short(v):
    """Compact tick label with a real minus sign: 3600 -> '3600', -0.0083 -> '−0.01', 0.26 -> '0.26'."""
    t = f"{v:.0f}" if abs(v) >= 100 else (f"{v:.2f}" if abs(v) >= 0.01 else f"{v:.3f}")
    if "." in t: t = t.rstrip("0").rstrip(".")                               # 0.30 -> 0.3, 0.60 -> 0.6
    return t.replace("-", "−")

def _short2(lo, hi):
    """Colour-bar end labels with two significant digits (0.0149 -> '0.015', 0.0213 -> '0.021', 0.893 -> '0.89', 5807 -> '5807'),
    more if the two ends would print the same."""
    def f(v, sig):
        if abs(v) >= 100: t = f"{v:.0f}"
        else: t = np.format_float_positional(float(v), precision=sig, unique=False, fractional=False, trim="-")
        return t.replace("-", "−")
    for sig in range(2, 7):
        a, b = f(lo, sig), f(hi, sig)
        if a != b: break
    return [a, b]

def _pfmt(p):
    """0.1 -> '0.10', 0.047 -> '0.047', 0.0012 -> '0.0012' (two significant digits, trailing zero kept)."""
    return f"{p:.2f}" if p >= 0.095 else f"{p:.2g}"

def _p_text(p, nperm):
    return f"p < {1 / (nperm + 1):.3f}" if p <= 1 / (nperm + 1) else f"p = {p:.3f}"

def _drift_pre(get, model, key, sign):
    """Permutation statistics per ROI, and whether any ROI drifts (FDR across ROIs)."""
    rois = [r for r in ROIS if get(model, key, r) is not None]
    pre = {r: subject_nulls(np.asarray(get(model, key, r), float), sign) for r in rois}
    p_pre = [(np.sum(n_.mean(0) >= o_.mean()) + 1) / (n_.shape[1] + 1) for o_, n_ in pre.values()]
    return rois, pre, bool(rois) and bool(np.any(fdr_bh(p_pre) < 0.05))

def _drift_block(fig, gs, get, rois, pre, model, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, show_between_row,
                 roi_labels=True, ylabels=True, cols=(0, 1, 2), compact=False, letters=None, betw_spec=None, perm2=False, lag_title=True, letters_above=False, fs_scale=1.0):
    """Draw one model's per-ROI rows (matrix | measure vs lag | permutation test) into gs, plus the between-ROI row
    (only if this model drifts in some ROI; comparing drift across regions is meaningless otherwise, cf. Roth & Merriam Fig. 1F)."""
    rows, stats, subj_r, subj_rel, perm_axes = [], {}, {}, {}, {}
    top_ax = {}                                                              # first-row panels of each column type (panel letters)
    mcol = COL[model_base(model)]                                            # model colour on the data marks
    for i, roi in enumerate(rois):
        Gs = np.asarray(get(model, key, roi), float); nsub = len(Gs)
        obs, null = pre[roi]
        g_obs, g_null = obs.mean(), null.mean(0)
        p = (np.sum(g_null >= g_obs) + 1) / (len(g_null) + 1)
        p_sub = (np.sum(null >= obs[:, None], 1) + 1) / (null.shape[1] + 1)
        stats[roi] = dict(mean=g_obs, p=p, subj=obs, p_subj=p_sub, n_sig=int(np.sum(p_sub < 0.05)), nsub=nsub)
        subj_r[roi] = obs
        if allow_rel_slope: subj_rel[roi] = sign * np.array([relative_slope(G) for G in Gs])   # positive = drift (loss of similarity / growth of distance)
        # (a) matrix (cols[0] None: no matrix column; the ROI label goes on the lag panel)
        if cols[0] is None:
            pass
        else:
          ax = fig.add_subplot(gs[i, cols[0]]); M = Gs.mean(0); np.fill_diagonal(M, np.nan)
          lo, hi = np.nanpercentile(M, [2, 98]); im = ax.imshow(M, cmap=_cmap_grey_diag(), vmin=lo, vmax=hi, interpolation="nearest")
          if letters_above: ax.set_anchor("E")                               # classic landscape: matrix flush right, next to its colour bar
          ax.set_xticks([0, NSESS - 1]); ax.set_xticklabels([1, NSESS]); ax.set_yticks([0, NSESS - 1]); ax.set_yticklabels([1, NSESS])
          ax.set_xlabel(axis_labels[0] if i == len(rois) - 1 else "", labelpad=0)
          ax.set_ylabel(axis_labels[1] if (ylabels is True or (ylabels == "last" and i == len(rois) - 1)) else "", labelpad=0)
          for sp_ in ax.spines.values(): sp_.set_visible(False)
          cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_ticks([lo, hi])
          cb.ax.set_yticklabels(_short2(lo, hi)); cb.ax.tick_params(labelsize=7 if compact else 8 * fs_scale, length=2, pad=1); cb.outline.set_linewidth(0.4)
          if roi_labels: ax.text(-0.95 if compact else (-1.15 if perm2 else (-0.85 if ylabels == "last" else -0.62)), 0.5, roi, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=11 * fs_scale, fontweight="bold")
          if i == 0: ax.set_title(f"mean {measure_label}"); top_ax["mat"] = ax
        # (b) measure vs lag
        ax = fig.add_subplot(gs[i, cols[1]]); C = np.array([lag_curve(G) for G in Gs]); x = np.arange(1, NSESS)
        if i == 0: top_ax["lag"] = ax
        for c in C: ax.plot(x, c, color="#b5b5b5", lw=0.7, zorder=1)
        mu, se = C.mean(0), sem(C)
        ax.fill_between(x, mu - se, mu + se, color=mcol, alpha=0.25, lw=0, zorder=2)
        ax.plot(x, mu, color=mcol, lw=1.8, zorder=3)
        _lag_axes(ax); ax.yaxis.set_major_formatter(TICKFMT); ax.set_xlabel("session lag" if i == len(rois) - 1 else "", labelpad=0)
        if compact: ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10])); ax.set_xticks([1, 15, 29])   # round ticks: short labels
        if i == 0 and lag_title and not (compact and cols[0] is not None):               # side-by-side layout: no lag title (it ran into the r title; the axis says lag)
            ax.set_title(f"{measure_label} vs lag" if compact else f"{measure_label}\nvs session lag", fontsize=9 if compact else None)
        if cols[0] is None and roi_labels:
            ax.text(-0.9 if compact else -0.62, 0.5, roi, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=11 * fs_scale, fontweight="bold")
        rows += [dict(model=model, roi=roi, lag=int(l), mean=m_, sem=s_) for l, m_, s_ in zip(x, mu, se)]
        # (c) permutation test
        ax = fig.add_subplot(gs[i, cols[2]])
        if i == 0: top_ax["perm"] = ax
        ax.hist(g_null, bins=30, color="#c8c8c8", edgecolor="none")
        ax.axvline(g_obs, color=mcol, lw=2)
        ax.axvline(0, color="#999999", lw=0.5, zorder=0)
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlabel("drift strength (mean r)" if i == len(rois) - 1 else "", labelpad=0)
        lo_, hi_ = min(g_null.min(), g_obs, 0), max(g_null.max(), g_obs); pad = 0.08 * (hi_ - lo_)
        ax.set_xlim(lo_ - pad, hi_ + 2.5 * pad)                              # room right of the observed line
        ax.xaxis.set_major_locator(MaxNLocator(2 if (compact or perm2) else 3, symmetric=False)); ax.xaxis.set_major_formatter(TICKFMT)
        if compact or perm2: ax.set_xlabel("drift r" if i == len(rois) - 1 else "", labelpad=0)
        perm_axes[roi] = (ax, i)                                             # title (q) set after the FDR correction
    q = fdr_bh([stats[r]["p"] for r in rois])                                # FDR across ROIs
    for r, qq in zip(rois, q): stats[r]["q"] = qq
    for r, (ax_, i_) in perm_axes.items():                                   # p only (FDR q); r and subject counts in the JSON
        if perm2:                                                            # two short lines: r, then the FDR-corrected p (narrow panels)
            ax_.set_title(f"r = {stats[r]['mean']:.2f}".replace("-", "−") + "\n" + fmt_p(stats[r]["q"]), fontsize=8.5, linespacing=1.15)
        elif compact:
            q_ = stats[r]["q"]                                                 # one line: r and FDR-corrected significance (stars)
            ax_.set_title(f"r = {stats[r]['mean']:.2f}".replace("-", "−") + (stars(q_) if q_ < 0.05 else ", n.s."), fontsize=8.5)
        else:
            ax_.set_title(("permutation test\n" if i_ == 0 else "") + f"r = {stats[r]['mean']:.2f}, ".replace("-", "−") + fmt_p(stats[r]["q"]),
                          fontsize=(10 if i_ == 0 else 9.5) * fs_scale)                       # drift strength (group mean r) and its FDR-corrected p
    def _between(ax, vals, ylabel, title):                                   # ax None: statistics only (reported in the text / JSON)
        V = np.column_stack([vals[r] for r in rois]); xs = np.arange(len(rois))
        ok = np.all(np.isfinite(V), 1); out = dict(n=int(ok.sum()))
        if ax is None:
            if ok.sum() >= 3 and len(rois) >= 3:
                out["friedman_p"] = float(friedmanchisquare(*V[ok].T).pvalue)
                pairs = [(a, b) for a in range(len(rois)) for b in range(a + 1, len(rois))]
                pp = [float(wilcoxon(V[ok, a], V[ok, b]).pvalue) for a, b in pairs]
                out["pairs"] = {f"{rois[a]} vs {rois[b]}": dict(p=p_, q=float(q_)) for (a, b), p_, q_ in zip(pairs, pp, fdr_bh(pp))}
                out["mean"] = {r: float(np.nanmean(vals[r])) for r in rois}
            return out
        for v in V: ax.plot(xs, v, color="#c8c8c8", lw=0.8, marker="o", ms=2.5, zorder=1)
        ax.errorbar(xs, np.nanmean(V, 0), yerr=sem(V), color=mcol, lw=1.6, marker=MARK.get(model_base(model), "o"), ms=5,
                    capsize=0, zorder=3)                                     # mean ± SEM in the model colour; grey = subjects
        ax.axhline(0, color="#999999", lw=0.5, zorder=0)
        ax.set_xticks(xs); ax.set_xticklabels(rois); ax.set_xlim(-0.4, len(rois) - 0.6); ax.set_ylabel(ylabel); ax.set_title(title)
        ok = np.all(np.isfinite(V), 1); out = dict(n=int(ok.sum()))
        if ok.sum() >= 3 and len(rois) >= 3:
            out["friedman_p"] = float(friedmanchisquare(*V[ok].T).pvalue)
            pairs = [(a, b) for a in range(len(rois)) for b in range(a + 1, len(rois))]
            pp = [float(wilcoxon(V[ok, a], V[ok, b]).pvalue) for a, b in pairs]
            out["pairs"] = {f"{rois[a]} vs {rois[b]}": dict(p=p_, q=float(q_)) for (a, b), p_, q_ in zip(pairs, pp, fdr_bh(pp))}
            sig = sorted([((a, b), q_) for (a, b), q_ in zip(pairs, fdr_bh(pp))
                          if q_ < 0.05 and out['friedman_p'] < 0.05], key=lambda t: (t[0][1] - t[0][0], t[0][0]))
            lo_, hi_ = ax.get_ylim(); span = hi_ - lo_; step = 0.14 * span
            top = np.nanmax(V) + 0.08 * span
            for k_, ((a, b), q_) in enumerate(sig):                          # one level per bracket: pairs with FDR q < 0.05
                yb = top + k_ * step
                ax.plot([a, a, b, b], [yb - 0.03 * span, yb, yb, yb - 0.03 * span], color="#333333", lw=0.8, clip_on=False)
                ax.text((a + b) / 2, yb - 0.01 * span, stars(q_), ha="center", va="bottom", fontsize=8)
            ax.set_ylim(lo_, max(hi_, top + len(sig) * step))
            ax.set_title(f"By region\nFriedman p = {_pfmt(out['friedman_p'])}" if (compact or perm2) else f"{title}\nFriedman test, p = {_pfmt(out['friedman_p'])}", fontsize=8.5 if compact else 9.5 * fs_scale)
            print(f"   between regions ({model}): Friedman p = {out['friedman_p']:.3g}; " +
                  "; ".join(f"{k} p={v['p']:.3g} q={v['q']:.3g}" for k, v in out["pairs"].items()))
        return out
    if not has_drift:
        betw = dict(note="no ROI shows significant drift (FDR q >= 0.05 in all): between-ROI comparison not shown")
    else:   # figure: drift strength by region only; relative slope (positive measures) is tested and reported in the text / JSON
        if betw_spec is not None: top_ax["betw"] = fig.add_subplot(betw_spec)   # custom place (landscape layout: right of the rows)
        else:
            sub = gs[len(rois), :].subgridspec(1, 3, width_ratios=[0.5, 1, 0.5] if cols[0] is not None else [0.1, 1, 0.1])
            top_ax["betw"] = fig.add_subplot(sub[1])
        betw = dict(drift_r=_between(top_ax["betw"], subj_r, "drift strength (r)", "Drift strength by region"))
        if allow_rel_slope:
            betw["rel_slope_pct_per_session"] = _between(None, {r: 100 * v for r, v in subj_rel.items()}, None, None)
            rs = betw["rel_slope_pct_per_session"]
            if "friedman_p" in rs:
                print(f"   relative slope ({model}, % per session): " + ", ".join(f"{r} {v:.2f}" for r, v in rs["mean"].items()) +
                      f"; Friedman p = {rs['friedman_p']:.3g}; " + "; ".join(f"{k} p={v['p']:.3g} q={v['q']:.3g}" for k, v in rs["pairs"].items()))
    for r in rois:
        rows += [dict(model=model, roi=r, subject=SUBJECTS[si] if si < len(SUBJECTS) else si, drift_r=float(v),
                      rel_slope=float(subj_rel[r][si]) if allow_rel_slope else np.nan) for si, v in enumerate(subj_r[r])]
    if letters:                                                              # one letter per column type, in order: matrix, lag, permutation, between
        pl = list(zip([top_ax[k] for k in ("mat", "lag", "perm", "betw") if k in top_ax], letters))
        label_panels(fig, [p for p in pl if p[0] is not top_ax.get("betw")], align=True, above=compact or perm2 or letters_above)
        label_panels(fig, [p for p in pl if p[0] is top_ax.get("betw")], above=perm2)        # compact: left of the panel; landscape: above it
    meta = dict(per_roi={r: dict(mean=float(stats[r]["mean"]), p=float(stats[r]["p"]), q=float(stats[r]["q"]), n_sig_subjects=stats[r]["n_sig"],
                                 n=stats[r]["nsub"]) for r in rois}, between_roi=betw)
    return meta, rows, stats

_DRIFT_META = dict(drift="per subject: Pearson r between the off-diagonal session x session entries and session lag, sign so positive = more drift; group = mean over subjects",
                   test="one-sided session-order permutation test, 1000 orders identical for all subjects, p = (k+1)/(N+1); FDR-BH across ROIs; subject counts use the same test per subject",
                   between_roi_note=BETWEEN_ROI_NOTE)

def figure_drift_per_roi(name, get, model, key, measure_label, sign=-1.0, condition_label=None, allow_rel_slope=False,
                         axis_labels=("test session", "train session"), level=None):
    """One model: rows = ROIs (matrix | measure vs lag | permutation test); last row = drift between ROIs (if any ROI drifts)."""
    rois, pre, has_drift = _drift_pre(get, model, key, sign)
    if not rois: print(f"skip {name}: no data"); return None
    nrow = len(rois) + (1 if has_drift else 0); H = 1.75 * len(rois) + (2.6 if has_drift else 1.2)
    fig = plt.figure(figsize=(W_FULL, H))
    gs = fig.add_gridspec(nrow, 3, height_ratios=[1] * len(rois) + ([1.35] if has_drift else []), width_ratios=[1, 1.15, 1.15],
                          wspace=0.85, hspace=0.75, left=0.1, right=0.97, top=1 - 1.0 / H, bottom=0.45 / H)
    m, rows, stats = _drift_block(fig, gs, get, rois, pre, model, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, has_drift)
    fig.suptitle(f"{level + ', ' if level else ''}{condition_label or model}: {measure_label}", fontsize=12, fontweight="bold", y=1 - 0.08 / H)
    meta = dict(figure=name, model=model, measure=key, condition=condition_label, **_DRIFT_META, **m)
    save_fig(fig, name, meta, rows); plt.show()
    print(f"{name}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g} ({stats[r]['n_sig']}/{stats[r]['nsub']})" for r in rois))
    return meta

def figure_drift_per_roi_pair(name, get, models, key, measure_label, sign=-1.0, allow_rel_slope=False,
                              axis_labels=("test session", "train session"), level=None, title=None, show_matrix=True, width=None):
    """SP and TS side by side: each block = rows ROIs (matrix | measure vs lag | permutation test) + between-ROI row
    (shown for a model only if it drifts in some ROI). models: list of (model key, label)."""
    pres = {m: _drift_pre(get, m, key, sign) for m, _ in models}
    models = [(m, l) for m, l in models if pres[m][0]]
    if not models: print(f"skip {name}: no data"); return None
    nroi = max(len(pres[m][0]) for m, _ in models); any_drift = any(pres[m][2] for m, _ in models)
    nrow = nroi + (1 if any_drift else 0); H = 1.6 * nroi + (2.7 if any_drift else 1.0)
    fig = plt.figure(figsize=(width or W_FULL * 2.0, H))
    top_in = 1.15 if len(models) <= 2 else 1.45                            # two-line block headers need more room
    outer = fig.add_gridspec(1, len(models), wspace=0.1 if show_matrix else 0.3, left=0.05 if show_matrix else 0.06, right=0.99,
                             top=1 - top_in / H, bottom=0.4 / H)
    meta = dict(figure=name, measure=key, models=[l for _, l in models], **_DRIFT_META); rows = []
    for j, (m, lab) in enumerate(models):
        rois, pre, has_drift = pres[m]
        if show_matrix:
            gs = outer[0, j].subgridspec(nrow, 5, height_ratios=[1] * nroi + ([1.5] if any_drift else []),
                                         width_ratios=[1, 0.62, 1.15, 0.12, 1.0], wspace=0.05, hspace=0.75)   # spacers: room for colour bar + lag-axis labels
            cols_ = (0, 2, 4)
        else:                                                                # no matrix: lag curve | permutation test
            gs = outer[0, j].subgridspec(nrow, 3, height_ratios=[1] * nroi + ([1.5] if any_drift else []),
                                         width_ratios=[1.15, 0.1, 0.9], wspace=0.05, hspace=0.95)
            cols_ = (None, 0, 2)
        mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, any_drift,
                                     roi_labels=(j == 0), ylabels=(j == 0), cols=cols_)
        meta[lab] = mm; rows += rr
        bb = outer[0, j].get_position(fig)
        hdr = LABEL.get(m) or CTRL_HEADER.get(m, lab)
        if len(models) > 2: hdr = CTRL_HEADER2.get(m, textwrap.fill(hdr, 30))   # narrow blocks: header on two lines
        fig.text((bb.x0 + bb.x1) / 2, 1 - (0.58 if len(models) <= 2 else 0.95) / H, hdr, ha="center", va="bottom", fontsize=11.5 if len(models) <= 2 else 10.5, fontweight="bold")   # block header: full model name
        print(f"{name} {lab}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
    fig.suptitle(title or f"{level + ': ' if level else ''}{measure_label}", fontsize=13, fontweight="bold", y=1 - 0.02 / H)
    save_fig(fig, name, meta, rows); plt.show()
    return meta

PAGE_H = 9.4                                                    # inches: A4 text height (24.7 cm) minus room for a line of caption

def figure_drift_per_roi_stacked(name, get, models, key, measure_label, sign=-1.0, allow_rel_slope=False,
                                 axis_labels=("test session", "train session"), title=None, row_h=1.12, betw_h=1.75):
    """Print-size layout (16 cm wide): one image per model, each fitting on one A4 page, so a figure spans two pages
    (part 1 SP, part 2 TS; the caption goes under part 2). Each image = rows ROIs (matrix | measure vs lag |
    permutation test) + the between-ROI row (only if the model drifts in some ROI). Saved as <name>_part1, _part2, ...
    Same statistics as figure_drift_per_roi_pair; the JSON of each part holds that model's statistics."""
    pres = {m: _drift_pre(get, m, key, sign) for m, _ in models}
    models = [(m, l) for m, l in models if pres[m][0]]
    if not models: print(f"skip {name}: no data"); return None
    meta_all = dict(figure=name, measure=key, models=[l for _, l in models], layout="stacked, print size, one part per model")
    nlet = 0                                                                 # panel letters continue from part 1 to part 2
    for k, (m, lab) in enumerate(models):
        rois, pre, has_drift = pres[m]
        top_h, bot_h = 1.05, 0.5
        n_here = 3 + (1 if has_drift else 0); lets = "ABCDEFGHIJKL"[nlet:nlet + n_here]; nlet += n_here
        H = top_h + len(rois) * row_h + (betw_h if has_drift else 0.0) + bot_h
        if H > PAGE_H: print(f"   note: {name} part {k + 1} is {H:.1f} in tall (page {PAGE_H} in)")
        fig = plt.figure(figsize=(W_FULL, H))
        gs = fig.add_gridspec(len(rois) + (1 if has_drift else 0), 5,
                              height_ratios=[row_h] * len(rois) + ([betw_h] if has_drift else []),
                              width_ratios=[1, 0.95, 1.45, 0.2, 1.2], wspace=0.05, hspace=1.0,
                              left=0.17, right=0.985, top=1 - top_h / H, bottom=bot_h / H)
        fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1 - 0.08 / H, va="top")
        mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, has_drift,
                                     ylabels="last", cols=(0, 2, 4), letters=lets)
        part = f"Part {k + 1} of {len(models)}: " if len(models) > 1 else ""
        fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1 - 0.08 / H, va="top")
        fig.text(0.5, 1 - 0.42 / H, part + LABEL.get(m, lab), ha="center", va="top", fontsize=10, fontweight="bold", color=COL[model_base(m)])
        meta = dict(figure=f"{name}_part{k + 1}", measure=key, model=lab, layout="stacked, print size", **_DRIFT_META, **mm)
        save_fig(fig, f"{name}_part{k + 1}", meta, rr); plt.show()
        meta_all[lab] = mm
        print(f"{name} {lab}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
    return meta_all

def figure_drift_side_by_side(name, get, models, key, measure_label, sign=-1.0, allow_rel_slope=False,
                              axis_labels=("test session", "train session"), title=None, row_h=1.28, betw_h=1.7):
    """Main drift figure as ONE print-size image (16 cm wide, one A4 page): SP block | TS block, each = rows ROIs
    (matrix | measure vs lag | permutation test) + drift strength by region (if the model drifts). Compact labels:
    permutation result as 'r = 0.20***' (stars: FDR-corrected session-order permutation test; exact p in the JSON)."""
    pres = {m: _drift_pre(get, m, key, sign) for m, _ in models}
    models = [(m, l) for m, l in models if pres[m][0]]
    if not models: print(f"skip {name}: no data"); return None
    nroi = max(len(pres[m][0]) for m, _ in models); any_drift = any(pres[m][2] for m, _ in models)
    left_in, right_in, gap_in, top_in, bot_in = 0.42, 0.03, 0.3, 0.9, 0.42
    blk_w = (W_FULL - left_in - right_in - gap_in * (len(models) - 1)) / len(models)
    H = top_in + nroi * row_h + (betw_h if any_drift else 0) + bot_in
    if H > PAGE_H + 0.05: print(f"   note: {name} is {H:.1f} in tall (page {PAGE_H} in)")
    meta = dict(figure=name, measure=key, models=[l for _, l in models], layout="side by side, one page, print size", **_DRIFT_META); rows = []
    with mpl.rc_context({"xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5}):
        fig = plt.figure(figsize=(W_FULL, H)); nlet = 0
        for j, (m, lab) in enumerate(models):
            rois, pre, has_drift = pres[m]
            x0 = (left_in + j * (blk_w + gap_in)) / W_FULL; x1 = (left_in + j * (blk_w + gap_in) + blk_w) / W_FULL
            gs = fig.add_gridspec(nroi + (1 if any_drift else 0), 5, height_ratios=[row_h] * nroi + ([betw_h] if any_drift else []),
                                  width_ratios=[0.95, 1.42, 1.1, 0.2, 0.72], wspace=0.05, hspace=1.05,
                                  left=x0, right=x1, top=1 - top_in / H, bottom=bot_in / H)
            n_here = 3 + (1 if has_drift else 0); lets = "ABCDEFGHIJ"[nlet:nlet + n_here]; nlet += n_here
            mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, any_drift,
                                         roi_labels=(j == 0), ylabels="last" if j == 0 else False, cols=(0, 2, 4), compact=True, letters=lets)
            meta[lab] = mm; rows += rr
            fig.text((x0 + x1) / 2, 1 - 0.12 / H, LABEL.get(m, lab), ha="center", va="top", fontsize=9.5, fontweight="bold", color=COL[model_base(m)])
            print(f"{name} {lab}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
        fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1 + 0.25 / H, va="bottom")
        save_fig(fig, name, meta, rows); plt.show()
    return meta

def figure_controls_columns(name, get, members, key, measure_label, sign=-1.0, title=None, row_h=1.42, betw_h=1.8):
    """Control figure as ONE print-size image with one column per condition (16 cm wide, one A4 page).
    Rows: ROIs, measure vs session lag (grey: subjects; colour: mean ± SEM), title = drift strength r and the
    FDR-corrected session-order permutation result (stars); last row: drift strength by region (Friedman test,
    brackets = FDR-corrected Wilcoxon pairs), only for conditions that drift. Null distributions and exact p in the JSON."""
    mem = [m for m in members if _drift_pre(get, m, key, sign)[0]]
    if not mem: print(f"skip {name}: no data"); return None
    pres = {m: _drift_pre(get, m, key, sign) for m in mem}
    nroi = max(len(pres[m][0]) for m in mem); nc = len(mem)
    left_in, right_in, top_in, bot_in = 0.5, 0.05, 0.85, 0.4
    H = top_in + nroi * row_h + betw_h + bot_in
    if H > PAGE_H + 0.05: print(f"   note: {name} is {H:.1f} in tall (page {PAGE_H} in)")
    out = dict(figure=name, measure=key, layout="one column per condition, one page, print size", **_DRIFT_META); rows = []
    with mpl.rc_context({"xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5}):
        fig = plt.figure(figsize=(W_FULL, H))
        gs = fig.add_gridspec(nroi + 1, nc, height_ratios=[row_h] * nroi + [betw_h], wspace=0.75, hspace=0.9,
                              left=left_in / W_FULL, right=1 - right_in / W_FULL, top=1 - top_in / H, bottom=bot_in / H)
        for j, m in enumerate(mem):
            rois, pre, has_drift = pres[m]; mcol = COL.get(m, COL["SP"])
            p = {r: (np.sum(pre[r][1].mean(0) >= pre[r][0].mean()) + 1) / (pre[r][1].shape[1] + 1) for r in rois}
            q = dict(zip(rois, fdr_bh([p[r] for r in rois]))); st = {}
            for i, roi in enumerate(rois):
                Gs = np.asarray(get(m, key, roi), float); C = np.array([lag_curve(G) for G in Gs]); x = np.arange(1, NSESS)
                ax = fig.add_subplot(gs[i, j])
                for c in C: ax.plot(x, c, color="#b5b5b5", lw=0.6, zorder=1)
                mu, se = C.mean(0), sem(C)
                ax.fill_between(x, mu - se, mu + se, color=COL["SP"], alpha=0.25, lw=0, zorder=2); ax.plot(x, mu, color=COL["SP"], lw=1.5, zorder=3)
                _lag_axes(ax); ax.yaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_formatter(TICKFMT); ax.set_xticks([1, 15, 29])
                ax.set_xlabel("session lag" if i == len(rois) - 1 else "", labelpad=0)
                obs = pre[roi][0]
                ax.set_title(f"r = {obs.mean():.2f}".replace("-", "−") + (stars(q[roi]) if q[roi] < 0.05 else ", n.s."), fontsize=8.5)
                if j == 0: ax.text(-0.75, 0.5, roi, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=10.5, fontweight="bold")
                st[roi] = dict(mean=float(obs.mean()), p=float(p[roi]), q=float(q[roi]), n_sig_subjects=int(np.sum(
                    (np.sum(pre[roi][1] >= obs[:, None], 1) + 1) / (pre[roi][1].shape[1] + 1) < 0.05)), n=len(obs))
                rows += [dict(condition=CTRL_SHORT.get(m, m), roi=roi, lag=int(l), mean=float(a), sem=float(b)) for l, a, b in zip(x, mu, se)]
                rows += [dict(condition=CTRL_SHORT.get(m, m), roi=roi, subject=SUBJECTS[k], drift_r=float(v)) for k, v in enumerate(obs)]
            out[CTRL_SHORT.get(m, m)] = dict(per_roi=st)
            axb = fig.add_subplot(gs[nroi, j])
            if has_drift:
                out[CTRL_SHORT.get(m, m)]["between_roi"] = _between_small(axb, {r: pre[r][0] for r in rois}, rois, mcol, MARK.get(m, "o"), "")
                axb.tick_params(axis="x", labelsize=7, pad=1); axb.set_xlim(-0.5, len(rois) - 0.5)
                plt.setp(axb.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")   # narrow column: V3 and hV4 collided
                if j == 0 or not any(pres[mm_][2] for mm_ in mem[:j]): axb.set_ylabel("drift strength (r)", labelpad=1)
            else:
                axb.axis("off"); axb.text(0.5, 0.55, "no region drifts:\nnot compared", ha="center", va="center", fontsize=8, color="#555555", transform=axb.transAxes)
                out[CTRL_SHORT.get(m, m)]["between_roi"] = "not shown: no region drifts (FDR q >= 0.05)"
            bb = gs[0, j].get_position(fig)
            fig.text(bb.x0 - 0.3 / W_FULL, 1 - 0.1 / H, "ABCDEFGH"[j], ha="left", va="top", fontsize=PANEL_FS, fontweight="bold")
            fig.text(bb.x0 - 0.3 / W_FULL + 0.2 / W_FULL, 1 - 0.13 / H, CTRL_HEADER3.get(m, m), ha="left", va="top",
                     fontsize=8.5, fontweight="bold", linespacing=1.1)
            print(f"{name} {CTRL_SHORT.get(m, m)}: " + "; ".join(f"{r} r={st[r]['mean']:.3f} q={st[r]['q']:.3g}" for r in rois))
        fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1 + 0.25 / H, va="bottom")
        save_fig(fig, name, out, rows); plt.show()
    return out

W_LAND, H_LAND = 9.7, 6.2                                       # inches: landscape A4 text area (24.7 x 16 cm), caption on the next page

def figure_drift_landscape(name, get, models, key, measure_label, sign=-1.0, allow_rel_slope=False,
                           axis_labels=("test session", "train session"), title=None):
    """Main drift figure for a landscape page (24.7 x 16 cm, caption on the next page): SP block | TS block, each = rows
    ROIs (matrix | measure vs lag | permutation test), and a right-hand column with drift strength by region for each model."""
    pres = {m: _drift_pre(get, m, key, sign) for m, _ in models}
    models = [(m, l) for m, l in models if pres[m][0]]
    if not models: print(f"skip {name}: no data"); return None
    nroi = max(len(pres[m][0]) for m, _ in models); any_drift = any(pres[m][2] for m, _ in models)
    left_in, right_in, gap_in, top_in, bot_in, betw_w = 0.5, 0.05, 0.5, 0.95, 0.45, (1.45 if any_drift else 0)
    nb = len(models); blk_w = (W_LAND - left_in - right_in - gap_in * (nb - (0 if any_drift else 1)) - betw_w) / nb; H = H_LAND
    meta = dict(figure=name, measure=key, models=[l for _, l in models], layout="landscape page, print size", **_DRIFT_META); rows = []
    fig = plt.figure(figsize=(W_LAND, H)); nlet = 0
    gb = None
    if any_drift:
        bx0 = (W_LAND - right_in - betw_w + 0.25) / W_LAND
        gb = fig.add_gridspec(len(models), 1, hspace=0.75, left=bx0, right=1 - right_in / W_LAND, top=1 - (top_in + 0.15) / H, bottom=(bot_in + 0.1) / H)
    for j, (m, lab) in enumerate(models):
        rois, pre, has_drift = pres[m]
        x0 = (left_in + j * (blk_w + gap_in)) / W_LAND; x1 = (left_in + j * (blk_w + gap_in) + blk_w) / W_LAND
        gs = fig.add_gridspec(nroi, 5, width_ratios=[0.8, 1.2, 1.15, 0.3, 1.15], wspace=0.05, hspace=0.95,
                              left=x0, right=x1, top=1 - top_in / H, bottom=bot_in / H)
        n_here = 3 + (1 if has_drift else 0); lets = "ABCDEFGHIJ"[nlet:nlet + n_here]; nlet += n_here
        mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, has_drift,
                                     roi_labels=(j == 0), ylabels="last" if j == 0 else False, cols=(0, 2, 4), letters=lets,
                                     betw_spec=gb[j] if has_drift else None, perm2=True)
        meta[lab] = mm; rows += rr
        fig.text((x0 + x1) / 2, 1 - 0.08 / H, LABEL.get(m, lab), ha="center", va="top", fontsize=11, fontweight="bold", color=COL[model_base(m)])
        print(f"{name} {lab}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
    for k in range(1, nb + (1 if any_drift else 0)):                         # thin separators: SP | TS | by region
        xs = (left_in + k * blk_w + (k - 1) * gap_in + gap_in / 2) / W_LAND
        fig.add_artist(plt.Line2D([xs, xs], [0.02, 1 - 0.42 / H], transform=fig.transFigure, color="#c8c8c8", lw=0.8))
    fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1 + 0.25 / H, va="bottom")
    save_fig(fig, name, meta, rows); plt.show()
    return meta

def figure_drift_classic_landscape(name, get, models, key, measure_label, sign=-1.0, allow_rel_slope=False,
                                   axis_labels=("test session", "train session"), title=None):
    """The original side-by-side layout (per model: rows ROIs = matrix | measure vs lag | permutation test, then drift
    strength by region underneath), drawn at print size for one landscape page (24.7 x 16 cm). To fit: text 7.5-9 pt,
    'train session' only on the bottom matrix, shorter rows."""
    pres = {m: _drift_pre(get, m, key, sign) for m, _ in models}
    models = [(m, l) for m, l in models if pres[m][0]]
    if not models: print(f"skip {name}: no data"); return None
    nroi = max(len(pres[m][0]) for m, _ in models); any_drift = any(pres[m][2] for m, _ in models)
    W, H = W_LAND, H_LAND; top_in, bot_in = 0.8, 0.32
    meta = dict(figure=name, measure=key, models=[l for _, l in models], layout="original layout, landscape page, print size", **_DRIFT_META); rows = []
    rc = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        outer = fig.add_gridspec(2, len(models), height_ratios=[nroi, 1.25], hspace=0.42,              # same geometry in every drift figure
                                 wspace=0.16, left=0.065, right=0.995, top=1 - top_in / H, bottom=bot_in / H)   # ROI rows, then drift by region
        nlet = 0
        for j, (m, lab) in enumerate(models):
            rois, pre, has_drift = pres[m]
            gs = outer[0, j].subgridspec(nroi, 5, width_ratios=[0.8, 0.87, 0.89, 0.7, 0.89], wspace=0.0, hspace=0.85)   # inches per block (~4.15):
            # matrix | colour bar + its labels + lag y ticks | lag | gap | permutation: about the same distance between the panel frames
            bspec = outer[1, j].subgridspec(1, 3, width_ratios=[0.45, 1, 0.45])[1] if has_drift else None
            if not has_drift and any_drift:                                  # one model drifts, the other not: say so; if neither drifts the
                                                                             # empty bottom row is cropped (same panel size as the other figures)
                axn = fig.add_subplot(outer[1, j]); axn.axis("off")
                axn.text(0.5, 0.5, "no drift", ha="center", va="center", fontsize=8, color="#555555", transform=axn.transAxes)
            n_here = 3 + (1 if has_drift else 0); lets = "ABCDEFGHIJ"[nlet:nlet + n_here]; nlet += n_here
            mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, allow_rel_slope, axis_labels, has_drift, any_drift,
                                         roi_labels=(j == 0), ylabels="last" if j == 0 else False, cols=(0, 2, 4), letters=lets, letters_above=True, fs_scale=0.85, betw_spec=bspec)
            meta[lab] = mm; rows += rr
            bb = outer[0, j].get_position(fig)
            fig.text((bb.x0 + bb.x1) / 2, 1 - 0.06 / H, LABEL.get(m, lab), ha="center", va="top", fontsize=10.5, fontweight="bold", color="#111111")
            print(f"{name} {lab}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
        fig.suptitle(title or measure_label, fontsize=11.5, fontweight="bold", y=1 + 0.1 / H, va="bottom")
        fig._keep_title = True                                       # six drift figures share one layout: the title tells them apart
        save_fig(fig, name, meta, rows); plt.show()
    return meta

def figure_controls_classic_landscape(name, get, members, key, measure_label, sign=-1.0, title=None):
    """The original control layout (one block per condition: rows ROIs = measure vs lag | permutation test, then drift
    strength by region underneath), at print size for one landscape page (24.7 x 16 cm). To fit: text 7.5-8.5 pt and the
    permutation result as 'r = 0.25***' (stars: FDR-corrected p; exact p in the JSON)."""
    mem = [m for m in members if _drift_pre(get, m, key, sign)[0]]
    if not mem: print(f"skip {name}: no data"); return None
    pres = {m: _drift_pre(get, m, key, sign) for m in mem}
    nroi = max(len(pres[m][0]) for m in mem); any_drift = any(pres[m][2] for m in mem)
    W, H = W_LAND, H_LAND; top_in, bot_in = 0.85, 0.32
    out = dict(figure=name, measure=key, layout="original control layout, landscape page, print size", **_DRIFT_META); rows = []
    rc = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        outer = fig.add_gridspec(2 if any_drift else 1, len(mem), height_ratios=[nroi, 1.25] if any_drift else [1], hspace=0.42,
                                 wspace=0.42, left=0.06, right=0.995, top=1 - top_in / H, bottom=bot_in / H)
        for j, m in enumerate(mem):
            rois, pre, has_drift = pres[m]
            gs = outer[0, j].subgridspec(nroi, 3, width_ratios=[1.15, 0.32, 0.95], wspace=0.05, hspace=0.85)
            bspec = outer[1, j].subgridspec(1, 3, width_ratios=[0.12, 1, 0.12])[1] if has_drift else None
            mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, False, axis_labels=("", ""), has_drift=has_drift,
                                         show_between_row=has_drift, roi_labels=(j == 0), ylabels=False, cols=(None, 0, 2),
                                         compact=True, fs_scale=0.85, betw_spec=bspec, lag_title=False)
            out[CTRL_SHORT.get(m, m)] = mm; rows += rr
            if any_drift and not has_drift:
                axn = fig.add_subplot(outer[1, j]); axn.axis("off")
                axn.text(0.5, 0.5, "no drift", ha="center", va="center", fontsize=8, color="#555555", transform=axn.transAxes)
            bb = outer[0, j].get_position(fig)
            fig.text(bb.x0 - 0.02, 1 - 0.06 / H, "ABCDEFGH"[j], ha="left", va="top", fontsize=PANEL_FS, fontweight="bold")
            fig.text(bb.x0 + 0.22 / W - 0.02, 1 - 0.08 / H, CTRL_HEADER2.get(m, m).replace("SP, ", ""), ha="left", va="top",
                     fontsize=9, fontweight="bold", linespacing=1.1)
            print(f"{name} {CTRL_SHORT.get(m, m)}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
        fig.suptitle(title or measure_label, fontsize=11.5, fontweight="bold", y=1 + 0.1 / H, va="bottom")
        fig._keep_title = True                                       # six drift figures share one layout: the title tells them apart
        save_fig(fig, name, out, rows); plt.show()
    return out

def figure_controls_landscape(name, get, members, key, measure_label, sign=-1.0, title=None, row_h=0.95, betw_h=1.2):
    """Control figure for a landscape page (24.7 x 16 cm): one column per condition (measure vs lag | permutation
    test), rows ROIs, last row drift strength by region (conditions that drift)."""
    mem = [m for m in members if _drift_pre(get, m, key, sign)[0]]
    if not mem: print(f"skip {name}: no data"); return None
    pres = {m: _drift_pre(get, m, key, sign) for m in mem}
    nroi = max(len(pres[m][0]) for m in mem); nc = len(mem)
    left_in, right_in, gap_in, top_in, bot_in = 0.45, 0.12, 0.2, 0.78, 0.42      # gap_in + lag offset: room for the r titles and the next y ticks
    blk_w = (W_LAND - left_in - right_in) / nc
    H = top_in + nroi * row_h + betw_h + bot_in
    if H > H_LAND + 0.05: print(f"   note: {name} is {H:.1f} in tall (landscape page {H_LAND} in)")
    out = dict(figure=name, measure=key, layout="one column per condition, landscape page, print size", **_DRIFT_META); rows = []
    fig = plt.figure(figsize=(W_LAND, H)); subj = {}
    for j, m in enumerate(mem):
        rois, pre, has_drift = pres[m]
        x0 = (left_in + j * blk_w + (0.5 if j else 0)) / W_LAND; x1 = (left_in + (j + 1) * blk_w - gap_in) / W_LAND
        gs = fig.add_gridspec(nroi + 1, 3, height_ratios=[row_h] * nroi + [betw_h], width_ratios=[1.2, 0.22, 1.0], wspace=0.05, hspace=1.1,
                              left=x0, right=x1, top=1 - top_in / H, bottom=bot_in / H)
        mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, False, ("", ""), False, False,
                                     roi_labels=(j == 0), ylabels=False, cols=(None, 0, 2), compact=True, lag_title=False)
        out[CTRL_SHORT.get(m, m)] = mm; rows += rr
        axb = fig.add_subplot(gs[nroi, :])
        if has_drift:
            out[CTRL_SHORT.get(m, m)]["between_roi"] = _between_small(axb, {r: pre[r][0] for r in rois}, rois, COL.get(m, COL["SP"]), MARK.get(m, "o"), "", one_line=True)
            if not any(pres[mm_][2] for mm_ in mem[:j]): axb.set_ylabel("drift strength (r)", labelpad=1)
        else:
            axb.axis("off"); axb.text(0.5, 0.5, "no region drifts:\nnot compared", ha="center", va="center", fontsize=8.5, color="#555555", transform=axb.transAxes)
        hx = (left_in + j * blk_w + 0.02) / W_LAND
        fig.text(hx, 1 - 0.08 / H, "ABCDEFGH"[j], ha="left", va="top", fontsize=PANEL_FS, fontweight="bold")
        fig.text(hx + 0.24 / W_LAND, 1 - 0.1 / H, CTRL_HEADER2.get(m, m).replace("SP, ", ""), ha="left", va="top", fontsize=9, fontweight="bold", linespacing=1.1)
        print(f"{name} {CTRL_SHORT.get(m, m)}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
        if j:                                                                # thin separator between condition columns
            xs = (left_in + j * blk_w + 0.02) / W_LAND
            fig.add_artist(plt.Line2D([xs, xs], [0.02, 0.985], transform=fig.transFigure, color="#c8c8c8", lw=0.8))
    fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1 + 0.25 / H, va="bottom")
    save_fig(fig, name, out, rows); plt.show()
    return out

def figure_controls_paged(name, get, members, key, measure_label, sign=-1.0, title=None, per_page=3, row_h=1.3, betw_h=1.9):
    """The control figure in its original configuration (per condition: rows ROIs, measure vs lag | permutation test,
    + drift strength by region), at print size: per_page conditions side by side per image, one image per A4 page
    (<name>_part1, _part2; caption under the last part). Block width is the same on every page."""
    mem = [m for m in members if _drift_pre(get, m, key, sign)[0]]
    if not mem: print(f"skip {name}: no data"); return None
    pages = [mem[i:i + per_page] for i in range(0, len(mem), per_page)]
    left_in, right_in, gap_in = 0.3, 0.04, 0.5                              # gap_in: room for each block's y tick labels
    blk_w = (W_FULL - left_in - right_in) / per_page
    out = dict(figure=name, measure=key, layout=f"control conditions, {per_page} per page, print size", **_DRIFT_META)
    for k, page in enumerate(pages):
        pres = {m: _drift_pre(get, m, key, sign) for m in page}
        nroi = max(len(pres[m][0]) for m in page); any_drift = any(pres[m][2] for m in page)
        top_in, bot_in = 1.5, 0.45
        H = top_in + nroi * row_h + (betw_h if any_drift else 0) + bot_in; Wf = left_in + right_in + blk_w * len(page)
        fig = plt.figure(figsize=(Wf, H)); rows = []
        for j, m in enumerate(page):
            rois, pre, has_drift = pres[m]
            x0 = (left_in + j * blk_w + gap_in) / Wf; x1 = (left_in + (j + 1) * blk_w - 0.04) / Wf
            gs = fig.add_gridspec(nroi + (1 if any_drift else 0), 3, height_ratios=[row_h] * nroi + ([betw_h] if any_drift else []),
                                  width_ratios=[1.3, 0.3, 0.95], wspace=0.05, hspace=0.95,
                                  left=x0, right=x1, top=1 - top_in / H, bottom=bot_in / H)
            mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, False, ("", ""), has_drift, any_drift,
                                         roi_labels=(j == 0), ylabels=False, cols=(None, 0, 2), compact=True)
            out[CTRL_SHORT.get(m, m)] = mm; rows += rr
            fig.text((x0 + x1) / 2, 1 - 0.95 / H, CTRL_HEADER2.get(m, m), ha="center", va="bottom", fontsize=9, fontweight="bold")
            print(f"{name} {CTRL_SHORT.get(m, m)}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
        part = f" (part {k + 1} of {len(pages)})" if len(pages) > 1 else ""
        fig.suptitle((title or measure_label) + part, fontsize=10.5, fontweight="bold", y=1 - 0.06 / H, va="top")
        save_fig(fig, f"{name}_part{k + 1}", dict(out, figure=f"{name}_part{k + 1}"), rows); plt.show()
    return out

def _between_small(ax, vals, rois, color, marker, title, one_line=False):
    """Compact drift-strength-by-region panel: subjects grey, mean ± SEM in colour, Friedman test in the title,
    brackets (FDR-corrected Wilcoxon, only if Friedman p < 0.05). Returns the statistics."""
    V = np.column_stack([vals[r] for r in rois]); xs = np.arange(len(rois)); ok = np.all(np.isfinite(V), 1); out = dict(n=int(ok.sum()))
    for v in V: ax.plot(xs, v, color="#c8c8c8", lw=0.7, marker="o", ms=2, zorder=1)
    ax.errorbar(xs, np.nanmean(V, 0), yerr=sem(V), color=color, lw=1.4, marker=marker, ms=4, capsize=0, zorder=3)
    ax.axhline(0, color="#999999", lw=0.5, zorder=0); ax.set_xticks(xs); ax.set_xticklabels(rois); ax.set_xlim(-0.4, len(rois) - 0.6)
    ax.yaxis.set_major_locator(MaxNLocator(3))
    if ok.sum() >= 3 and len(rois) >= 3:
        out["friedman_p"] = float(friedmanchisquare(*V[ok].T).pvalue)
        pairs = [(a, b) for a in range(len(rois)) for b in range(a + 1, len(rois))]
        pp = [float(wilcoxon(V[ok, a], V[ok, b]).pvalue) for a, b in pairs]; qq = fdr_bh(pp)
        out["pairs"] = {f"{rois[a]} vs {rois[b]}": dict(p=p_, q=float(q_)) for (a, b), p_, q_ in zip(pairs, pp, qq)}
        sig = sorted([((a, b), q_) for (a, b), q_ in zip(pairs, qq) if q_ < 0.05 and out["friedman_p"] < 0.05],
                     key=lambda t: (t[0][1] - t[0][0], t[0][0]))
        lo_, hi_ = ax.get_ylim(); span = hi_ - lo_; step = 0.17 * span; top = np.nanmax(V) + 0.08 * span
        for k_, ((a, b), q_) in enumerate(sig):
            yb = top + k_ * step
            ax.plot([a, a, b, b], [yb - 0.04 * span, yb, yb, yb - 0.04 * span], color="#333333", lw=0.7, clip_on=False)
            ax.text((a + b) / 2, yb - 0.02 * span, stars(q_), ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(lo_, max(hi_, top + len(sig) * step))
        title = (f"{title}\nFriedman p = {_pfmt(out['friedman_p'])}" if title else
                 (f"Friedman p = {_pfmt(out['friedman_p'])}" if one_line else f"Friedman\np = {_pfmt(out['friedman_p'])}"))
    ax.set_title(title, fontsize=8.5)
    return out

def figure_controls_onepage(name, get, members, key, measure_label, sign=-1.0, title=None, per_row=3, row_h=0.84):
    """The control figure in its original configuration, on one A4 page (16 cm wide): conditions in blocks of
    rows ROIs (measure vs lag | permutation test), per_row blocks per row of blocks; the drift-strength-by-region
    panels of all drifting conditions sit in the free slot at the end (one small panel per condition)."""
    mem = [m for m in members if _drift_pre(get, m, key, sign)[0]]
    if not mem: print(f"skip {name}: no data"); return None
    pres = {m: _drift_pre(get, m, key, sign) for m in mem}
    nroi = max(len(pres[m][0]) for m in mem)
    nbr = int(np.ceil((len(mem) + 1) / per_row))                           # rows of blocks (+1 slot for the between-region panels)
    left_in, right_in, gap_in, top_in, hdr_in, lab_in = 0.3, 0.04, 0.5, 0.4, 0.72, 0.36
    blk_w = (W_FULL - left_in - right_in) / per_row; blk_h = hdr_in + nroi * row_h + lab_in
    H = top_in + nbr * blk_h
    if H > PAGE_H + 0.05: print(f"   note: {name} is {H:.1f} in tall (page {PAGE_H} in)")
    fig = plt.figure(figsize=(W_FULL, H)); rows = []
    out = dict(figure=name, measure=key, layout="control conditions on one page, print size", **_DRIFT_META)
    slots = [(i // per_row, i % per_row) for i in range(len(mem) + 1)]
    def box(slot):
        br, bc = slot; ytop = H - top_in - br * blk_h
        return ((left_in + bc * blk_w + gap_in) / W_FULL, (left_in + (bc + 1) * blk_w - 0.04) / W_FULL,
                (ytop - hdr_in) / H, (ytop - hdr_in - nroi * row_h) / H, ytop)
    subj = {}; LET = "ABCDEFGHIJ"
    for bi, (m, slot) in enumerate(zip(mem, slots)):
        rois, pre, has_drift = pres[m]; x0, x1, t, b, ytop = box(slot)
        gs = fig.add_gridspec(nroi, 3, width_ratios=[1.3, 0.3, 0.95], wspace=0.05, hspace=0.95, left=x0, right=x1, top=t, bottom=b)
        mm, rr, stats = _drift_block(fig, gs, get, rois, pre, m, key, measure_label, sign, False, ("", ""), False, False,
                                     roi_labels=(slot[1] == 0), ylabels=False, cols=(None, 0, 2), compact=True)
        out[CTRL_SHORT.get(m, m)] = mm; rows += rr
        if has_drift: subj[m] = {r: pre[r][0] for r in rois}
        fig.text((left_in + slot[1] * blk_w + 0.24) / W_FULL, (ytop - 0.06) / H, CTRL_HEADER2.get(m, m), ha="left", va="top", fontsize=9, fontweight="bold")   # header right of the letter
        fig.text((left_in + slot[1] * blk_w) / W_FULL, (ytop - 0.04) / H, LET[bi], ha="left", va="top", fontsize=PANEL_FS, fontweight="bold")   # one letter per condition
        print(f"{name} {CTRL_SHORT.get(m, m)}: " + "; ".join(f"{r} r={stats[r]['mean']:.3f} q={stats[r]['q']:.3g}" for r in rois))
    # free slot: drift strength by region, one small panel per drifting condition
    x0, x1, t, b, ytop = box(slots[len(mem)])
    fig.text((left_in + slots[len(mem)][1] * blk_w + 0.24) / W_FULL, (ytop - 0.06) / H, "Drift strength (r)\nby region", ha="left", va="top", fontsize=9, fontweight="bold")
    if subj:
        gsb = fig.add_gridspec(max(len(subj), nroi), 1, hspace=1.25, left=x0 - 0.15 / W_FULL, right=x1, top=t - 0.18 / H, bottom=b)
        for k, m in enumerate(subj):
            ax = fig.add_subplot(gsb[k]); rois = list(subj[m])
            if k == 0: ax_first = ax
            out[CTRL_SHORT.get(m, m)]["between_roi"] = _between_small(ax, subj[m], rois, COL.get(m, COL["SP"]), MARK.get(m, "o"),
                                                                       CTRL_SHORT.get(m, m))
            if k < len(subj) - 1: ax.set_xticklabels([])
        fig.text((left_in + slots[len(mem)][1] * blk_w) / W_FULL, (ytop - 0.04) / H, LET[len(mem)], ha="left", va="top", fontsize=PANEL_FS, fontweight="bold")
    nodrift = [CTRL_SHORT.get(m, m) for m in mem if m not in subj]
    if nodrift: out["between_roi_not_shown"] = f"no region drifts (FDR q >= 0.05): {', '.join(nodrift)}"
    fig.suptitle(title or measure_label, fontsize=10.5, fontweight="bold", y=1 - 0.06 / H, va="top")
    save_fig(fig, name, out, rows); plt.show()
    return out

CTRL_COL = {"SP": "#B2182B", "SP zeroMean": "#222222", "SP equalStd": "#E69F00", "SP 6 levels": "#7B3294",
            "SP background": "#8c8c8c", "SP matched voxels": "#1B9E77"}                          # control overview: one hue per condition
CTRL_MARK = {"SP": "o", "SP zeroMean": "X", "SP equalStd": "v", "SP 6 levels": "D", "SP background": "s", "SP matched voxels": "^"}

def figure_controls_overview(name, get, members, key, measure_label, sign=-1.0, title=None, main="SP"):
    """Control analyses in two panels (16 cm wide, portrait). (A) For each region, the measure as a function of session
    lag for the main analysis and every control, z-scored within each subject's curve (shape only: the conditions have
    different units), mean over subjects. (B) Drift strength per region and condition: dots, subjects; marker, mean ± SEM;
    stars, session-order permutation test (FDR across regions within condition); legend, Friedman test across regions."""
    conds = [c for c in [main] + list(members) if _drift_pre(get, c, key, sign)[0]]
    if not conds: print(f"skip {name}: no data"); return None
    names = {main: "main analysis", **CTRL_SHORT}
    fig = plt.figure(figsize=(W_FULL, 6.3))
    gtop = fig.add_gridspec(1, len(ROIS), wspace=0.35, left=0.1, right=0.99, top=0.84, bottom=0.57)
    gbot = fig.add_gridspec(1, 1, left=0.1, right=0.99, top=0.4, bottom=0.07)
    meta = dict(figure=name, measure=key, conditions=[names.get(c, c) for c in conds], layout="control overview, print size", **_DRIFT_META); rows = []
    axl = [fig.add_subplot(gtop[0, i]) for i in range(len(ROIS))]; axb = fig.add_subplot(gbot[0, 0])
    nc = len(conds); w = 0.8 / nc; rng = np.random.default_rng(0); x = np.arange(1, NSESS); fried = {}
    for k, c in enumerate(conds):
        rois, pre, has_drift = _drift_pre(get, c, key, sign); col = CTRL_COL.get(c, "#555555"); mk = CTRL_MARK.get(c, "o")
        p = {r: (np.sum(pre[r][1].mean(0) >= pre[r][0].mean()) + 1) / (pre[r][1].shape[1] + 1) for r in rois}
        q = dict(zip(rois, fdr_bh([p[r] for r in rois]))); meta[names.get(c, c)] = {}
        for i, roi in enumerate(rois):
            C = np.array([lag_curve(G) for G in np.asarray(get(c, key, roi), float)])
            Z = (C - C.mean(1, keepdims=True)) / C.std(1, keepdims=True)              # shape of each subject's curve
            axl[ROIS.index(roi)].plot(x, sign * -1 * Z.mean(0) if False else Z.mean(0), color=col, lw=1.6 if c == main else 1.1,
                                      ls="-" if c != "SP zeroMean" else (0, (3, 1.5)), zorder=3 if c in (main, "SP zeroMean") else 2)
            obs = pre[roi][0]; mu, se = obs.mean(), sem(obs); xi = i + (k - (nc - 1) / 2) * w
            axb.scatter(xi + rng.uniform(-0.25, 0.25, len(obs)) * w, obs, s=6, color="#c4c4c4", lw=0, zorder=1)
            axb.errorbar(xi, mu, yerr=se, color=col, marker=mk, ms=5, lw=1.3, capsize=0, mec="white", mew=0.5, zorder=3)
            axb.text(xi, max(obs.max(), mu + se) + 0.02, stars(q[roi]) if q[roi] < 0.05 else "n.s.", ha="center", va="bottom",
                     fontsize=6.5, color="#222222", rotation=90 if q[roi] >= 0.05 else 0)
            meta[names.get(c, c)][roi] = dict(mean=float(mu), sem=float(se), p=float(p[roi]), q=float(q[roi]))
            rows += [dict(condition=names.get(c, c), roi=roi, subject=SUBJECTS[s_], drift_r=float(v)) for s_, v in enumerate(obs)]
            rows += [dict(condition=names.get(c, c), roi=roi, lag=int(l), z_mean=float(z)) for l, z in zip(x, Z.mean(0))]
        if has_drift and len(rois) >= 3:
            V = np.column_stack([pre[r][0] for r in rois]); fried[c] = float(friedmanchisquare(*V.T).pvalue)
            prs = [(a, b) for a in range(len(rois)) for b in range(a + 1, len(rois))]
            pp = [float(wilcoxon(V[:, a], V[:, b]).pvalue) for a, b in prs]
            meta[names.get(c, c)]["between_roi"] = dict(friedman_p=fried[c], pairs={f"{rois[a]} vs {rois[b]}": dict(p=p_, q=float(q_))
                                                                                     for (a, b), p_, q_ in zip(prs, pp, fdr_bh(pp))})
        print(f"{name} {names.get(c, c)}: " + "; ".join(f"{r} r={meta[names.get(c, c)][r]['mean']:.3f} q={meta[names.get(c, c)][r]['q']:.3g}" for r in rois)
              + (f"; Friedman p={fried[c]:.3g}" if c in fried else ""))
    for i, ax in enumerate(axl):
        ax.set_title(ROIS[i]); _lag_axes(ax); ax.set_xticks([1, 15, 29]); ax.axhline(0, color="#999999", lw=0.5, zorder=0)
        ax.set_xlabel("session lag", labelpad=1)
        if i == 0: ax.set_ylabel(f"{measure_label}\n(z within subject)")
        else: ax.set_yticklabels([])
        ax.set_ylim(-2.3, 2.3)
    axb.axhline(0, color="#999999", lw=0.6, zorder=0); axb.set_xticks(range(len(ROIS))); axb.set_xticklabels(ROIS)
    axb.set_xlim(-0.5, len(ROIS) - 0.5); axb.tick_params(axis="x", length=0); axb.set_ylabel("drift strength (r)")
    lo, hi = axb.get_ylim(); axb.set_ylim(lo, hi + 0.08 * (hi - lo))
    lab = lambda c: names.get(c, c) + (f" (Friedman p = {_pfmt(fried[c])})" if c in fried else (" (no drift)" if c != main else ""))
    h = [plt.Line2D([], [], color=CTRL_COL.get(c, "#555555"), marker=CTRL_MARK.get(c, "o"), ms=5, lw=1.3, mec="white", mew=0.5,
                    ls="-" if c != "SP zeroMean" else (0, (3, 1.5))) for c in conds]
    fig.legend(h, [lab(c) for c in conds], loc="upper center", ncol=2, bbox_to_anchor=(0.54, 0.995), fontsize=7.5, handlelength=2.2, columnspacing=1.2)
    label_panels(fig, [(axl[0], "A"), (axb, "B")])
    fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1.04)
    save_fig(fig, name, meta, rows); plt.show()
    return meta

def figure_control_summary(name, get, members, key, measure_label, sign=-1.0, title=None, main="SP"):
    """Print-size summary of the control analyses (16 cm wide): drift strength per region for the main analysis and
    each control. Dots, subjects; marker and bar, mean ± SEM; stars, session-order permutation test (1000 orders,
    FDR across regions within each condition, as in the per-ROI figures). Replaces the multi-column control grids."""
    conds = [c for c in [main] + list(members) if any(get(c, key, r) is not None for r in ROIS)]
    if not conds: print(f"skip {name}: no data"); return None
    names = {main: "main analysis", **CTRL_SHORT}
    shades = ["#B2182B", "#E3828C", "#8c8c8c", "#67001F", "#4d4d4d", "#d6604d"]                       # SP family + greys
    marks = ["o", "v", "s", "D", "^", "P"]
    fig, ax = plt.subplots(figsize=(W_FULL, 3.3))
    nc = len(conds); w = 0.8 / nc; rows = []; meta = dict(figure=name, measure=key, conditions=[names.get(c, c) for c in conds],
                                                          layout="control summary, print size", **_DRIFT_META)
    rng = np.random.default_rng(0)
    for k, c in enumerate(conds):
        rois, pre, _ = _drift_pre(get, c, key, sign)
        p = [(np.sum(n_.mean(0) >= o_.mean()) + 1) / (n_.shape[1] + 1) for o_, n_ in pre.values()]
        q = dict(zip(rois, fdr_bh(p))); meta[names.get(c, c)] = {}
        for r in rois:
            xi = ROIS.index(r) + (k - (nc - 1) / 2) * w
            obs = pre[r][0]; mu, se = obs.mean(), sem(obs)
            ax.scatter(xi + rng.uniform(-0.22, 0.22, len(obs)) * w, obs, s=7, color="#bdbdbd", zorder=1, lw=0)
            ax.errorbar(xi, mu, yerr=se, color=shades[k % len(shades)], marker=marks[k % len(marks)], ms=5.5, lw=1.4, capsize=0, zorder=3,
                        mec="white", mew=0.5)
            ax.text(xi, max(obs.max(), mu + se) + 0.02, stars(q[r]) if q[r] < 0.05 else "n.s.", ha="center", va="bottom",
                    fontsize=7 if q[r] < 0.05 else 6.5, rotation=0, color="#222222")
            meta[names.get(c, c)][r] = dict(mean=float(mu), sem=float(se), p=float(p[rois.index(r)]), q=float(q[r]))
            rows += [dict(condition=names.get(c, c), roi=r, subject=SUBJECTS[i], drift_r=float(v)) for i, v in enumerate(obs)]
            rows += [dict(condition=names.get(c, c), roi=r, mean=float(mu), sem=float(se), q=float(q[r]))]
        V = np.column_stack([pre[r][0] for r in rois]); okr = np.all(np.isfinite(V), 1)   # between regions (stats only, as in the per-ROI figures)
        if np.any(np.array(list(q.values())) < 0.05) and okr.sum() >= 3 and len(rois) >= 3:
            fp = float(friedmanchisquare(*V[okr].T).pvalue); prs = [(i, j) for i in range(len(rois)) for j in range(i + 1, len(rois))]
            pp = [float(wilcoxon(V[okr, i], V[okr, j]).pvalue) for i, j in prs]
            meta[names.get(c, c)]["between_roi"] = dict(friedman_p=fp, pairs={f"{rois[i]} vs {rois[j]}": dict(p=p_, q=float(q_))
                                                                             for (i, j), p_, q_ in zip(prs, pp, fdr_bh(pp))})
            print(f"   between regions ({names.get(c, c)}): Friedman p = {fp:.3g}; " +
                  "; ".join(f"{k_} q={v_['q']:.3g}" for k_, v_ in meta[names.get(c, c)]["between_roi"]["pairs"].items()))
        print(f"{name} {names.get(c, c)}: " + "; ".join(f"{r} r={meta[names.get(c, c)][r]['mean']:.3f} q={meta[names.get(c, c)][r]['q']:.3g}" for r in rois))
    ax.axhline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS); ax.set_xlim(-0.5, len(ROIS) - 0.5)
    ax.tick_params(axis="x", length=0); ax.set_ylabel("drift strength (r)")
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.06 * (hi - lo))
    h = [plt.Line2D([], [], color=shades[k % len(shades)], marker=marks[k % len(marks)], ms=5.5, lw=1.4, mec="white", mew=0.5) for k in range(nc)]
    fig.legend(h, [names.get(c, c) for c in conds], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.98), fontsize=8,
               handlelength=1.6, columnspacing=1.2)
    fig.suptitle(title or measure_label, fontsize=11, fontweight="bold", y=1.04)
    fig.subplots_adjust(top=0.8, bottom=0.1, left=0.1, right=0.99)
    save_fig(fig, name, meta, rows); plt.show()
    return meta

# ---- conditions shown with the per-ROI layout (same list for single voxel, population and RDM) ----
# (file tag, model key in the data dict, label, main figure?)  TS matched voxels is not used (SP-only control, decision #58).
CONDITIONS = [("SP_raw", "SP", "SP", True), ("TS_raw", "TS", "TS", True),
              ("SP_zeroMean", "SP zeroMean", "SP, session mean removed", False), ("SP_equalStd", "SP equalStd", "SP, variance equalized", False),
              ("SP_background", "SP background", "SP, gray background", False),
              ("SP_matched", "SP matched voxels", "SP, matched voxel count", False),
              ("SP_6levels", "SP 6 levels", "SP, 6 spatial-frequency levels", False)]
CTRL_HEADER = {"SP zeroMean": "SP, session mean removed", "SP equalStd": "SP, variance equalized across sessions",
               "SP background": "SP, images on a gray background", "SP matched voxels": "SP, matched voxel count across regions",
               "SP 6 levels": "SP, 6 spatial-frequency levels (26 predictors)"}   # block headers of the control figures
CTRL_HEADER2 = {"SP": "Steerable pyramid (SP)\n18 predictors, main analysis", "SP 6 levels": "SP, 6 spatial-frequency\nlevels (26 predictors)",
                "SP background": "SP, images on a\ngray background", "SP matched voxels": "SP, matched voxel\ncount across regions",
                "SP zeroMean": "SP, session mean\nremoved", "SP equalStd": "SP, variance equalized\nacross sessions"}
CTRL_HEADER3 = {"SP zeroMean": "session mean\nremoved", "SP equalStd": "variance\nequalized", "SP 6 levels": "6 SF levels\n(26 predictors)",
                "SP background": "gray\nbackground", "SP matched voxels": "matched\nvoxel count"}   # narrow column headers
CTRL_SHORT = {"SP zeroMean": "session mean removed", "SP equalStd": "variance equalized", "SP background": "gray background",
              "SP matched voxels": "matched voxel count", "SP 6 levels": "6 spatial-frequency levels"}
CTRL_GROUPS = [("SP_controls", ["SP zeroMean", "SP equalStd", "SP 6 levels", "SP background", "SP matched voxels"],
                "in the SP control analyses")]   # one figure: 2 normalizations + 3 controls; the main SP model is not repeated
LEVEL = {"SV": "Single-voxel drift", "POP": "Population drift", "RDM": "Representational-geometry drift"}

# measures: (file tag, key, label, sign (+1: drift = increase), relative slope allowed?)
SV_MEASURES = [("cvR2", "val_r2", "cvR²", -1.0, False), ("pearson", "val_cc", "Pearson's r", -1.0, True)]
POP_MEASURES_D = [("popsim", "Population response similarity", "similarity (r)", -1.0, True)]
MEASURE_TITLE = {"popsim": "similarity of population responses (r)"}       # figure titles, where the axis label is shortened
RDM_MEASURES_D = [("rdm_corr_spearman", "RDM (1−r), Spearman", "Spearman ρ", -1.0, True),
                  ("rdm_eucl_spearman", "RDM (Euclidean), Spearman", "Spearman ρ", -1.0, True),
                  ("rdm_corr_rmse", "RDM (1−r), RMSE", "RMSE", +1.0, True),
                  ("rdm_eucl_rmse", "RDM (Euclidean), RMSE", "RMSE", +1.0, True)]
MEASURE_TITLE.update({"rdm_corr_spearman": "RDMs (1 − r) compared with Spearman ρ", "rdm_eucl_spearman": "RDMs (Euclidean) compared with Spearman ρ",
                      "rdm_corr_rmse": "RDMs (1 − r) compared with RMSE", "rdm_eucl_rmse": "RDMs (Euclidean) compared with RMSE"})

def with_matched(D, Dm):
    """Add the SP matched-voxel-count results of Dm to D under the model name 'SP matched voxels'."""
    out = dict(D)
    for k, v in Dm.items():
        if k[0] == "SP": out[("SP matched voxels",) + tuple(k[1:])] = v
    return out

def load_population_all():
    """Population / RDM matrices for every condition (SP raw + controls, TS raw)."""
    P = load_population(False)                                                   # SP raw, TS k1 raw (exclAbs100)
    for z, lab in [("_zeroMean", "SP zeroMean"), ("_equalStd", "SP equalStd")]:
        P.update(load_population(False, models=("SP",), sp_zstr=z, label=lab))
    P.update(load_population(False, models=("SP",), sp_zstr="", label="SP background", sp_folder=SP_SESS_BG))
    P.update(load_population(False, models=("SP",), sp_zstr="", label="SP 6 levels", sp_folder=SP_SESS_6LEV))
    return with_matched(P, load_population(True, models=("SP",)))

def run_drift_figures(prefix, get, measures, main=True, only=None, axis_labels=("test session", "train session")):
    """Per-ROI drift figures for every condition (main=True: main-text conditions; False: appendix conditions)."""
    out = {}
    if main and not only:                                                    # main text: SP and TS side by side, one figure per measure
        pair = [(model, label) for tag, model, label, is_main in CONDITIONS if is_main]
        for mtag, key, mlab, sign, rel in measures:
            out[("SP_TS", mtag)] = figure_drift_classic_landscape(f"{prefix}_SP_TS_{mtag}", get, pair, key, mlab, sign, rel, axis_labels,   # original layout, landscape page
                                                             title=f"{LEVEL.get(prefix, prefix)}: {MEASURE_TITLE.get(mtag, mlab)}")
        return out
    # controls: the main SP model and its controls side by side, without the matrix column; every measure except single-voxel
    # Pearson's r (no drift in the main analysis; unchanged by per-session mean/variance scaling)
    lab = {m: l for _, m, l, _ in CONDITIONS}
    tags = {m: t for t, m, _, _ in CONDITIONS}
    for (mtag, key, mlab, sign, rel), (gname, members, gtitle) in [(ms, g) for ms in measures for g in CTRL_GROUPS]:
        if mtag == "pearson": continue
        mem = [m for m in members if not only or tags[m] in only]
        if not mem: continue
        out[(gname, mtag)] = figure_controls_classic_landscape(f"{prefix}_{gname}_{mtag}", get, mem, key, mlab, sign,   # original layout, landscape page
                                                    title=f"{LEVEL.get(prefix, prefix)} {gtitle}: {MEASURE_TITLE.get(mtag, mlab)}")
    return out


# ==== Measurement quality over the experiment (Roth & Merriam Fig. 1E) ====
def _adjacent(G):
    """Mean of train i -> test i+1 and train i+1 -> test i, for each adjacent session pair."""
    return np.array([(G[i, i + 1] + G[i + 1, i]) / 2 for i in range(len(G) - 1)])

def trend_test(Gs, extract, x):
    """Per subject r(value, session number), mean over subjects; two-sided p from the same 1000 session-order
    permutations as the drift test (each permutation re-orders the matrix, then the value is recomputed)."""
    obs = np.mean([np.corrcoef(extract(G), x)[0, 1] for G in Gs])
    null = np.array([np.mean([np.corrcoef(extract(G[np.ix_(p, p)]), x)[0, 1] for G in Gs]) for p in PERMS])
    return obs, (np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)

def figure_adjacent_sessions(name, SV, models=("SP", "TS")):
    """Rows: cvR2 adjacent sessions, Pearson r adjacent sessions, within-session R2 (in-sample); columns: ROIs.
    A decline with session number would mean measurement quality changed across the year."""
    ROWS_ = [("val_r2", _adjacent, "cvR², adjacent sessions", "session"),
             ("val_cc", _adjacent, "r, adjacent sessions", "session"),
             ("val_r2", np.diag, "R², within session", "session")]     # within-session r dropped: same pattern as adjacent-session r
    fig, axs = plt.subplots(len(ROWS_), len(ROIS), figsize=(W_FULL, 2.0 * len(ROWS_) + 0.5), squeeze=False, sharey="row")   # print size (16 cm); same y range per row
    rows, stats_, marks = [], {}, {}
    for i, (k, fx, ylab, xlab) in enumerate(ROWS_):
        for j, roi in enumerate(ROIS):
            ax = axs[i, j]
            for m in models:
                Gs = SV.get((m, roi, k))
                if Gs is None: continue
                V = np.array([fx(G) for G in Gs]); x = np.arange(V.shape[1])
                r_, p_ = trend_test(Gs, fx, x); stats_[f"{m} {roi} {ylab}"] = dict(r=r_, p=p_)
                mu, se = V.mean(0), sem(V)
                ax.fill_between(x + 1, mu - se, mu + se, color=COL[m], alpha=0.2, lw=0)
                ax.plot(x + 1, mu, color=COL[m], marker=MARK.get(m, "o"), ms=2.5, lw=1.3, label=LABEL.get(m, m))
                marks.setdefault((i, m), []).append((ax, x[-1] + 1.8, mu[-1], p_, f"{m} {roi} {ylab}"))   # drawn after FDR
                rows += [dict(model=m, roi=roi, measure=ylab, session=int(xx + 1), mean=a, sem=b) for xx, a, b in zip(x, mu, se)]
            ax.yaxis.set_major_locator(MaxNLocator(4)); n_ = V.shape[1]; ax.set_xticks([1, 10, 20, n_]); ax.set_xlim(0, 35)   # adjacent rows: 29 pairs, as in Roth & Merriam Fig. 1E
            ax.spines["bottom"].set_bounds(1, n_)
            xlab_ = xlab if i == len(ROWS_) - 1 else ""   # "session" on the bottom row only
            if i == 0: ax.set_title(roi)
            if j == 0: ax.set_ylabel(ylab)
            ax.set_xlabel(xlab_, labelpad=0)
    for (i, m), L in marks.items():                          # FDR (BH) across the 4 ROIs, per row and model (as decision #58.1)
        qs_ = fdr_bh([p_ for _, _, _, p_, _ in L])
        for (ax, xx, yy, p_, key), q_ in zip(L, qs_):
            stats_[key]["q"] = float(q_); print(f"{key:40s} r = {stats_[key]['r']:+.2f}  q = {q_:.3g}")
            ax.text(xx, yy, stars(q_), ha="left", va="center", fontsize=8, color="#222222")   # trend significance at the line end; r, p, q in the JSON
    for i in range(len(ROWS_)):
        lo, hi = axs[i, 0].get_ylim(); axs[i, 0].set_ylim(lo, hi + 0.08 * (hi - lo))
    h = [plt.Line2D([], [], color=COL[m], marker=MARK.get(m, "o"), ms=4, lw=1.4) for m in models]
    plt.tight_layout()
    fig.legend(h, [LABEL.get(m, m) for m in models], loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.suptitle("Model fit across the experiment", y=1.03, fontsize=12, fontweight="bold")
    meta = dict(figure=name, test="per subject r(value, session number), mean over subjects; two-sided session-order permutation test (1000); marks = FDR-BH q across the 4 ROIs per row and model",
                stats=stats_, note="Roth & Merriam (2023) Fig. 1E: no trend in adjacent-session performance = stable measurement quality")
    label_panels(fig, [(axs[i_, 0], "ABCDEFG"[i_]) for i_ in range(len(ROWS_))])   # one letter per row
    save_fig(fig, name, meta, rows); plt.show()
    return stats_


# ==== Reliability: similarity between adjacent sessions (lag 1), SP vs TS ====
def figure_lag1(name, get, measures, models=("SP", "TS"), title="Similarity between adjacent sessions (lag 1)"):
    """Per measure: lag-1 value per ROI for SP and TS (bars = mean, dots = subjects); paired Wilcoxon SP vs TS per ROI, FDR over ROIs.
    The absolute level tells how reliable each model's simulated responses are; it does not measure drift."""
    fig, axs = plt.subplots(1, len(measures), figsize=(W_FULL * (0.5 * len(measures) if len(measures) > 1 else 0.7), 2.8), squeeze=False)
    rows, stats_ = [], {}
    for ax, (mtag, key, mlab, sign, rel) in zip(axs[0], measures):
        vals = {m: [np.array([lag_curve(G)[0] for G in get(m, key, r)]) if get(m, key, r) is not None else None for r in ROIS] for m in models}
        bars_with_subjects(ax, np.arange(len(ROIS)), [vals[m] for m in models], [COL[m] for m in models], [LABEL.get(m, m) for m in models])
        ps = []
        for ri, r in enumerate(ROIS):
            a, b = vals[models[0]][ri], vals[models[1]][ri]
            ps.append(float(wilcoxon(a, b).pvalue) if a is not None and b is not None and len(a) == len(b) else np.nan)
        qs = fdr_bh(np.nan_to_num(ps, nan=1.0))
        lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.15 * (hi - lo))
        for ri, (p_, q_) in enumerate(zip(ps, qs)):
            if np.isfinite(p_): ax.text(ri, hi + 0.04 * (hi - lo), stars(q_), ha="center", fontsize=8.5)
        ax.set_ylabel(f"{mlab}, lag 1")
        if len(measures) > 1: ax.set_title(MEASURE_TITLE.get(mtag, mlab))
        stats_[mlab] = {r: dict(p=p_, q=float(q_)) for r, p_, q_ in zip(ROIS, ps, qs)}
        for m in models:
            for r, v in zip(ROIS, vals[m]):
                if v is not None: rows += [dict(measure=mlab, model=m, roi=r, subject=SUBJECTS[i], lag1=x_) for i, x_ in enumerate(v)]
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in models]
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h, [LABEL.get(m, m) for m in models], loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, 0.0), frameon=False)
    save_fig(fig, name, dict(figure=name, test="paired Wilcoxon SP vs TS per ROI (8 subjects), FDR-BH over ROIs", stats=stats_), rows); plt.show()
    return stats_


# ==== Which inputs exist? (run before making figures) ====
VOXEL_RULE_DATE = "2026-12-03"   # pRF R2 voxel rule committed to SP notebook 6 and TS save_perm_pop_TS

def check_inputs():
    """Count, for every input the figure notebooks read, how many of the 32 subject x ROI files exist,
    and name the notebook that makes any that are missing."""
    def count(paths):
        paths = list(paths); have = [p for p in paths if os.path.exists(p)]
        return len(have), len(paths), min((os.path.getmtime(p) for p in have), default=None)
    def globcount(pats):
        pats = list(pats); have = [g[0] for g in (glob.glob(p) for p in pats) if g]
        return len(have), len(pats), min((os.path.getmtime(p) for p in have), default=None)
    SR = [(s, r) for s in SUBJECTS for r in ROIS]
    rows = []
    def add(level, cond, nm, maker):
        old = time.strftime("%Y-%m-%d", time.localtime(nm[2])) if nm[2] else "-"
        stale = level == "population/RDM" and nm[2] is not None and old < VOXEL_RULE_DATE
        status = "ok" if nm[0] == nm[1] else ("MISSING all" if nm[0] == 0 else "partial")
        rows.append((level, cond, nm[0], nm[1], status + (", RE-RUN (before voxel-rule fix)" if stale else ""), old, maker))
    sv = lambda folder, z: count((folder + f"regressPrfSplit_session_v{SP_VREG[r]}_sub{s}{z}.pkl") for s, r in SR)
    add("single voxel", "SP raw", sv(SP_SESS, ""), "SP 2/3 (session-wise regression)")
    add("single voxel", "SP zeroMean", sv(SP_SESS, "_zeroMean"), "SP 2/3, to_zscore=2")
    add("single voxel", "SP equalStd", sv(SP_SESS, "_equalStd"), "SP 2/3, to_zscore=3")
    add("single voxel", "SP background", sv(SP_SESS_BG, ""), "SP 2/3, 256_with_background")
    add("single voxel", "SP 6 levels", sv(SP_SESS_6LEV, ""), "SP 2/3, 256_no_background_6levels")
    add("single voxel", "TS k1", globcount(FITS + f"S{s:02d}/FAST_CROSS_SESSION/S{s:02d}_{r}_texture_pyramid_OLS_4ori_4sf_"
                                           f"pcaHL_HendersonGroups_{r}_{TS_TAG}_use_nsd_grid5_pRFs_*cross_session.h5py" for s, r in SR),
        "TS run/fit_cross_session_k1.sh")
    tag = POP_MEASURES["Population response similarity"][0]
    pop = lambda model, match, z="", folder=None: count(_pop_file(model, s, r, tag, match, z, folder)[0] for s, r in SR)
    add("population/RDM", "SP raw", pop("SP", False), "SP 6 (256_no_background, to_zscore=0)")
    add("population/RDM", "SP zeroMean", pop("SP", False, "_zeroMean"), "SP 6, to_zscore=2")
    add("population/RDM", "SP equalStd", pop("SP", False, "_equalStd"), "SP 6, to_zscore=3")
    add("population/RDM", "SP matched voxels", pop("SP", True), "SP 6, MATCH_VOX=True")
    add("population/RDM", "SP background", pop("SP", False, "", SP_SESS_BG), "SP 5 then 6, 256_with_background")
    add("population/RDM", "SP 6 levels", pop("SP", False, "", SP_SESS_6LEV), "SP 5 then 6, 256_no_background_6levels")
    add("population/RDM", "TS k1 (" + TS_TAG + TS_POP_SUFFIX + ")", pop("TS", False), "TS save_perm_pop_TS")
    pv = "/content/drive/MyDrive/V1_Drift/plots/single_voxel_roth_style/voxel_quality_cache_v3_nsdsize.pkl"
    add("voxel quality", "per-voxel cache (F3 S5-S6)", count([pv]), "analysis/single_voxel_drift_roth_style, voxel-quality section")
    df = pd.DataFrame(rows, columns=["level", "condition", "found", "expected", "status", "oldest file", "made by"])
    print(f"Population/RDM files must be newer than the voxel-rule fix ({VOXEL_RULE_DATE}: pRF R2 > 0 in SP notebook 6 and TS save_perm_pop_TS).")
    print(df.to_string(index=False))
    return df


# ==== Methods schematic: how each drift matrix is built (single voxel, population, representational geometry) ====
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, ConnectionPatch, Rectangle

def _strip(ax, x, y, w, h, vals, cmap="Greys", edge="#555555", vmin=0, vmax=1, zorder=2):
    """A grid of cells drawn as vector rectangles at (x, y), size (w, h), in data units of ax (NaN = light grey).
    Vector cells stay exactly inside the frame at any size, unlike a resampled image."""
    V = np.atleast_2d(np.asarray(vals, float)); nr, nc = V.shape; cw, ch = w / nc, h / nr
    cm = mpl.colormaps[cmap]; nrm = mpl.colors.Normalize(vmin, vmax)
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="none", zorder=zorder))
    for i_ in range(nr):
        for j_ in range(nc):
            v = V[i_, j_]; fc = "#d9d9d9" if not np.isfinite(v) else cm(nrm(v))
            ax.add_patch(Rectangle((x + j_ * cw, y + (nr - 1 - i_) * ch), cw, ch, fc=fc, ec="white", lw=0.3, zorder=zorder))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=edge, lw=0.7, zorder=zorder + 0.5))

def _arrow(ax, p0, p1, fig=None, ax1=None, rad=0.0, both=False):
    st = "<|-|>" if both else "-|>"
    if ax1 is None:
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=st, mutation_scale=9, color="#6b6b6b", lw=1.0, zorder=4,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    else:
        fig.add_artist(ConnectionPatch(xyA=p0, coordsA=ax.transData, xyB=p1, coordsB=ax1.transAxes, arrowstyle=st,
                                       mutation_scale=9, color="#6b6b6b", lw=1.0, connectionstyle=f"arc3,rad={rad}", zorder=4))

def _mini_rdm(rng, n=8):
    X = rng.normal(0, 1, (n, 4)); D = 1 - np.corrcoef(X); np.fill_diagonal(D, np.nan); return D

def figure_drift_schematic(name, get_sv, get_pop, model="SP", roi="V1", rdm_example=None):
    """Methods figure: three rows (single-voxel cross-session prediction; population response similarity; RDM similarity).
    Left: a drawn schematic of the computation; right: the real group-mean session x session matrix (model, roi).
    rdm_example: the F5 bridge dict (collect_pop_bridge) -> the RDM row shows real RDMs of 8 example images (thumbnails on the
    edges) for session 1 and session j instead of drawn ones."""
    rng = np.random.default_rng(4)
    tall = rdm_example is not None
    fig = plt.figure(figsize=(W_FULL, 9.3 if tall else 8.4))                 # tall version fits the A4 text height (24.7 cm)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.6, 1.0], height_ratios=[1, 1, 1.75 if tall else 1], wspace=0.3, hspace=0.35, left=0.02, right=0.9, top=0.94, bottom=0.05)
    fig.suptitle(f"How the drift matrices are built ({model}, {roi})", fontsize=12, fontweight="bold", y=0.995)
    rows = [("Single voxel: cross-session prediction", (model, "val_r2", get_sv), "cvR²", ("test session", "train session"),
             "cell = cvR² of the session-i model on session j\n(median over voxels)"),
            ("Population: response similarity", (model, "Population response similarity", get_pop), "mean r", ("session", "session"),
             "cell = r between two sessions' predicted\npatterns (mean over 100 images)"),
            ("Representational geometry (RDM)", (model, "RDM (1−r), Spearman", get_pop), "Spearman ρ", ("session", "session"),
             "cell = Spearman ρ between two sessions' RDMs\n(all 100 images)")]
    meta = dict(figure=name, model=model, roi=roi, matrices="group mean over subjects; schematic panels are illustrations, not data")
    for r, (title, (m, key, get), cl, names, foot) in enumerate(rows):
        ytop = 8.2 if (r == 2 and tall) else 7.0                             # RDM row with real RDMs: more room for larger matrices
        axS = fig.add_subplot(gs[r, 0]); axS.set_xlim(0, 10); axS.set_ylim(-0.6, ytop); axS.axis("off")
        sch_ax = (sch_ax if r else []) + [axS]                               # panel letters: one per row
        axS.text(0, ytop, title, ha="left", va="top", fontsize=10.5, fontweight="bold")
        axS.text(0.1, -0.6, foot, ha="left", va="bottom", fontsize=7.5, color="#555555", linespacing=1.1)
        axM = fig.add_subplot(gs[r, 1])
        Gs = get(m, key, roi)
        if Gs is not None:
            G = np.nanmean(np.asarray(Gs, float), 0); M = G.copy(); np.fill_diagonal(M, np.nan)
            lo, hi = np.nanpercentile(M, [2, 98])
            im = axM.imshow(M, cmap=_cmap_grey_diag(), vmin=lo, vmax=hi, interpolation="nearest")
            cb = plt.colorbar(im, ax=axM, fraction=0.046, pad=0.04); cb.set_ticks([lo, hi]); cb.ax.set_yticklabels(_short2(lo, hi))
            cb.ax.tick_params(labelsize=8, length=2); cb.set_label(cl, fontsize=8.5, labelpad=-4); cb.outline.set_linewidth(0.4)
        axM.set_xticks([0, NSESS - 1]); axM.set_xticklabels([1, NSESS]); axM.set_yticks([0, NSESS - 1]); axM.set_yticklabels([1, NSESS])
        axM.set_title("session × session matrix", fontsize=8.5, pad=4, fontweight="normal")   # header, like the schematic's column headers
        axM.set_xlabel(names[0], labelpad=0); axM.set_ylabel(names[1], labelpad=0)
        for sp_ in axM.spines.values(): sp_.set_visible(False)
        if r == 0:      # train on session i, predict session j, compare with the measured responses of session j
            _strip(axS, 0.3, 4.6, 3.4, 0.45, rng.random((1, 12))); axS.text(2.0, 5.3, "session i (train)", ha="center", fontsize=8.5)
            axS.text(2.0, 4.45, "measured responses to its images", ha="center", va="top", fontsize=7, color="#555555")
            axS.add_patch(FancyBboxPatch((1.4, 2.2), 1.2, 0.6, boxstyle="round,pad=0.05", fc="white", ec="#555555", lw=0.8))
            axS.text(2.0, 2.5, "model", ha="center", va="center", fontsize=8.5)
            _arrow(axS, (2.0, 3.85), (2.0, 2.9))
            _strip(axS, 5.4, 4.6, 3.4, 0.45, rng.random((1, 12))); axS.text(7.1, 5.3, "session j (test)", ha="center", fontsize=8.5)
            axS.text(7.1, 4.45, "measured", ha="center", va="top", fontsize=7, color="#555555")
            _strip(axS, 5.4, 1.4, 3.4, 0.45, rng.random((1, 12))); axS.text(7.1, 1.25, "predicted", ha="center", va="top", fontsize=7, color="#555555")
            _arrow(axS, (2.65, 2.4), (5.35, 1.65)); axS.text(3.9, 1.55, "predict", ha="center", va="top", fontsize=7.5, color="#555555")
            _arrow(axS, (7.1, 4.05), (7.1, 1.95), both=True); axS.text(7.3, 3.0, "cvR²", ha="left", va="center", fontsize=9, fontweight="bold")
            _arrow(axS, (8.9, 3.0), (9.95, 3.0))
        elif r == 1:    # simulated population response to one image in every session -> session x session correlation, per image
            base = rng.random((1, 14))
            for y_, l_ in zip([4.7, 4.1, 3.5, 1.7], ["session 1", "session 2", "session 3", "session 30"]):
                _strip(axS, 1.6, y_, 2.8, 0.4, np.clip(base + rng.normal(0, 0.12, base.shape), 0, 1)); axS.text(1.5, y_ + 0.2, l_, ha="right", va="center", fontsize=8)
            axS.text(3.0, 2.6, "⋮", ha="center", va="center", fontsize=12)
            axS.text(3.0, 5.25, "predicted response\nto image 1", ha="center", fontsize=8.5, linespacing=1.05)
            axS.text(3.0, 1.55, "voxels", ha="center", va="top", fontsize=7, color="#555555")
            for q in range(4)[::-1]:          # stack of session x session correlation matrices, one per image
                x0, y0 = 6.1 + 0.25 * q, 1.4 + 0.25 * q
                Cm = 0.7 + 0.3 * rng.random((8, 8)); Cm = (Cm + Cm.T) / 2; np.fill_diagonal(Cm, np.nan)
                _strip(axS, x0, y0, 2.3, 2.3, Cm, cmap="Greys_r", vmin=0.55, vmax=1, zorder=10 - 2 * q)
            axS.text(7.6, 4.75, "session × session r,\none per image", ha="center", fontsize=8.5, linespacing=1.05)
            axS.text(7.25, 1.25, "mean over 100 images", ha="center", va="top", fontsize=7, color="#555555")
            _arrow(axS, (4.5, 3.6), (6.05, 2.7))
            _arrow(axS, (9.25, 2.9), (9.95, 2.9))
        elif rdm_example is not None:   # real RDMs of a few example images, session 1 and session j
            B = rdm_example; ex = B["ex"]; n_ = len(ex); j = B["j"]
            subs = [B["rdm0"][np.ix_(ex, ex)].copy(), B["rdmj"][np.ix_(ex, ex)].copy()]
            for M_ in subs: np.fill_diagonal(M_, np.nan)
            vlo = np.nanmin([np.nanmin(M_) for M_ in subs]); vhi = np.nanmax([np.nanmax(M_) for M_ in subs])
            SZ = 3.2                                                         # RDM size (data units): thumbnails scale with it
            axS.text(2.8, 7.0, "predicted\nresponses", ha="center", va="center", fontsize=8.5, linespacing=1.05)
            axS.text(6.25, 7.35, f"RDM (1 − r)\nimages × images", ha="center", va="center", fontsize=8.5, linespacing=1.05)
            for q, (y_, l_, M_) in enumerate(zip([3.4, -0.1], ["session 1", f"session {j + 1}"], subs)):
                yc = y_ + SZ / 2
                _strip(axS, 1.7, yc - 0.6, 2.2, 1.2, rng.random((5, n_))); axS.text(1.05, yc, l_, ha="right", va="center", fontsize=8.5)
                axS.text(1.45, yc, "voxels", ha="center", va="center", rotation=90, fontsize=7.5, color="#555555")   # rows
                axS.text(2.8, yc - 0.7, "images", ha="center", va="top", fontsize=7.5, color="#555555")              # columns
                _arrow(axS, (3.95, yc), (4.2, yc))
                ai = axS.inset_axes([4.65, y_, SZ, SZ], transform=axS.transData); ai.set_box_aspect(1)
                ai.imshow(M_, cmap=_cmap_grey_diag("Greys"), vmin=vlo, vmax=vhi, interpolation="nearest")   # grey: colour is kept for the session x session results
                ai.set_xticks([]); ai.set_yticks([])
                for sp_ in ai.spines.values(): sp_.set_edgecolor("#555555"); sp_.set_linewidth(0.7)
                if q == 0:                                                   # how one RDM cell is made: two image columns -> 1 - r
                    ka, kb, cw_ = 1, 4, 2.2 / n_
                    for k_, c_ in ((ka, "#E69F00"), (kb, "#CC79A7")):
                        axS.add_patch(Rectangle((1.7 + k_ * cw_, yc - 0.6), cw_, 1.2, fill=False, ec=c_, lw=1.6, zorder=4))
                    from matplotlib.patches import Rectangle as _R
                    ai.add_patch(_R((kb - 0.5, ka - 0.5), 1, 1, fill=False, ec="#111111", lw=1.6, zorder=5))
                if B.get("thumbs"):
                    for k_, th in enumerate(B["thumbs"]):
                        for pos in ([k_ / n_, 1.02, 1 / n_, 1 / n_], [-1.02 / n_ - 0.02, 1 - (k_ + 1) / n_, 1 / n_, 1 / n_]):
                            a_ = ai.inset_axes(pos); a_.imshow(th, cmap="gray", interpolation="bilinear"); a_.axis("off")
            _arrow(axS, (7.75, 4.6), (7.75, 1.6), rad=-0.3, both=True)
            axS.text(8.55, 3.1, f"Spearman\nρ = {B['rho']:.2f}", ha="left", va="center", fontsize=8.5, fontweight="bold", linespacing=1.05)   # clear of the arrow
            _arrow(axS, (9.0, 1.9), (9.98, 1.9))
        else:           # drawn: per session: voxels x images -> RDM; RDMs of two sessions compared with Spearman rho
            for y_, l_ in zip([4.1, 2.5, 0.9], ["session 1", "session 2", "session 30"]):
                _strip(axS, 1.6, y_, 2.2, 1.0, rng.random((5, 10))); axS.text(1.5, y_ + 0.5, l_, ha="right", va="center", fontsize=8)
                D = _mini_rdm(rng, 6); _strip(axS, 5.4, y_, 1.0, 1.0, D, cmap="Greys_r", vmin=0, vmax=np.nanmax(D))
                _arrow(axS, (3.85, y_ + 0.5), (5.35, y_ + 0.5))
            axS.text(2.7, 5.25, "predicted responses\n(voxels × images)", ha="center", fontsize=8, linespacing=1.05)
            axS.text(5.9, 5.25, "RDM\n(1 − r)", ha="center", fontsize=8, linespacing=1.05)
            _arrow(axS, (6.45, 4.6), (6.45, 1.4), rad=-0.45, both=True); axS.text(7.15, 3.0, "Spearman\nρ", ha="left", va="center", fontsize=9, fontweight="bold", linespacing=1.05)
            _arrow(axS, (9.25, 3.0), (9.95, 3.0))
        axS.set_aspect("auto"); axS.set_xlim(0, 10); axS.set_ylim(-0.6, ytop)
    label_panels(fig, [(a_, "ABC"[k_]) for k_, a_ in enumerate(sch_ax)])
    save_fig(fig, name, meta, []); plt.show()
    return meta


# ==== Follow-up checks (F7): session quality as a confound; the scale of Euclidean distances ====
BAD_SESSIONS = list(range(19, 25))          # 0-based: sessions 20-25, the shared quality dip (Fig. S6)

def _resid(y, X):
    X = np.column_stack([np.ones(len(y))] + [np.asarray(x, float) for x in X])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

def drift_generic(Gs, sign, keep=None, qs=None, nperm=NPERM, seed=0):
    """Drift strength per subject on a subset of sessions (keep, 0-based; lag = true session distance), optionally as the
    partial correlation with lag controlling for session quality (q_i + q_j; qs = per-subject vectors of length NSESS).
    Null: the order of the kept sessions is permuted (matrix and quality move together; lag stays), same orders for all
    subjects; one-sided p on the group mean, p = (k+1)/(N+1)."""
    keep = np.arange(NSESS) if keep is None else np.asarray(keep)
    n = len(keep); L = np.abs(np.subtract.outer(keep, keep)).astype(float); off = ~np.eye(n, dtype=bool)
    rng = np.random.default_rng(seed); perms = [np.arange(n)] + [rng.permutation(n) for _ in range(nperm)]
    def stat(G, q, p):
        y = G[np.ix_(p, p)][off]
        if q is None: return sign * np.corrcoef(y, L[off])[0, 1]
        qq = q[p]; c = np.add.outer(qq, qq)[off]
        return sign * np.corrcoef(_resid(y, [c]), _resid(L[off], [c]))[0, 1]
    vals = np.array([[stat(np.asarray(G, float)[np.ix_(keep, keep)], None if qs is None else np.asarray(qs[s], float)[keep], p)
                      for p in perms] for s, G in enumerate(Gs)])           # subjects x (1 + nperm)
    obs, null = vals[:, 0], vals[:, 1:].mean(0)
    return dict(subj=obs, mean=float(obs.mean()), p=float((np.sum(null >= obs.mean()) + 1) / (nperm + 1)))

def quality_partial(Gs, qs):
    """Per subject: partial correlation of the cell values with session quality (q_i + q_j), controlling for lag."""
    out = []
    for G, q in zip(Gs, qs):
        G = np.asarray(G, float); q = np.asarray(q, float); c = np.add.outer(q, q)[OFF]
        out.append(np.corrcoef(_resid(G[OFF], [lag[OFF]]), _resid(c, [lag[OFF]]))[0, 1])
    return np.array(out)

CHECK_MEASURES = [("Single voxel", "sv", "val_r2", "Single voxel, cvR²", -1.0), ("Single voxel", "sv", "val_cc", "Single voxel, Pearson's r", -1.0),
                  ("Population", "pop", "Population response similarity", "Population, similarity", -1.0)] + \
                 [("Representational geometry", "pop", k, MEASURE_TITLE[t].replace("RDMs ", "RDM ").replace(" compared with ", ", "), s)
                  for t, k, _, s, _ in RDM_MEASURES_D]

def quality_checks(name, SV, P, models=("SP", "TS"), bad=BAD_SESSIONS):
    """Check 1: is drift explained by session quality? Per measure, model and ROI: drift strength as in the main
    analysis; after partialling out the quality of the two sessions (within-session R2, q_i + q_j); and without the
    sessions of the quality dip. FDR across ROIs within each measure, model and version."""
    keep = [s for s in range(NSESS) if s not in set(bad)]
    rows, res = [], {}
    for lvl, src, key, lab, sign in CHECK_MEASURES:
        for m in models:
            for roi in ROIS:
                Gs = SV.get((m, roi, key)) if src == "sv" else P.get((m, key, roi))
                Q = SV.get((m, roi, "val_r2"))
                if Gs is None or Q is None: continue
                qs = [np.diag(np.asarray(G, float)) for G in Q][:len(Gs)]
                a = drift_generic(Gs, sign); b = drift_generic(Gs, sign, qs=qs); c = drift_generic(Gs, sign, keep=keep)
                qp = quality_partial(Gs, qs)
                res[(lab, m, roi)] = dict(level=lvl, plain=a, quality=b, excl=c, quality_r=qp)
        for m in models:
            for v in ("plain", "quality", "excl"):
                ks = [k for k in res if k[0] == lab and k[1] == m]
                for k, q in zip(ks, fdr_bh([res[k][v]["p"] for k in ks])): res[k][v]["q"] = float(q)
    for (lab, m, roi), d in res.items():
        rows.append(dict(level=d["level"], measure=lab, model=m, roi=roi,
                         drift_r=d["plain"]["mean"], q=d["plain"]["q"],
                         drift_r_quality_controlled=d["quality"]["mean"], q_quality_controlled=d["quality"]["q"],
                         drift_r_without_sessions_20_25=d["excl"]["mean"], q_without_sessions_20_25=d["excl"]["q"],
                         cell_vs_quality_partial_r=float(np.mean(d["quality_r"]))))
    labs = list(dict.fromkeys(k[0] for k in res))
    fig, axs = plt.subplots(len(labs), len(models), figsize=(W_FULL * 1.25, 1.75 * len(labs) + 1.0), squeeze=False, sharex=True)
    marks = []
    vers = [("plain", "as in the main analysis", "o", 1.0, True), ("quality", "session quality accounted for", "s", 0.75, True),
            ("excl", "without sessions 20–25", "D", 0.5, False)]
    for i, lab in enumerate(labs):
        for j, m in enumerate(models):
            ax = axs[i, j]; c0 = COL[model_base(m)]
            for k_, (v, vl, mk, sh, filled) in enumerate(vers):
                xs = np.arange(len(ROIS)) + (k_ - 1) * 0.22
                mu = [res[(lab, m, r)][v]["mean"] if (lab, m, r) in res else np.nan for r in ROIS]
                se = [sem(res[(lab, m, r)][v]["subj"]) if (lab, m, r) in res else np.nan for r in ROIS]
                col = mpl.colors.to_hex(sh * np.array(mpl.colors.to_rgb(c0)) + (1 - sh) * np.ones(3))
                ax.errorbar(xs, mu, yerr=se, fmt=mk, ms=4.5, color=col, mfc=col if filled else "white", mew=1.1, capsize=0, lw=1.0)
                marks.append((ax, xs, mu, se, [res[(lab, m, r)][v]["q"] if (lab, m, r) in res else 1.0 for r in ROIS]))
            ax.axhline(0, color="#999999", lw=0.5, zorder=0)
            ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS); ax.yaxis.set_major_formatter(TICKFMT)
            if j == 0: ax.set_ylabel(lab.replace(", ", ",\n") + "\ndrift (r)", fontsize=8, linespacing=1.1)
            if i == 0: ax.set_title(LABEL.get(m) or CTRL_HEADER.get(m, m), fontsize=10)
    for ax, xs, mu, se, qv in marks:                                         # * above each version that drifts (FDR q < 0.05)
        lo_, hi_ = ax.get_ylim(); pad = 0.04 * (hi_ - lo_)
        for x_, m_, s_, q_ in zip(xs, mu, se, qv):
            if q_ < 0.05 and np.isfinite(m_): ax.text(x_, m_ + (s_ if np.isfinite(s_) else 0) + pad, "*", ha="center", va="center", fontsize=8.5)
        ax.set_ylim(lo_, hi_ + 2 * pad)
    h = [plt.Line2D([], [], marker=mk, ls="none", color="#555555", mfc="#555555" if f else "white", ms=5) for _, _, mk, _, f in vers]
    fig.legend(h, [vl for _, vl, _, _, _ in vers], loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Drift after accounting for session quality", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0.04, 1, 0.97))
    meta = dict(figure=name, quality="within-session R2 of each session (diagonal of the single-voxel cvR2 matrix, same model and ROI)",
                quality_controlled="partial correlation of the cell values with lag, controlling for q_i + q_j; null permutes session order (quality moves with its session)",
                excluded_sessions=[s + 1 for s in bad], star="* q < 0.05, FDR across ROIs within measure, model and version")
    save_fig(fig, name, meta, rows); plt.show()
    return res

QUALITY_SUMMARY_MEASURES = [("Single voxel, cvR²", "voxel\ncvR²"), ("Population, similarity", "population"),
                            ("RDM (1 − r), Spearman ρ", "RDM\nrank\n1 − r"), ("RDM (1 − r), RMSE", "RDM\nRMSE\n1 − r"),
                            ("RDM (Euclidean), RMSE", "RDM\nRMSE\nEuclid.")]   # only measures that drift in the main analysis (Amit, 2026-12-24)

def quality_summary(name, res, models=("SP", "TS"), bad=BAD_SESSIONS):
    """Thesis figure of the session-quality check: drift strength for the measures that drift in the main analysis, as in
    the main analysis, with session quality accounted for (partial correlation with lag, controlling for q_i + q_j) and
    without sessions 20-25. Per subject the mean over V1-hV4, then mean +/- SEM over subjects; the three versions of one
    measure are joined by a grey line, so a change shows as a slope. Per-ROI values and q in the CSV of quality_checks."""
    vers = [("plain", "main analysis", "o", 1.0, True), ("quality", "session quality accounted for", "s", 0.7, True),
            ("excl", f"without sessions {bad[0] + 1}–{bad[-1] + 1}", "D", 0.45, False)]
    fig, axs = plt.subplots(1, len(models), figsize=(W_FULL, 2.9), sharey=True)
    rows = []
    for j, m in enumerate(models):
        ax = axs[j]; c0 = COL[model_base(m)]
        for i, (lab, short) in enumerate(QUALITY_SUMMARY_MEASURES):
            ks = [(lab, m, r) for r in ROIS if (lab, m, r) in res]
            if not ks: continue
            pts = []
            for k_, (v, vl, mk, sh, filled) in enumerate(vers):
                S = np.mean([res[k][v]["subj"] for k in ks], 0)              # per subject: mean over ROIs
                xx = i + (k_ - 1) * 0.22; mu, se = S.mean(), sem(S); pts.append((xx, mu))
                col = mpl.colors.to_hex(sh * np.array(mpl.colors.to_rgb(c0)) + (1 - sh) * np.ones(3))
                ax.errorbar([xx], [mu], yerr=[se], fmt=mk, ms=5, color=col, mfc=col if filled else "white", mew=1.1, capsize=0, lw=1.0, zorder=3)
                rows.append(dict(model=m, measure=lab, version=v, mean_over_rois=float(mu), sem=float(se),
                                 n_rois_q05=int(sum(res[k][v]["q"] < 0.05 for k in ks))))
            ax.plot(*zip(*pts), color="#888888", lw=1.0, zorder=2)
        ax.axhline(0, color="#999999", lw=0.5, zorder=0)
        ax.set_xticks(range(len(QUALITY_SUMMARY_MEASURES))); ax.set_xticklabels([s_ for _, s_ in QUALITY_SUMMARY_MEASURES], linespacing=1.0)
        ax.yaxis.set_major_formatter(TICKFMT); ax.set_xlim(-0.45, len(QUALITY_SUMMARY_MEASURES) - 0.55)
        if j == 0: ax.set_ylabel("drift strength (r)")
        ax.set_title(m, fontsize=10, fontweight="bold")
    h = [plt.Line2D([], [], marker=mk, ls="none", color="#555555", mfc="#555555" if f else "white", ms=5) for _, _, mk, _, f in vers]
    fig.legend(h, [vl for _, vl, _, _, _ in vers], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Drift persists when session quality is accounted for", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0, 0.1, 1, 0.97), w_pad=0.3)
    meta = dict(figure=name, summary="per subject mean over V1-hV4 of drift r; mean +/- SEM over subjects",
                versions="main analysis; partial correlation with lag controlling for q_i + q_j; without sessions 20-25")
    label_panels(fig, [(a_, "AB"[k_]) for k_, a_ in enumerate(np.atleast_1d(axs))], align=True)
    save_fig(fig, name, meta, rows); plt.show()
    return meta

def euclid_scale(load_sim, models=("SP", "TS"), subjects=None, rois=None):
    """Per model, subject and ROI, from the simulated responses: per-session mean Euclidean distance between images and the
    session x session RMSE between RDMs, raw and after dividing each session's RDM by its mean distance (scale-free)."""
    from scipy.spatial.distance import pdist
    out = {}
    for m in models:
        for roi in (rois or ROIS):
            for s in (subjects or SUBJECTS):
                try: X = np.asarray(load_sim(m, s, roi), float)[:, :NSESS]
                except FileNotFoundError: continue
                D = np.array([pdist(X[:, k, :].T) for k in range(X.shape[1])])     # sessions x image pairs
                mdist = D.mean(1); Dn = D / mdist[:, None]
                rm = lambda A: np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).mean(-1))
                out.setdefault((m, roi), dict(mdist=[], raw=[], scaled=[]))
                out[(m, roi)]["mdist"].append(mdist); out[(m, roi)]["raw"].append(rm(D)); out[(m, roi)]["scaled"].append(rm(Dn))
    return out

def scale_checks(name, E, SV, models=("SP", "TS")):
    """Check 2: is the Euclidean RMSE drift a change in the overall size of the distances? Top: mean Euclidean distance per
    session (relative to each subject's mean; mean +- SEM), trend over sessions and correlation with session quality.
    Bottom (one panel): drift strength of the Euclidean RMSE per ROI, raw (filled) vs with each session's RDM divided by its
    mean distance (open); * FDR q < 0.05 across ROIs within model and version (session-order permutation test)."""
    x = np.arange(1, NSESS + 1); rows, stats_ = [], {}
    fig = plt.figure(figsize=(W_FULL, 4.6))
    gs = fig.add_gridspec(2, len(ROIS), height_ratios=[1, 1.1], hspace=0.7, wspace=0.35, left=0.12, right=0.98, top=0.88, bottom=0.17)
    for j, roi in enumerate(ROIS):
        ax = fig.add_subplot(gs[0, j])
        for m in models:
            if (m, roi) not in E: continue
            Mn = np.array([v / v.mean() for v in E[(m, roi)]["mdist"]]); mu, se = Mn.mean(0), sem(Mn)
            ax.fill_between(x, mu - se, mu + se, color=COL[model_base(m)], alpha=0.2, lw=0)
            ax.plot(x, mu, color=COL[model_base(m)], marker=MARK.get(m, "o"), ms=2, lw=1.1)
            tr = [np.corrcoef(v, x)[0, 1] for v in E[(m, roi)]["mdist"]]
            Q = SV.get((m, roi, "val_r2")); qr = [np.corrcoef(v, np.diag(np.asarray(G, float)))[0, 1] for v, G in zip(E[(m, roi)]["mdist"], Q)] if Q is not None else []
            null = np.array([np.mean([np.corrcoef(v[p], x)[0, 1] for v in E[(m, roi)]["mdist"]]) for p in PERMS])
            ptr = (np.sum(np.abs(null) >= abs(np.mean(tr))) + 1) / (len(null) + 1)
            raw = drift_generic(E[(m, roi)]["raw"], +1.0); sc = drift_generic(E[(m, roi)]["scaled"], +1.0)
            stats_[(m, roi)] = dict(trend_r=float(np.mean(tr)), trend_p=float(ptr), quality_r=float(np.mean(qr)) if qr else np.nan,
                                    rmse_raw=raw, rmse_scale_free=sc)
        ax.axhline(1, color="#999999", lw=0.5, zorder=0); ax.set_title(roi); ax.set_xticks([1, 15, NSESS]); ax.yaxis.set_major_formatter(TICKFMT)
        if j == 0: ax_top0 = ax
        ax.set_xlabel("session", labelpad=0)
        if j == 0: ax.set_ylabel("mean distance\n(relative to mean)")
    for m in models:                                                         # FDR across ROIs, per model and version
        for key_ in ("rmse_raw", "rmse_scale_free"):
            ks = [r for r in ROIS if (m, r) in stats_]
            for r, q in zip(ks, fdr_bh([stats_[(m, r)][key_]["p"] for r in ks])): stats_[(m, r)][key_]["q"] = float(q)
    for (m, roi), d in stats_.items():
        rows.append(dict(model=m, roi=roi, mean_distance_trend_r=d["trend_r"], trend_p=d["trend_p"], mean_distance_vs_quality_r=d["quality_r"],
                         rmse_drift_raw=d["rmse_raw"]["mean"], p_raw=d["rmse_raw"]["p"], q_raw=d["rmse_raw"]["q"],
                         rmse_drift_scale_free=d["rmse_scale_free"]["mean"], p_scale_free=d["rmse_scale_free"]["p"], q_scale_free=d["rmse_scale_free"]["q"]))
    ax = fig.add_subplot(gs[1, :]); top = 0
    for i, roi in enumerate(ROIS):
        for k_, m in enumerate(models):
            if (m, roi) not in stats_: continue
            pts = []
            for v_, (key_, filled) in enumerate([("rmse_raw", True), ("rmse_scale_free", False)]):
                d = stats_[(m, roi)][key_]; xx = i + (k_ - 0.5) * 0.36 + (v_ - 0.5) * 0.14; mu, se = d["mean"], sem(d["subj"])
                ax.errorbar(xx, mu, yerr=se, fmt=MARK.get(m, "o"), ms=5, color=COL[model_base(m)],
                            mfc=COL[model_base(m)] if filled else "white", mew=1.1, capsize=0, zorder=3)
                if d["q"] < 0.05: ax.text(xx, mu + se + 0.008, "*", ha="center", va="bottom", fontsize=9)
                pts.append((xx, mu)); top = max(top, mu + se)
            ax.plot(*zip(*pts), color="#888888", lw=0.9, zorder=2)
    ax.axhline(0, color="#999999", lw=0.5, zorder=0)
    ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS); ax.set_xlim(-0.6, len(ROIS) - 0.4); ax.set_ylim(top=top + 0.05)
    ax.yaxis.set_major_formatter(TICKFMT); ax.set_ylabel("Euclidean RMSE\ndrift strength (r)")
    h = [plt.Line2D([], [], marker=MARK.get(m, "o"), ls="none", color=COL[model_base(m)], ms=5) for m in models] + \
        [plt.Line2D([], [], marker="o", ls="none", color="#555555", ms=5), plt.Line2D([], [], marker="o", ls="none", color="#555555", mfc="white", ms=5)]
    fig.legend(h, list(models) + ["distances as computed", "divided by the session's mean distance"], loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Euclidean RMSE drift is mostly a change in the size of the distances", fontsize=11, fontweight="bold")
    meta = dict(figure=name, trend="per subject r(mean distance, session number), group mean, two-sided session-order permutation test",
                quality="per subject r(mean distance, within-session R2)", drift="session-order permutation test as in the main analysis (sign: increase = drift); * FDR q < 0.05 across ROIs")
    label_panels(fig, [(ax_top0, "A"), (ax, "B")])                       # A: top row (mean distance), B: drift strength
    save_fig(fig, name, meta, rows); plt.show()
    return stats_


# ==== Follow-up checks (F8): baseline / gain / pattern; is the baseline shift shared by the region; subject consistency ====
def _nii(s, f):
    return nib.load(NSD + f"subj{s:02d}/func1pt8mm/{f}").get_fdata().ravel()

def _sp_voxel_arrays(s, roi, z=""):
    """Per voxel of the SP session-wise fits (notebook 2): measured session mean and SD of the betas [session, voxel],
    cross-session cvR2 and Pearson r [train, test, voxel], flat voxel indices."""
    fn = SP_SESS + f"regressPrfSplit_session_v{SP_VREG[roi]}_sub{s}{z}.pkl"
    if not os.path.exists(fn): return None
    with open(fn, "rb") as f: D = pickle.load(f)
    nsd = D["nsd"]; rr = D["rois"]
    for k in ("sessBetas", "sessStdBetas"):
        if k not in nsd: raise KeyError(f"{k} not saved in {fn} (keys: {sorted(nsd)})")
    cat = lambda k, ax: np.concatenate([np.asarray(nsd[k][rn]) for rn in rr], axis=ax)
    out = dict(vi=np.concatenate([np.asarray(nsd["roiInd"][rn]).ravel() for rn in rr]).astype(int),
               m=cat("sessBetas", 1)[:NSESS].astype(float), sd=cat("sessStdBetas", 1)[:NSESS].astype(float),
               coef=cat("voxOriCoef", 1)[:NSESS].astype(float))      # [session, voxel, 16 level x orientation (level fastest), low, high, constant]
    for key, name in [("r2oriSplit", "r2"), ("pearsonRori", "cc")]:
        out[name] = np.transpose(cat(key, 1)[:NSESS, :, :NSESS], (2, 0, 1)).astype(float)   # [data, vox, model] -> [train, test, vox]
    return out

def _ts_voxel_arrays(s, roi):
    fns = glob.glob(FITS + f"S{s:02d}/FAST_CROSS_SESSION/S{s:02d}_{roi}_texture_pyramid_OLS_4ori_4sf_"
                    f"pcaHL_HendersonGroups_{roi}_{TS_TAG}_use_{TS_PRF}_pRFs_*cross_session.h5py")
    if not fns: return None
    with h5py.File(fns[0], "r") as f:
        return dict(vi=np.asarray(f["voxel_index"]).ravel().astype(int),
                    r2=np.asarray(f["val_r2"][:NSESS, :NSESS, :, 0], float), cc=np.asarray(f["val_cc"][:NSESS, :NSESS, :, 0], float))

def _decompose(m, sd, r2, cc, c=None):
    """Error of the session-i model on session-j data, per voxel, as a fraction of session j's variance:
    1 - cvR2 = baseline + gain + pattern, with baseline = (mean_i - mean_j)^2 / sd_j^2, gain = (a - 1)^2,
    pattern = 2 a (1 - r_ij), a = sqrt(R2_ii) sd_i / sd_j (approximation: the model's mean prediction on new images is the
    training mean, and the SD of its predictions is the SD of its fitted values). c: per-session region-wide mean removed first.
    Returns the median over voxels of every term, [train, test]; diagonal NaN."""
    n = m.shape[0]; q = np.clip(np.einsum("iiv->iv", r2), 0, None)
    mm = m - (c[:, None] if c is not None else 0)
    sj = sd[None]; a = np.sqrt(q)[:, None] * sd[:, None] / sj
    T = dict(baseline=(mm[:, None] - mm[None]) ** 2 / sj ** 2, gain=(a - 1) ** 2, pattern=2 * a * (1 - cc), error=1 - r2)
    T["sum"] = T["baseline"] + T["gain"] + T["pattern"]
    out = {}
    for k, v in T.items():
        M = np.nanmedian(v, axis=2); M[np.eye(n, dtype=bool)] = np.nan; out[k] = M
    return out

def load_decomposition(models=("SP", "TS")):
    """Per subject and ROI (voxels with pRF R2 > 0): the median baseline / gain / pattern terms of the cross-session error
    for each model; the measured session means of the voxels (model-free), with eccentricity and pRF R2; the region-wide mean."""
    res = {}
    for s in SUBJECTS:
        pr2, ecc = _nii(s, "prf_R2.nii.gz"), _nii(s, "prf_eccentricity.nii.gz"); print("decomposition, S", s)
        for roi in ROIS:
            A = _sp_voxel_arrays(s, roi)
            if A is None: continue
            keep = np.isfinite(pr2[A["vi"]]) & (pr2[A["vi"]] > 0)
            m, sd = A["m"][:, keep], A["sd"][:, keep]; vi = A["vi"][keep]
            c = m.mean(1)                                                       # region-wide mean per session (what zeroROImean removes)
            res.setdefault(("betas", roi), []).append(dict(m=m, sd=sd, ecc=ecc[vi], pr2=pr2[vi], q_sp=np.einsum("iiv->iv", A["r2"][:, :, keep]),
                                                           coef=A["coef"][:, keep]))
            for model in models:
                if model == "SP": r2, cc, mv, sv = A["r2"][:, :, keep], A["cc"][:, :, keep], m, sd
                else:
                    B = _ts_voxel_arrays(s, roi)
                    if B is None: continue
                    pos = {v: i for i, v in enumerate(vi)}; j = np.array([pos.get(v, -1) for v in B["vi"]]); ok = j >= 0
                    r2, cc, mv, sv = B["r2"][:, :, ok], B["cc"][:, :, ok], m[:, j[ok]], sd[:, j[ok]]
                for k, M in _decompose(mv, sv, r2, cc).items(): res.setdefault((model, roi, k), []).append(M)
                res.setdefault((model, roi, "baseline_minus_region_mean"), []).append(_decompose(mv, sv, r2, cc, c=mv.mean(1))["baseline"])
    return res

DECOMP_TERMS = [("error", "error (1 − cvR²)", "o", 1.0, True), ("baseline", "baseline (voxel mean)", "s", 0.85, True),
                ("baseline_minus_region_mean", "baseline, region-wide mean removed", "s", 0.55, False),
                ("gain", "gain (response spread)", "^", 0.7, True), ("pattern", "pattern (1 − Pearson's r)", "D", 0.45, True)]

def decomposition_checks(name, Dc, SV, models=("SP", "TS")):
    """Check 1: drift of each term of the cross-session error (+ quality-controlled pattern), FDR across ROIs per term."""
    rows, res = [], {}
    for m in models:
        for key, lab, *_ in DECOMP_TERMS:
            for roi in ROIS:
                Gs = Dc.get((m, roi, key))
                if Gs is None: continue
                Gs = [np.where(np.isnan(G), 0, G) for G in Gs]
                res[(m, key, roi)] = drift_generic(Gs, +1.0)
                if key == "pattern":
                    qs = [np.diag(np.asarray(G, float)) for G in SV[(m, roi, "val_r2")]][:len(Gs)]
                    res[(m, "pattern_quality", roi)] = drift_generic(Gs, +1.0, qs=qs)
        for key in [k for k, *_ in DECOMP_TERMS] + ["pattern_quality"]:
            ks = [k for k in res if k[0] == m and k[1] == key]
            for k, q in zip(ks, fdr_bh([res[k]["p"] for k in ks])): res[k]["q"] = float(q)
    for (m, key, roi), d in res.items():
        ok = [np.corrcoef(a[OFF], b[OFF])[0, 1] for a, b in zip(Dc[(m, roi, "sum")], Dc[(m, roi, "error")])] if key == "error" else [np.nan]
        lev = [float(np.nanmedian(G[OFF])) for G in Dc[(m, roi, key if key != "pattern_quality" else "pattern")]]
        rows.append(dict(model=m, term=key, roi=roi, drift_r=d["mean"], p=d["p"], q=d["q"], n_positive=int(np.sum(d["subj"] > 0)),
                         level_median=float(np.mean(lev)), sum_vs_error_r=float(np.nanmean(ok))))
    terms = DECOMP_TERMS + [("pattern_quality", "pattern, session quality accounted for", "D", 0.45, False)]
    fig, axs = plt.subplots(1, len(models), figsize=(W_FULL * 1.25, 3.4), squeeze=False, sharey=True)
    for j, m in enumerate(models):
        ax = axs[0, j]; c0 = COL[model_base(m)]; w = 0.8 / len(terms)
        for k_, (key, lab, mk, sh, filled) in enumerate(terms):
            xs = np.arange(len(ROIS)) + (k_ - (len(terms) - 1) / 2) * w
            mu = [res[(m, key, r)]["mean"] if (m, key, r) in res else np.nan for r in ROIS]
            se = [sem(res[(m, key, r)]["subj"]) if (m, key, r) in res else np.nan for r in ROIS]
            col = mpl.colors.to_hex(sh * np.array(mpl.colors.to_rgb(c0)) + (1 - sh) * np.ones(3))
            ax.errorbar(xs, mu, yerr=se, fmt=mk, ms=4.5, color=col, mfc=col if filled else "white", mew=1.1, capsize=0, lw=1.0)
            for x_, m_, s_, r in zip(xs, mu, se, ROIS):
                if (m, key, r) in res and res[(m, key, r)]["q"] < 0.05: ax.text(x_, m_ + s_ + 0.01, "*", ha="center", va="bottom", fontsize=8.5)
        ax.axhline(0, color="#999999", lw=0.5, zorder=0); ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS)
        ax.set_title(LABEL.get(m, m)); ax.yaxis.set_major_formatter(TICKFMT)
        if j == 0: ax.set_ylabel("drift strength (r)")
    h = [plt.Line2D([], [], marker=mk, ls="none", color="#555555", mfc="#555555" if f else "white", ms=5) for _, _, mk, _, f in terms]
    fig.legend(h, [l for _, l, *_ in terms], loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Which part of the cross-session error drifts?", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0.12, 1, 0.95))
    meta = dict(figure=name, decomposition="1 - cvR2 = (mean_i - mean_j)^2/sd_j^2 + (a - 1)^2 + 2a(1 - r_ij), a = sqrt(R2_ii) sd_i/sd_j; "
                "mean and SD of the measured betas of each session; median over voxels (pRF R2 > 0) per session pair",
                approximation="model mean prediction on new images = training mean; SD of predictions = SD of fitted values; "
                "sum_vs_error_r = per subject r between the summed terms and the measured 1 - cvR2 across session pairs",
                region_mean="baseline after removing each session's mean over the region's voxels (what the zeroROImean normalization does)",
                test="drift r with lag (positive = the term grows with lag), session-order permutation test, FDR across ROIs per model and term")
    save_fig(fig, name, meta, rows); plt.show()
    return res

def baseline_checks(name, Dc):
    """Model-free, from the measured session means and SDs of the betas: (1) how much of the session-to-session change in
    voxel baselines is shared by the whole region (one value added to all voxels; first principal component); (2) does the
    baseline change of a voxel depend on its eccentricity or pRF R2; (3) does the response spread (gain) change over sessions."""
    from scipy.stats import spearmanr, wilcoxon
    rows, out = [], {}
    x = np.arange(NSESS)
    for roi in ROIS:
        for si, d in enumerate(Dc.get(("betas", roi), [])):
            Z = (d["m"] - d["m"].mean(0)) / d["sd"].mean(0)                 # baseline change per session, in units of the voxel's spread
            ss = np.sum(Z ** 2); add = 1 - np.sum((Z - Z.mean(1, keepdims=True)) ** 2) / ss
            sv = np.linalg.svd(Z, compute_uv=False); pc1 = sv[0] ** 2 / np.sum(sv ** 2)
            Lo = lag[OFF].astype(float)
            Bv = ((d["m"][:, None] - d["m"][None]) ** 2 / d["sd"][None] ** 2)[OFF]  # [pairs, voxels]
            Bc = (Bv - Bv.mean(0)) / (Bv.std(0) + 1e-12); Lc = (Lo - Lo.mean()) / Lo.std()
            vox_drift = (Bc * Lc[:, None]).mean(0)                          # per-voxel drift of the baseline term
            ok = np.isfinite(vox_drift) & np.isfinite(d["ecc"]) & np.isfinite(d["pr2"])
            g = np.median(d["sd"], axis=1); qm = np.nanmedian(np.clip(d["q_sp"], 0, None), axis=1)
            mabs = np.median(d["m"], axis=1)
            out.setdefault(roi, []).append(dict(
                shared_additive=add, shared_pc1=pc1,
                vox_drift_vs_ecc=spearmanr(vox_drift[ok], d["ecc"][ok])[0], vox_drift_vs_prf_r2=spearmanr(vox_drift[ok], d["pr2"][ok])[0],
                gain_trend=np.corrcoef(g, x)[0, 1], gain_vs_quality=(lambda ok: np.corrcoef(g[ok], qm[ok])[0, 1])(np.isfinite(qm) & np.isfinite(g)),
                region_mean_trend=np.corrcoef(mabs, x)[0, 1], gain_series=g / g.mean(), mean_series=mabs))
    for roi, L_ in baseline_vs_gain(Dc).items():
        for k in ["r_mean_signal_sd", "r_mean_sd", "mean_change_vs_sd_change"]:
            v = np.array([d[k] for d in L_]); p = wilcoxon(v)[1] if k != "mean_change_vs_sd_change" and len(v) > 5 else np.nan
            rows.append(dict(roi=roi, measure="baseline_vs_gain_" + k, mean=float(v.mean()), sem=float(sem(v)), n_positive=int(np.sum(v > 0)), n=len(v), wilcoxon_p=float(p)))
    for roi, L_ in out.items():
        for k in ["shared_additive", "shared_pc1", "vox_drift_vs_ecc", "vox_drift_vs_prf_r2", "gain_trend", "gain_vs_quality", "region_mean_trend"]:
            v = np.array([d[k] for d in L_])
            p = wilcoxon(v)[1] if k not in ("shared_additive", "shared_pc1") and len(v) > 5 else np.nan
            rows.append(dict(roi=roi, measure=k, mean=float(v.mean()), sem=float(sem(v)), n_positive=int(np.sum(v > 0)), n=len(v), wilcoxon_p=float(p)))
    dark = "#444444"
    fig, axs = plt.subplots(1, 3, figsize=(W_FULL * 1.35, 3.4), gridspec_kw=dict(wspace=0.85))
    xs = np.arange(len(ROIS))
    for k_, (k, lab, mk, f) in enumerate([("shared_additive", "one value for all voxels", "o", True), ("shared_pc1", "first principal component", "s", False)]):
        v = [[d[k] for d in out.get(r, [])] for r in ROIS]
        axs[0].errorbar(xs + (k_ - 0.5) * 0.25, [np.mean(a) for a in v], yerr=[sem(a) for a in v], fmt=mk, color=dark,
                        mfc=dark if f else "white", ms=5, capsize=0, label=lab)
    axs[0].set_ylim(0, 1); axs[0].set_ylabel("fraction of the change in\nvoxel baselines explained"); axs[0].set_title("Shared by the region?")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    for k_, (k, lab, mk, f) in enumerate([("vox_drift_vs_ecc", "eccentricity", "o", True), ("vox_drift_vs_prf_r2", "pRF R²", "s", False)]):
        v = [[d[k] for d in out.get(r, [])] for r in ROIS]
        axs[1].errorbar(xs + (k_ - 0.5) * 0.25, [np.mean(a) for a in v], yerr=[sem(a) for a in v], fmt=mk, color=dark,
                        mfc=dark if f else "white", ms=5, capsize=0, label=lab)
    axs[1].axhline(0, color="#999999", lw=0.5); axs[1].set_ylabel("Spearman ρ with the\nvoxel's baseline drift"); axs[1].set_title("Which voxels shift?")
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
    for r, ls in zip(ROIS, ["-", "--", ":", "-."]):
        S = np.array([d["gain_series"] for d in out.get(r, [])])
        if len(S): axs[2].plot(np.arange(1, NSESS + 1), S.mean(0), ls, color=dark, lw=1.2, label=r)
    axs[2].axhline(1, color="#999999", lw=0.5); axs[2].set_xlabel("session"); axs[2].set_xticks([1, 10, 20, 30])
    axs[2].set_ylabel("response spread (SD)\nrelative to subject mean"); axs[2].set_title("Does the gain change?")
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=8)
    for ax in axs[:2]: ax.set_xticks(xs); ax.set_xticklabels(ROIS); ax.yaxis.set_major_formatter(TICKFMT)
    fig.suptitle("What kind of baseline shift? (measured betas, no model)", fontsize=12, fontweight="bold", y=1.02)
    meta = dict(figure=name, voxels="pRF R2 > 0", baseline="per voxel, mean of the session's betas, minus its mean over sessions, divided by its mean SD",
                shared="fraction of the voxel x session baseline changes explained by one value per session added to all voxels, and by the first PC",
                voxel_drift="per voxel r between (mean_i - mean_j)^2/sd_j^2 and lag; Spearman with NSD eccentricity and pRF R2 per subject; Wilcoxon across subjects",
                gain="median over voxels of each session's SD of betas; r with session number and with median within-session R2 (SP); Wilcoxon across subjects",
                baseline_vs_gain="per voxel r between session-to-session changes of the mean and of the spread (raw SD; stimulus-driven SD = SD x sqrt(within-session R2, SP)); "
                "baseline shift (Roth & Merriam): mean changes, spread does not (r ~ 0); gain: both change together (r > 0); mean_change_vs_sd_change = SD over sessions of the mean / of the SD")
    save_fig(fig, name, meta, rows); plt.show()
    return out

CONSIST_MEASURES = [("sv", "val_cc", "Single voxel, Pearson's r", -1.0, ("SP", "TS")),
                    ("pop", "RDM (Euclidean), Spearman", "RDM (Euclidean), Spearman ρ", -1.0, ("SP",)),
                    ("pop", "RDM (1−r), Spearman", "RDM (1 − r), Spearman ρ", -1.0, ("SP", "TS"))]

def subject_consistency(name, SV, P):
    """Check 2: per subject, drift as in the main analysis and with session quality accounted for, for the small
    pattern drifts; number of subjects with positive drift and a one-sided Wilcoxon test across subjects."""
    from scipy.stats import wilcoxon
    rows, res = [], {}
    for src, key, lab, sign, models in CONSIST_MEASURES:
        for m in models:
            for roi in ROIS:
                Gs = SV.get((m, roi, key)) if src == "sv" else P.get((m, key, roi)); Q = SV.get((m, roi, "val_r2"))
                if Gs is None or Q is None: continue
                qs = [np.diag(np.asarray(G, float)) for G in Q][:len(Gs)]
                a, b = drift_generic(Gs, sign, nperm=0), drift_generic(Gs, sign, qs=qs, nperm=0)
                res[(lab, m, roi)] = (a["subj"], b["subj"])
                for v, s_ in [("main analysis", a["subj"]), ("quality accounted for", b["subj"])]:
                    rows.append(dict(measure=lab, model=m, roi=roi, version=v, mean=float(s_.mean()), n_positive=int(np.sum(s_ > 0)), n=len(s_),
                                     wilcoxon_p_one_sided=float(wilcoxon(s_, alternative="greater")[1]), **{f"S{i + 1}": float(x) for i, x in enumerate(s_)}))
    panels = list(dict.fromkeys((k[0], k[1]) for k in res))
    fig, axs = plt.subplots(1, len(panels), figsize=(W_FULL * 1.25, 2.8), squeeze=False, sharey=True)
    for ax, (lab, m) in zip(axs[0], panels):
        c0 = COL[model_base(m)]
        for ri, roi in enumerate(ROIS):
            if (lab, m, roi) not in res: continue
            a, b = res[(lab, m, roi)]
            for x0, x1 in zip(a, b): ax.plot([ri - 0.15, ri + 0.15], [x0, x1], color=c0, alpha=0.35, lw=0.8)
            ax.plot(np.full(len(a), ri - 0.15), a, "o", color=c0, ms=3.5); ax.plot(np.full(len(b), ri + 0.15), b, "s", color=c0, mfc="white", ms=3.5)
            ax.text(ri, 1.01, f"{int(np.sum(b > 0))}/{len(b)}", transform=mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes),
                    ha="center", va="bottom", fontsize=8)
        ax.axhline(0, color="#999999", lw=0.5); ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS)
        ax.set_title(f"{lab.split(', ')[0]}\n{lab.split(', ', 1)[1]} ({m})", fontsize=9, pad=16)
    axs[0, 0].set_ylabel("drift strength (r), per subject"); axs[0, 0].yaxis.set_major_formatter(TICKFMT)
    h = [plt.Line2D([], [], marker="o", ls="none", color="#555555", ms=4), plt.Line2D([], [], marker="s", ls="none", color="#555555", mfc="white", ms=4)]
    fig.legend(h, ["as in the main analysis", "session quality accounted for (above: subjects with drift > 0)"], loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Are the small pattern drifts consistent across subjects?", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=(0, 0.08, 1, 0.92))
    save_fig(fig, name, dict(figure=name, test="per-subject drift r; one-sided Wilcoxon signed-rank across subjects (no permutations)"), rows); plt.show()
    return res


# ==== F8, continued: Roth & Merriam's four tuning changes (baseline, gain, width, preference) ====
SP_NLEV, SP_NORI = 4, 4

def baseline_vs_gain(Dc):
    """Roth & Merriam's argument, tested per voxel: a baseline shift changes a voxel's mean response without changing its
    spread; a gain change moves both together. Per voxel, r between the session-to-session changes (first differences) of
    the mean of the betas and of the stimulus-driven spread (SD of the betas x sqrt(within-session R2, SP)); and of the raw SD.
    Also the size of the mean changes relative to the spread changes. Mean over voxels per subject."""
    out = {}
    for roi in ROIS:
        for d in Dc.get(("betas", roi), []):
            dm = np.diff(d["m"], axis=0); dsd = np.diff(d["sd"], axis=0)
            dsig = np.diff(d["sd"] * np.sqrt(np.clip(d["q_sp"], 0, None)), axis=0)
            def vr(a, b):
                a = (a - a.mean(0)) / (a.std(0) + 1e-12); b = (b - b.mean(0)) / (b.std(0) + 1e-12); return (a * b).mean(0)
            out.setdefault(roi, []).append(dict(r_mean_signal_sd=float(np.nanmean(vr(dm, dsig))), r_mean_sd=float(np.nanmean(vr(dm, dsd))),
                                                mean_change_vs_sd_change=float(np.nanmedian(np.std(d["m"], 0) / (np.std(d["sd"], 0) + 1e-12)))))
    return out

def _tuning_params(coef):
    """Per session and voxel, from the SP coefficients: baseline (constant), gain (sum of the positive level x orientation
    weights), preferred spatial-frequency level and its spread (width), preferred orientation and orientation selectivity
    (1 - circular variance; higher = narrower). Weights below zero are set to zero for preference and width."""
    W = coef[..., :SP_NLEV * SP_NORI].reshape(coef.shape[:-1] + (SP_NORI, SP_NLEV))     # [.., orientation, level] (level fastest)
    Wp = np.clip(W, 0, None); tot = Wp.sum((-1, -2)) + 1e-12
    wl = Wp.sum(-2); lv = np.arange(SP_NLEV)
    pref_sf = (wl * lv).sum(-1) / tot; sf_width = np.sqrt((wl * (lv - pref_sf[..., None]) ** 2).sum(-1) / tot)
    wo = Wp.sum(-1); th = np.deg2rad(np.arange(SP_NORI) * 180 / SP_NORI)
    z = (wo * np.exp(2j * th)).sum(-1) / tot
    return dict(baseline=coef[..., -1], gain=tot, pref_sf=pref_sf, sf_width=sf_width,
                pref_ori=np.rad2deg(np.angle(z)) / 2, ori_selectivity=np.abs(z))

TUNING_PARAMS = [("baseline", "baseline (constant)", "baseline"), ("gain", "gain (summed weights)", "gain"),
                 ("sf_width", "spatial-frequency width", "width"), ("ori_selectivity", "orientation selectivity", "width"),
                 ("pref_sf", "preferred spatial frequency", "preference"), ("pref_ori", "preferred orientation", "preference")]

def tuning_change_checks(name, Dc, SV):
    """Check 4: Roth & Merriam's four tuning changes, from the SP model coefficients of every session. Per parameter, a
    session x session matrix of the median absolute difference across voxels (orientation: circular, 0-90 deg; baseline and
    gain: relative to the voxel's mean SD of betas / mean gain); drift = r with lag (positive = differences grow with lag),
    as in the main analysis and with session quality accounted for. Plus Roth's Fig. S4: autocorrelation of the baseline
    coefficient over session lags."""
    mats, ac = {}, {}
    for roi in ROIS:
        for d in Dc.get(("betas", roi), []):
            T = _tuning_params(d["coef"])
            for k, *_ in TUNING_PARAMS:
                x = T[k]; D = np.abs(x[:, None] - x[None])
                if k == "pref_ori": D = np.minimum(D, 180 - D)
                if k == "baseline": D = D / d["sd"].mean(0)
                if k == "gain": D = D / (x.mean(0) + 1e-12)
                M = np.nanmedian(D, axis=2); np.fill_diagonal(M, 0); mats.setdefault((k, roi), []).append(M)
            b = T["baseline"] - T["baseline"].mean(0); b = b / (b.std(0) + 1e-12)
            ac.setdefault(roi, []).append(np.array([np.nanmean((b[:-L_] * b[L_:]).mean(0)) for L_ in range(1, NSESS)]))
    res, rows = {}, []
    for k, *_ in TUNING_PARAMS:
        for v in ("plain", "quality"):
            for roi in ROIS:
                Gs = mats.get((k, roi))
                if not Gs: continue
                qs = [np.diag(np.asarray(G, float)) for G in SV[("SP", roi, "val_r2")]][:len(Gs)] if v == "quality" else None
                res[(k, v, roi)] = drift_generic(Gs, +1.0, qs=qs)
            ks = [x for x in res if x[0] == k and x[1] == v]
            for x, q in zip(ks, fdr_bh([res[x]["p"] for x in ks])): res[x]["q"] = float(q)
    for (k, v, roi), d in res.items():
        rows.append(dict(parameter=k, version=v, roi=roi, drift_r=d["mean"], p=d["p"], q=d["q"], n_positive=int(np.sum(d["subj"] > 0))))
    for roi, A in ac.items():
        A = np.array(A)
        nulls = []
        for p_ in PERMS[:200]:                                               # null: session order shuffled, same for all subjects
            vals = []
            for d in Dc[("betas", roi)]:
                b = _tuning_params(d["coef"][p_])["baseline"]; b = (b - b.mean(0)) / (b.std(0) + 1e-12); vals.append(np.nanmean((b[:-1] * b[1:]).mean(0)))
            nulls.append(np.mean(vals))
        rows.append(dict(parameter="baseline_autocorrelation_lag1", version="plain", roi=roi, drift_r=float(A[:, 0].mean()),
                         p=float((np.sum(np.array(nulls) >= A[:, 0].mean()) + 1) / (len(nulls) + 1)), q=np.nan, n_positive=int(np.sum(A[:, 0] > 0))))
    c0 = COL["SP"]
    fig = plt.figure(figsize=(W_FULL * 1.3, 3.6)); gs = fig.add_gridspec(1, 2, width_ratios=[2.3, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0]); w = 0.8 / len(TUNING_PARAMS); marks = ["o", "s", "^", "v", "D", "P"]
    for k_, (k, lab, grp) in enumerate(TUNING_PARAMS):
        xs = np.arange(len(ROIS)) + (k_ - (len(TUNING_PARAMS) - 1) / 2) * w
        sh = 1.0 - 0.13 * k_; col = mpl.colors.to_hex(sh * np.array(mpl.colors.to_rgb(c0)) + (1 - sh) * np.ones(3))
        for v, f in (("plain", True), ("quality", False)):
            mu = [res[(k, v, r)]["mean"] if (k, v, r) in res else np.nan for r in ROIS]
            se = [sem(res[(k, v, r)]["subj"]) if (k, v, r) in res else np.nan for r in ROIS]
            xx = xs + (0 if f else w * 0.35)
            ax.errorbar(xx, mu, yerr=se, fmt=marks[k_], ms=4, color=col, mfc=col if f else "white", mew=1, capsize=0, lw=0.9,
                        label=(lab if lab.startswith(grp) else f"{grp}: {lab}") if f else None)
            for x_, m_, s_, r in zip(xx, mu, se, ROIS):
                if (k, v, r) in res and res[(k, v, r)]["q"] < 0.05: ax.text(x_, m_ + s_ + 0.005, "*", ha="center", va="bottom", fontsize=8)
    ax.axhline(0, color="#999999", lw=0.5); ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS); ax.yaxis.set_major_formatter(TICKFMT)
    ax.set_ylabel("drift strength (r)"); ax.set_title("Which tuning parameter drifts? (SP)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.5)
    ax2 = fig.add_subplot(gs[1])
    for r, ls in zip(ROIS, ["-", "--", ":", "-."]):
        A = np.array(ac.get(r, []))
        if len(A): ax2.plot(np.arange(1, NSESS), A.mean(0), ls, color=c0, lw=1.2, label=r)
    ax2.axhline(0, color="#999999", lw=0.5); ax2.set_xlabel("session lag"); ax2.set_xticks([1, 10, 20, 29])
    ax2.set_ylabel("autocorrelation"); ax2.set_title("Baseline coefficient\nautocorrelation"); ax2.legend(fontsize=7.5)
    fig.suptitle("Baseline, gain, width or preference?", fontsize=12, fontweight="bold", y=1.02)
    meta = dict(figure=name, parameters="from the SP coefficients per session: constant; sum of positive level x orientation weights; weighted mean and SD "
                "of the spatial-frequency level (0 = finest); doubled-angle circular mean and 1 - circular variance over 4 orientations",
                matrix="median over voxels (pRF R2 > 0) of |p_i - p_j| (orientation circular; baseline / voxel mean SD of betas; gain / voxel mean gain)",
                test="drift r with lag, session-order permutation test, FDR across ROIs per parameter and version; filled = as in the main analysis, "
                "open = session quality (within-session R2, SP) accounted for", autocorrelation="per voxel, baseline coefficient z-scored over sessions, "
                "mean product at each lag (Roth & Merriam Fig. S4); lag-1 p: 200 session-order shuffles",
                caution="single-session OLS coefficients are noisy; noise inflates every difference but does not grow with lag")
    save_fig(fig, name, meta, rows); plt.show()
    return res, ac

def predictor_count_check(name, P, models=("SP", "SP 6 levels", "TS"),
                          measures=(("RDM (1−r), Spearman", "RDM (1 − r), Spearman ρ"), ("Population response similarity", "Population, similarity"),
                                    ("RDM (Euclidean), Spearman", "RDM (Euclidean), Spearman ρ")),
                          plot_measures=("RDM (1 − r), Spearman ρ", "Population, similarity"), plot_stats=("slope", "noise")):
    """Check 5: is drift harder to detect with more predictors because the fits are noisier? Per model (18, 26, 58 predictors)
    and unitless measure: the change per session of lag (slope, sign: positive = drift), the scatter of the cells around the lag
    trend (noise) and the drift r. Same slope with more scatter = the larger model is noisier, not more stable."""
    rows, res = [], {}
    for key, lab in measures:
        for m in models:
            for roi in ROIS:
                Gs = P.get((m, key, roi))
                if Gs is None: continue
                sl, nz, rr, l1 = [], [], [], []
                for G in Gs:
                    G = np.asarray(G, float); y = G[OFF]; x = lag[OFF].astype(float); l1.append(np.nanmean(G[lag == 1]))
                    b = np.polyfit(x, y, 1); sl.append(-b[0]); nz.append(np.std(y - np.polyval(b, x))); rr.append(-np.corrcoef(y, x)[0, 1])
                res[(lab, m, roi)] = dict(slope=np.array(sl), noise=np.array(nz), r=np.array(rr), lag1=np.array(l1))
                rows.append(dict(measure=lab, model=m, roi=roi, slope_per_session=float(np.mean(sl)), noise_sd=float(np.mean(nz)),
                                 drift_r=float(np.mean(rr)), lag1_level=float(np.mean([np.nanmean(np.asarray(G, float)[lag == 1]) for G in Gs]))))
    tests = []                                                               # paired Wilcoxon across subjects, FDR over the 4 ROIs
    for _, lab in measures:
        for st in ("slope", "noise", "lag1"):                                # lag1 = adjacent-session level (TS lower than SP?)
            for a_, b_ in (("SP", "SP 6 levels"), ("SP", "TS")):
                ks = [r for r in ROIS if (lab, a_, r) in res and (lab, b_, r) in res]
                ps = [float(wilcoxon(res[(lab, a_, r)][st], res[(lab, b_, r)][st]).pvalue) for r in ks]
                for r, p_, q_ in zip(ks, ps, fdr_bh(ps)):
                    d = res[(lab, a_, r)][st] - res[(lab, b_, r)][st]
                    tests.append(dict(measure=lab, stat=st, comparison=f"{a_} vs {b_}", roi=r, mean_diff=float(d.mean()),
                                      n_first_larger=int((d > 0).sum()), p=p_, q=float(q_)))
    T = pd.DataFrame(tests)
    for (lab, st, cmp_), g in T.groupby(["measure", "stat", "comparison"], sort=False):
        print(f"{lab:28s} {st:5s} {cmp_:18s} " + "; ".join(f"{r_.roi} {r_.n_first_larger}/8 q={r_.q:.3g}" for r_ in g.itertuples()))
    T.to_csv(OUT + name + "_tests.csv", index=False)
    pm = [(k, l) for k, l in measures if l in plot_measures]                  # thesis figure: RDM rank (1 - r) and population (control)
    stl = {"slope": "Decline per session (slope)", "noise": "Scatter around the trend (SD)", "r": "drift strength (r)"}
    rowlab = {"RDM (1 − r), Spearman ρ": "RDM rank order (1 − r)", "Population, similarity": "Population (control)"}
    unit = {"RDM (1 − r), Spearman ρ": "ρ", "Population, similarity": "r"}
    fig, axs = plt.subplots(len(pm), len(plot_stats), figsize=(W_FULL, 2.0 * len(pm) + 1.0), squeeze=False)
    pal = {"SP": COL["SP"], "SP 6 levels": COL["SP 6 levels"], "TS": COL["TS"]}; mk = {"SP": "o", "SP 6 levels": "D", "TS": "s"}
    nm = {"SP": "SP, 18 predictors", "SP 6 levels": "SP, 26 predictors", "TS": "TS, 58 predictors"}
    for i, (key, lab) in enumerate(pm):
        for j, (st, sl) in enumerate([(s_, stl[s_]) for s_ in plot_stats]):
            ax = axs[i, j]
            for k_, m in enumerate(models):
                xs = np.arange(len(ROIS)) + (k_ - 1) * 0.22
                mu = [res[(lab, m, r)][st].mean() if (lab, m, r) in res else np.nan for r in ROIS]
                se = [sem(res[(lab, m, r)][st]) if (lab, m, r) in res else np.nan for r in ROIS]
                ax.errorbar(xs, mu, yerr=se, fmt=mk[m], color=pal[m], ms=4, capsize=0, lw=0.9, label=nm[m])
            ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS); ax.yaxis.set_major_formatter(TICKFMT)
            if st != "noise": ax.axhline(0, color="#999999", lw=0.5)
            else: ax.set_ylim(0, ax.get_ylim()[1] * 1.05)                    # from zero: the noise is similar, not zoomed in
            if i == 0: ax.set_title(sl)
            u_ = unit.get(lab, "")
            yl = f"Δ{u_} per session" if st == "slope" else (f"SD of residuals ({u_})" if st == "noise" else sl)
            ax.set_ylabel(f"{rowlab.get(lab, lab)}\n{yl}" if j == 0 else yl)   # the first column also names the measure
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("With more predictors, the RDM rank order tends to change less, without more noise", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0, 0.07, 1, 0.95), h_pad=1.8)
    for ax_ in axs.ravel(): ax_.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))   # round ticks (0.0005, 0.001 ...)
    label_panels(fig, [(axs[i_, j_], "ABCDEFGH"[i_ * axs.shape[1] + j_]) for i_ in range(axs.shape[0]) for j_ in range(axs.shape[1])])
    save_fig(fig, name, dict(figure=name, slope="per subject linear fit of the cells on lag; minus sign so that positive = similarity falls with lag",
                             noise="SD of the residuals around that fit", note="Roth & Merriam's 58-predictor SP model is not available here; TS has 58 predictors"), rows)
    plt.show()
    return res
