"""F9 — Why do single-session TS fits generalize worse than SP fits?

Two checks, used by figures/F9_fit_stability.ipynb.

1. Design diagnostics (features only, no betas). For every voxel and session, the OLS design matrix of
   each model (the predictors the session-wise regression actually used, plus a constant):
     - condition number and variance inflation factors (VIF) of the z-scored predictors: collinearity;
     - leverage (diagonal of the hat matrix): images with extreme feature values that pull the fit;
     - the expected out-of-sample excess error of an OLS model trained on session i and tested on session j,
       tr[(X_i'X_i)^-1 X_j'X_j] / n_j, in units of the noise variance. When the noise dominates (single trials),
       this is approximately the drop in cvR^2 that the design alone produces. For Gaussian predictors drawn from
       the same distribution in both sessions it is about (p+1)/(n-p-2); a larger value means the design itself
       (heavy-tailed features, high-leverage images, a design that differs between sessions) costs accuracy.
   Note: collinearity alone does not raise this expected error when both sessions have the same feature
   distribution; it inflates the variance of the coefficients, not of the predictions. The penalty grows when
   predictors are heavy-tailed or their joint distribution differs between sessions. So the check separates
   the candidate explanations instead of assuming one.

2. Ridge test (one subject and region, first N sessions; needs the betas). Adjacent-session cvR^2 and Pearson r of
   OLS and of ridge (lambda by generalized cross-validation within the training session), for SP, SP 6 levels
   and TS on the same voxels. If TS gains much more from ridge than SP, its single-session OLS coefficients
   are unstable.

Models: SP (16 level x orientation + low + high = 18), SP 6 levels (24 + 2 = 26), TS k1 (49 raw lower-order
statistics + 9 higher-order PCs = 58), and the TS subsets lower-order only (49) and higher-order only (9).
"""
import os, glob
import numpy as np
import h5py
import scipy.io as sio
import nibabel as nib
from figlib import NSD, FITS, ROIS, CODES, SP_VREG, SUBJECTS, NSESS, TS_TAG, TS_PRF

V1D = "/content/drive/MyDrive/V1_Drift/"
SP_PRF = {"SP": V1D + "prfsample_expand/", "SP 6 levels": None}         # None: located by find_sp6_folder()
TS_FEAT = "/content/drive/MyDrive/V2_drift/features/pyramid_texture/PCA_pcaHL_{tag}/S{s}_4ori_4sf_pcaHL_concat_{tag}_grid5.h5py"
EXPDESIGN = NSD + "nsddata/experiments/nsd/nsd_expdesign.mat"
NTR = 750                                                                # trials per session
N_LL = 49                                                                # TS: first 49 columns = raw lower-order statistics
TS_SUBSETS = {"TS": slice(None), "TS lower-order (49)": slice(0, N_LL), "TS higher-order (9)": slice(N_LL, None)}


def find_sp6_folder():
    """pRF-sampled features of the 6-level pyramid (SP notebook 1, 6-level configuration)."""
    if SP_PRF["SP 6 levels"]: return SP_PRF["SP 6 levels"]
    c = sorted(glob.glob(V1D + "prfsample_expand*6*")) + sorted(glob.glob(V1D + "*/prfsample_expand*6*"))
    if not c:
        raise FileNotFoundError("6-level pRF samples not found: set fitstab.SP_PRF['SP 6 levels'] to the folder "
                                "that holds prfSampleStim_v{1-4}_sub{s}.h5 for the 6-level pyramid")
    SP_PRF["SP 6 levels"] = c[0].rstrip("/") + "/"; print("SP 6 levels pRF samples:", SP_PRF["SP 6 levels"])
    return SP_PRF["SP 6 levels"]


# ---------------- trials ----------------
_ED = {}
def trial_images(s):
    """Per trial (first NSESS sessions): the subject's NSD image ID (as in SP notebook 2) and the row of the
    subject's 10,000-image list (as in Henderson's nsd_utils: masterordering - 1)."""
    if "mo" not in _ED:
        d = sio.loadmat(EXPDESIGN); _ED["mo"] = d["masterordering"].ravel() - 1; _ED["si"] = d["subjectim"]
    mo = _ED["mo"][:NSESS * NTR]
    return _ED["si"][s - 1, mo], mo

def session_slices():
    return [np.arange(i * NTR, (i + 1) * NTR) for i in range(NSESS)]

def _prf_r2(s):
    return nib.load(NSD + f"subj{s:02d}/func1pt8mm/prf_R2.nii.gz").get_fdata().ravel() / 100


# ---------------- design matrices ----------------
def sp_designs(s, roi, model="SP", max_vox=None, seed=0):
    """Yields (flat voxel index, F[trial, predictor]) for SP voxels with pRF R2 > 0, predictors exactly as in
    SP notebook 2: level x orientation samples (Fortran order) + lowest and highest SF; the constant is added later."""
    folder = SP_PRF["SP"] if model == "SP" else find_sp6_folder()
    fn = folder + f"prfSampleStim_v{SP_VREG[roi]}_sub{s}.h5"
    if not os.path.exists(fn): raise FileNotFoundError(fn)
    ids, _ = trial_images(s); pr2 = _prf_r2(s)
    with h5py.File(fn, "r") as f:
        allimg = f["allImgs"][:].astype(int); row = {int(v): i for i, v in enumerate(allimg)}
        rows = np.array([row.get(int(v), -1) for v in ids])
        miss = rows < 0                                                       # trials without pRF samples: dropped, as SP notebook 2
        if miss.any(): print(f"   {os.path.basename(fn)}: {miss.sum()} trial(s) without pRF samples, set to NaN and dropped")
        rows = np.where(miss, 0, rows)
        L, O = int(f.attrs["numLevels"]), int(f.attrs["numOrientations"])
        for rn in [int(r) for r in f["rois"][:]]:
            vi = np.asarray(f[f"voxel_ids/roi_{rn}"][:]).astype(int)
            keep = np.flatnonzero(pr2[vi] > 0)
            if max_vox and len(keep) > max_vox:
                keep = np.sort(np.random.default_rng([seed, s, SP_VREG[roi], rn]).choice(keep, max_vox, replace=False))
            if not len(keep): continue
            lo = f[f"prfSampleLevOri/roi_{rn}"][:, keep[0]:keep[-1] + 1][:, keep - keep[0]]       # [image, voxel, L, O]
            lv = f[f"prfSampleLev/roi_{rn}"][:, keep[0]:keep[-1] + 1][:, keep - keep[0]]          # [image, voxel, L + 2]
            for k, v in enumerate(keep):
                F = np.concatenate([lo[rows, k].reshape(len(rows), L * O, order="F"), lv[rows, k, -2:]], 1).astype(np.float64)
                F[miss] = np.nan
                yield vi[v], F

def ts_fit_file(s, roi):
    fns = glob.glob(FITS + f"S{s:02d}/FAST_CROSS_SESSION/S{s:02d}_{roi}_texture_pyramid_OLS_4ori_4sf_"
                    f"pcaHL_HendersonGroups_{roi}_{TS_TAG}_use_{TS_PRF}_pRFs_*cross_session.h5py")   # current pRF matching (figlib.TS_PRF)
    if not fns: raise FileNotFoundError(f"TS cross-session fit file for S{s} {roi}")
    return fns[0]

def ts_designs(s, roi, max_vox=None, seed=0):
    """Yields (flat voxel index, grid pRF index, F[trial, 58]) for the TS voxels of the session-wise fits
    (k1 features of each voxel's fixed grid pRF, rows = masterordering - 1, as in the fitting code)."""
    with h5py.File(ts_fit_file(s, roi), "r") as f:
        vi = np.asarray(f["voxel_index"]).ravel().astype(int)
        prf = np.asarray(f["fixed_best_model_each_voxel"]).ravel().astype(int)
    if len(prf) != len(vi): raise RuntimeError(f"S{s} {roi}: {len(vi)} voxels but {len(prf)} pRF indices")
    keep = np.flatnonzero(_prf_r2(s)[vi] > 0)
    if max_vox and len(keep) > max_vox:
        keep = np.sort(np.random.default_rng([seed, s, SP_VREG[roi], 99]).choice(keep, max_vox, replace=False))
    _, rows = trial_images(s); cache = {}
    with h5py.File(TS_FEAT.format(s=s, tag=TS_TAG), "r") as f:
        D = f["features"]                                                       # [image, feature, pRF]
        for v in keep:
            p = prf[v]
            if p not in cache: cache[p] = np.asarray(D[:, :, p], np.float64)[rows]
            yield vi[v], p, cache[p]


# ---------------- design diagnostics ----------------
def design_metrics(F, sess):
    """F: [trial, predictor] for all trials; sess: list of trial-index arrays, one per session.
    Per session: condition number and VIFs of the z-scored predictors, leverage, and the expected excess
    out-of-sample error for the adjacent sessions (mean of i -> i-1 and i -> i+1), in noise-variance units."""
    sess = [t[np.all(np.isfinite(F[t]), 1)] for t in sess]                   # drop trials without features (NaN rows)
    X = [np.c_[F[t], np.ones(len(t))] for t in sess]
    G = [x.T @ x for x in X]; Gi = [np.linalg.pinv(g) for g in G]
    n, p = len(sess[0]), F.shape[1]
    out = {k: np.full(len(sess), np.nan) for k in ["cond", "vif_median", "vif_max", "leverage_max_rel", "leverage_frac", "penalty_adjacent", "penalty_ratio"]}
    gauss = (p + 1) / (n - p - 2)
    for i, x in enumerate(X):
        Z = x[:, :-1] - x[:, :-1].mean(0); sd = Z.std(0); ok = sd > 1e-12 * max(sd.max(), 1e-300)
        Z = Z[:, ok] / sd[ok]
        if Z.shape[1] == 0 or not np.all(np.isfinite(Z)): continue          # degenerate design (constant or non-finite predictors): leave NaN
        sv = np.linalg.svd(Z, compute_uv=False); out["cond"][i] = sv[0] / max(sv[-1], 1e-300)
        vif = np.diag(np.linalg.pinv(np.corrcoef(Z, rowvar=False))) if Z.shape[1] > 1 else np.ones(1)
        out["vif_median"][i], out["vif_max"][i] = np.median(vif), np.max(vif)
        h = np.einsum("ij,jk,ik->i", x, Gi[i], x)
        out["leverage_max_rel"][i] = h.max() / ((p + 1) / n)                  # 1 = every image weighs equally
        out["leverage_frac"][i] = np.mean(h > 3 * (p + 1) / n)
        pen = [np.trace(Gi[i] @ G[j]) / len(sess[j]) for j in (i - 1, i + 1) if 0 <= j < len(sess)]
        out["penalty_adjacent"][i] = np.mean(pen); out["penalty_ratio"][i] = np.mean(pen) / gauss
    return out

def _median_over_voxels(acc):
    return {k: float(np.nanmedian(np.concatenate(v))) for k, v in acc.items()}

def load_design_diagnostics(subjects=SUBJECTS, rois=ROIS, max_vox=300, models=("SP", "SP 6 levels", "TS")):
    """Per (model, subject, ROI): median over voxels and sessions of every design metric.
    TS also gives its lower-order-only and higher-order-only subsets. max_vox: random voxels per ROI part."""
    sess = session_slices(); res = {}
    for s in subjects:
        for roi in rois:
            for m in models:
                try:
                    if m.startswith("SP"):
                        acc = {}
                        for _, F in sp_designs(s, roi, m, max_vox):
                            for k, v in design_metrics(F, sess).items(): acc.setdefault(k, []).append(v)
                        res[(m, s, roi)] = _median_over_voxels(acc)
                    else:
                        accs, done = {nm: {} for nm in TS_SUBSETS}, {}
                        for _, p, F in ts_designs(s, roi, max_vox):
                            if p not in done: done[p] = {nm: design_metrics(F[:, sl], sess) for nm, sl in TS_SUBSETS.items()}
                            for nm in TS_SUBSETS:
                                for k, v in done[p][nm].items(): accs[nm].setdefault(k, []).append(v)
                        for nm in TS_SUBSETS: res[(nm, s, roi)] = _median_over_voxels(accs[nm])
                    print(f"design S{s} {roi} {m}: done")
                except FileNotFoundError as e:
                    print(f"design S{s} {roi} {m}: SKIPPED ({e})")
    return res


# ---------------- ridge test ----------------
def load_betas(s, sessions, vox):
    """Single-trial betas [trial, voxel] of the given 1-based sessions, scaled as in SP notebook 2 (/300)."""
    out = []
    for i in sessions:
        img = nib.load(NSD + f"subj{s:02d}/betas/betas_session{i:02d}.nii.gz")
        raw = np.asanyarray(img.dataobj.get_unscaled()); sl, ic = img.dataobj.slope, img.dataobj.inter
        B = raw.reshape(-1, raw.shape[-1])[vox].astype(np.float64)
        sl = 1.0 if sl is None or not np.isfinite(sl) else sl; ic = 0.0 if ic is None or not np.isfinite(ic) else ic
        out.append(((B * sl + ic) / 300.0).T); del raw
        print(f"betas S{s} session {i}: {B.shape[0]} voxels")
    return np.concatenate(out, 0)

LAMBDAS = np.logspace(-3, 4, 29)
def fit_predict(Xtr, ytr, Xte, ridge):
    """OLS (ridge=False) or ridge with lambda by generalized cross-validation, on predictors z-scored with the
    training session's mean and SD; the intercept is not penalized. Returns the prediction for Xte and lambda."""
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-12] = 1.0
    Z, Zt = (Xtr - mu) / sd, (Xte - mu) / sd; ym = ytr.mean(); yc = ytr - ym
    if not ridge:
        b = np.linalg.lstsq(Z, yc, rcond=None)[0]; return ym + Zt @ b, 0.0
    U, S, Vt = np.linalg.svd(Z, full_matrices=False); uy = U.T @ yc; n = len(yc)
    best = (np.inf, None)
    for lam in LAMBDAS * n:
        d = S ** 2 / (S ** 2 + lam); rss = np.sum((yc - U @ (d * uy)) ** 2) + (yc @ yc - uy @ uy)
        gcv = n * rss / (n - d.sum() - 1) ** 2
        if gcv < best[0]: best = (gcv, lam)
    lam = best[1]; b = Vt.T @ (S / (S ** 2 + lam) * uy)
    return ym + Zt @ b, lam / n

def _cvr2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)

def ridge_test(s=1, roi="V1", n_sess=10, max_vox=None, models=("SP", "SP 6 levels", "TS")):
    """Adjacent-session cvR2 and Pearson r, OLS vs ridge, on the voxels that every model has (pRF R2 > 0).
    Returns per model: dict(ols_r2, ridge_r2, ols_r, ridge_r, lam) each [pair, voxel]."""
    sess = session_slices()[:n_sess]
    D = {}
    for m in models:
        if m.startswith("SP"): D[m] = {v: F for v, F in sp_designs(s, roi, m)}
        else: D[m] = {v: F for v, _, F in ts_designs(s, roi)}
    common = sorted(set.intersection(*[set(d) for d in D.values()]))
    if max_vox and len(common) > max_vox:
        common = sorted(np.random.default_rng([0, s, 7]).choice(common, max_vox, replace=False))
    print(f"ridge test S{s} {roi}: {len(common)} voxels common to {models}")
    Y = load_betas(s, range(1, n_sess + 1), np.array(common))
    pairs = [(i, i + 1) for i in range(n_sess - 1)] + [(i + 1, i) for i in range(n_sess - 1)]
    out = {}
    for m in models:
        R = {k: np.full((len(pairs), len(common)), np.nan) for k in ["ols_r2", "ridge_r2", "ols_r", "ridge_r", "lam"]}
        for vi, v in enumerate(common):
            F = D[m][v]
            for pi, (i, j) in enumerate(pairs):
                ytr, yte = Y[sess[i], vi], Y[sess[j], vi]
                for kind, rid in [("ols", False), ("ridge", True)]:
                    yhat, lam = fit_predict(F[sess[i]], ytr, F[sess[j]], rid)
                    R[f"{kind}_r2"][pi, vi] = _cvr2(yte, yhat); R[f"{kind}_r"][pi, vi] = np.corrcoef(yte, yhat)[0, 1]
                    if rid: R["lam"][pi, vi] = lam
        out[m] = R; print(f"ridge test {m}: OLS cvR2 {np.nanmedian(R['ols_r2']):.3f}, ridge {np.nanmedian(R['ridge_r2']):.3f}")
    return dict(subject=s, roi=roi, n_sess=n_sess, voxels=common, pairs=pairs, res=out)


# ---------------- pRF size test: TS grid pRFs matched with sigma = size instead of size*sqrt(exponent) ----------------
PRF_IDX_DIR = "/content/drive/MyDrive/V2_drift/prf_indices/"
def ts_grid5():
    """Henderson grid 5: x, y, sigma in image units (image = 1), as prf_utils.make_log_polar_grid + edge removal."""
    sig = np.logspace(np.log(0.02), np.log(1), base=np.e, num=10)
    ecc = np.logspace(np.log(0 + 0.1), np.log(7 / 8.4 + 0.1), base=np.e, num=10) - 0.1
    ang = np.linspace(0, np.pi * 2 - 2 * np.pi / 16, 16)
    ecc, ang, sig = ecc.astype(np.float32), ang.astype(np.float32), sig.astype(np.float32)
    x = np.tile(np.reshape(ecc[:, None] * np.cos(ang[None, :]), [160, 1]), [10, 1])
    y = np.tile(np.reshape(ecc[:, None] * np.sin(ang[None, :]), [160, 1]), [10, 1])
    P = np.concatenate([x, y, np.repeat(sig, 160)[:, None]], axis=1)
    _, inds = np.unique(P, axis=0, return_index=True); P = P[np.sort(inds)]
    out = (P[:, 0] - P[:, 2] > 0.5) | (P[:, 0] + P[:, 2] < -0.5) | (P[:, 1] + P[:, 2] < -0.5) | (P[:, 1] - P[:, 2] > 0.5)
    return P[~out]

def circle_iou(x1, y1, r1, x2, y2, r2):
    """IoU of circles, broadcast (same formula as TS_Model/notebooks/pRF fits.ipynb)."""
    d = np.hypot(x1 - x2, y1 - y2); a1, a2 = np.pi * r1 ** 2, np.pi * r2 ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        c1 = np.clip((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1), -1, 1)
        c2 = np.clip((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2), -1, 1)
        k = np.sqrt(np.clip((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0, None))
        inter = r1 ** 2 * np.arccos(c1) + r2 ** 2 * np.arccos(c2) - 0.5 * k
    inter = np.where(d >= r1 + r2, 0.0, inter); inter = np.where(d <= np.abs(r1 - r2), np.minimum(a1, a2), inter)
    return inter / (a1 + a2 - inter)

def match_grid_prfs(s, vi, sigma="size"):
    """Grid-5 pRF index with the largest IoU to each voxel's NSD pRF. sigma: 'size' (as SP / Roth & Merriam) or
    'size*sqrt(n)' (as the current TS alignment)."""
    m = lambda f: nib.load(NSD + f"subj{s:02d}/func1pt8mm/{f}").get_fdata().ravel()[vi]
    ecc, ang, sz = m("prf_eccentricity.nii.gz"), np.deg2rad(m("prf_angle.nii.gz")), m("prf_size.nii.gz")
    if sigma != "size": sz = sz * np.sqrt(m("prf_exponent.nii.gz"))
    x, y, r = ecc * np.cos(ang) / 8.4, ecc * np.sin(ang) / 8.4, sz / 8.4
    G = ts_grid5(); out = np.zeros(len(vi), int)
    for a in range(0, len(vi), 2000):                                        # voxels x grid, in blocks
        b = slice(a, a + 2000)
        iou = circle_iou(x[b, None], y[b, None], r[b, None], G[None, :, 0], G[None, :, 1], G[None, :, 2])
        out[b] = np.argmax(np.nan_to_num(iou, nan=-1), 1)
    return out

def _kastner_roi_voxels(s, roi):
    """Flat voxel indices, in the order of the existing pRF-index files: Henderson's ROI definition with the
    Kastner atlas (roi_utils.get_voxel_roi_info, use_kastner_areas=True), restricted to the ROI's retinotopic codes.
    The whole-data fits (fit_model.py) use this voxel set; the session-wise fits subset it to the visualrois voxels."""
    import sys
    code = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TS_Model", "texturemodel", "code")
    for p_ in (code, os.path.join(code, "utils")):
        if p_ not in sys.path: sys.path.insert(0, p_)
    from utils import roi_utils
    mask, _, roi_lab, _, _ = roi_utils.get_voxel_roi_info(s, True, use_kastner_areas=True)   # as the fitting code (default load_preproc)
    return np.flatnonzero(mask & np.isin(roi_lab[0], CODES[roi]))

def save_size_matched_indices(s, roi, check=True):
    """Writes subjXX_nsd_size_best_prf_indices_<roi>.npy in the same voxel order and length as the existing
    subjXX_normalized_final_best_prf_indices_<roi>.npy (Kastner ROI order), so both fitting scripts use it exactly as
    they use the existing file (the existing files are not changed). check: (1) the existing file, subset to the
    session-wise fits' voxels, equals the pRFs those fits used; (2) recomputing with size*sqrt(n) reproduces it."""
    kv = _kastner_roi_voxels(s, roi)
    cur = np.load(PRF_IDX_DIR + f"subj{s:02d}_normalized_final_best_prf_indices_{roi}.npy", allow_pickle=True).ravel().astype(int)
    if len(cur) != len(kv): raise RuntimeError(f"S{s} {roi}: existing file has {len(cur)} entries, Kastner ROI has {len(kv)} voxels")
    if check:
        with h5py.File(ts_fit_file(s, roi), "r") as f:
            vi = np.asarray(f["voxel_index"]).ravel().astype(int); fixed = np.asarray(f["fixed_best_model_each_voxel"]).ravel().astype(int)
        pos = np.searchsorted(kv, vi)
        if np.any(pos >= len(kv)) or not np.array_equal(kv[np.minimum(pos, len(kv) - 1)], vi) or not np.array_equal(cur[pos], fixed):
            raise RuntimeError(f"S{s} {roi}: existing file, subset to the fit's voxels, does not reproduce the fit's pRFs; not saving")
        rec = match_grid_prfs(s, kv, "size*sqrt(n)")
        same_fit, same_all = np.mean(rec[pos] == cur[pos]), np.mean(rec == cur)
        if same_fit < 0.99: raise RuntimeError(f"S{s} {roi}: size*sqrt(n) matching reproduces only {same_fit:.1%} of the fit voxels; not saving")
    new = match_grid_prfs(s, kv, "size")
    fn = PRF_IDX_DIR + f"subj{s:02d}_nsd_size_best_prf_indices_{roi}.npy"
    np.save(fn, new[:, None])
    msg = f"saved {fn}: {len(new)} voxels (Kastner order), {np.mean(new != cur):.0%} change pRF"
    if check: msg += f"; fit voxels: {len(vi)}, {np.mean(new[pos] != cur[pos]):.0%} change; reproduction fit {same_fit:.1%}, all {same_all:.1%}"
    print(msg)
    return new

def _ts_feats(s, prfs):
    """k1 features [trial, 58] of the given grid pRFs (rows = masterordering - 1)."""
    _, rows = trial_images(s); out = {}
    with h5py.File(TS_FEAT.format(s=s, tag=TS_TAG), "r") as f:
        D = f["features"]
        for p in sorted(set(int(q) for q in prfs)): out[p] = np.asarray(D[:, :, p], np.float64)[rows]
    return out

def prf_size_test(s=1, roi="V1", n_sess=6, max_vox=None):
    """Adjacent-session cvR2 and Pearson r of the TS model (session-wise OLS, as the drift analysis) with the current
    grid pRFs (sigma = size*sqrt(n)) and with grid pRFs matched with sigma = size, on the same voxels.
    Fast: voxels that share a pRF share the design, so each (pRF, session pair) is solved once for all of them."""
    with h5py.File(ts_fit_file(s, roi), "r") as f:
        vi = np.asarray(f["voxel_index"]).ravel().astype(int); old = np.asarray(f["fixed_best_model_each_voxel"]).ravel().astype(int)
    keep = np.flatnonzero(_prf_r2(s)[vi] > 0)
    if max_vox and len(keep) > max_vox: keep = np.sort(np.random.default_rng([0, s, 11]).choice(keep, max_vox, replace=False))
    vi, old = vi[keep], old[keep]; new = match_grid_prfs(s, vi, "size"); changed = new != old
    print(f"pRF size test S{s} {roi}: {len(vi)} voxels, {changed.mean():.0%} change pRF")
    F = _ts_feats(s, np.r_[old, new]); Y = load_betas(s, range(1, n_sess + 1), vi); sess = session_slices()[:n_sess]
    pairs = [(i, i + 1) for i in range(n_sess - 1)] + [(i + 1, i) for i in range(n_sess - 1)]
    res = {}
    for lab, P in [("size*sqrt(n) (current)", old), ("size", new)]:
        R2, R = np.full((len(pairs), len(vi)), np.nan), np.full((len(pairs), len(vi)), np.nan)
        for p in np.unique(P):
            cols = np.flatnonzero(P == p); X = F[int(p)]
            for k, (i, j) in enumerate(pairs):
                Xtr, Xte = X[sess[i]], X[sess[j]]; mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-12] = 1
                A = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]; At = np.c_[np.ones(len(Xte)), (Xte - mu) / sd]
                B = np.linalg.lstsq(A, Y[sess[i]][:, cols], rcond=None)[0]; yh = At @ B; yt = Y[sess[j]][:, cols]
                R2[k, cols] = 1 - np.sum((yt - yh) ** 2, 0) / np.sum((yt - yt.mean(0)) ** 2, 0)
                yc, hc = yt - yt.mean(0), yh - yh.mean(0)
                R[k, cols] = np.sum(yc * hc, 0) / np.sqrt(np.sum(yc ** 2, 0) * np.sum(hc ** 2, 0))
        res[lab] = dict(cvr2=R2, r=R)
    for lab, d in res.items():
        v2, vr = np.nanmean(d["cvr2"], 0), np.nanmean(d["r"], 0)
        print(f"  {lab:24s} median cvR2 {np.nanmedian(v2):+.3f} (changed voxels {np.nanmedian(v2[changed]):+.3f}) | "
              f"median r {np.nanmedian(vr):.3f} (changed voxels {np.nanmedian(vr[changed]):.3f})")
    return dict(subject=s, roi=roi, n_sess=n_sess, voxels=vi, old=old, new=new, changed=changed, pairs=pairs, res=res)


# ---------------- figures ----------------
SERIES = ["SP", "SP 6 levels", "TS", "TS lower-order (49)", "TS higher-order (9)"]
S_COL = {"SP": "#B2182B", "SP 6 levels": "#67001F", "TS": "#0072B2", "TS lower-order (49)": "#56B4E9", "TS higher-order (9)": "#8c8c8c"}
S_MARK = {"SP": "o", "SP 6 levels": "D", "TS": "s", "TS lower-order (49)": "v", "TS higher-order (9)": "^"}
S_SHORT = {"SP": "SP\n18", "SP 6 levels": "SP 6 lev.\n26", "TS": "TS\n58"}
S_LAB = {"SP": "SP, 18 predictors", "SP 6 levels": "SP, 6 levels, 26 predictors", "TS": "TS, 58 predictors",
         "TS lower-order (49)": "TS lower-order only, 49", "TS higher-order (9)": "TS higher-order only, 9"}
PANELS = [("cond", "Condition number", "condition number (log)", True),
          ("vif_median", "Collinearity", "median VIF (log)", True),
          ("leverage_max_rel", "Extreme images", "max leverage / mean (log)", True),
          ("penalty_adjacent", "Expected cost of the design", "expected cvR² loss (adjacent)", False)]

def figure_design(name, DD, SV=None):
    """One panel per design metric; x = region, one marker per model (mean ± SEM over subjects).
    Last panel: the loss in cvR2 that the design alone predicts (noise-only), with the observed loss
    (−adjacent-session cvR2, from the single-voxel cache) as open markers for SP, SP 6 levels and TS."""
    import figlib as fl
    plt, sem = fl.plt, fl.sem
    present = [m for m in SERIES if any((m, s, r) in DD for s in SUBJECTS for r in ROIS)]
    fig, axs = plt.subplots(1, len(PANELS), figsize=(fl.W_FULL * 1.45, 2.9))
    rows, off = [], np.linspace(-0.3, 0.3, len(present))
    for ax, (k, title, ylab, logy) in zip(axs, PANELS):
        for o, m in zip(off, present):
            V = np.array([[DD.get((m, s, r), {}).get(k, np.nan) for r in ROIS] for s in SUBJECTS], float)
            mu, se = np.nanmean(V, 0), sem(V, 0)
            ax.errorbar(np.arange(len(ROIS)) + o, mu, yerr=se, fmt=S_MARK[m], ms=4, color=S_COL[m], elinewidth=0.9, capsize=0, label=S_LAB[m])
            rows += [dict(metric=k, model=m, roi=r, mean=a, sem=b) for r, a, b in zip(ROIS, mu, se)]
        if k == "penalty_adjacent" and SV is not None:
            for o, m in zip(off, present):
                if (m, ROIS[0], "val_r2") not in SV: continue
                V = np.array([[-np.nanmean(fl._adjacent(G)) for G in SV[(m, r, "val_r2")]] for r in ROIS]).T
                ax.plot(np.arange(len(ROIS)) + o, np.nanmean(V, 0), S_MARK[m], ms=6, mfc="none", mec=S_COL[m], mew=1.1)
                rows += [dict(metric="observed -cvR2 adjacent", model=m, roi=r, mean=a) for r, a in zip(ROIS, np.nanmean(V, 0))]
            ax.plot([], [], "o", mfc="none", mec="#444444", label="observed (−cvR², adjacent)")
        if logy:
            ax.set_yscale("log"); ax.yaxis.set_major_formatter(fl.mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(fl.mpl.ticker.NullFormatter())
        ax.set_xticks(range(len(ROIS))); ax.set_xticklabels(ROIS); ax.set_title(title); ax.set_ylabel(ylab)
    h, l = axs[-1].get_legend_handles_labels()
    fig.suptitle("Design of the single-session regressions", fontsize=12, fontweight="bold", y=1.04)
    plt.tight_layout(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False)
    fl.save_fig(fig, name, dict(figure=name, metrics={p[0]: p[2] for p in PANELS},
        note="per voxel and session, median over voxels and sessions, mean ± SEM over subjects; expected loss = "
             "tr[(Xi'Xi)^-1 Xj'Xj]/nj for adjacent sessions (noise-variance units); Gaussian same-distribution value = (p+1)/(n-p-2)",
        gaussian_expectation={m: (p + 1) / (NTR - p - 2) for m, p in [("SP", 18), ("SP 6 levels", 26), ("TS", 58), ("TS lower-order (49)", 49), ("TS higher-order (9)", 9)]}), rows)
    plt.show()

def figure_ridge(name, RT):
    """Adjacent-session cvR2 and Pearson r per model: OLS (open) vs ridge (filled); median over voxels per
    session pair, mean ± SEM over pairs (one subject, one region)."""
    import figlib as fl
    plt, sem = fl.plt, fl.sem
    ms = list(RT["res"]); fig, axs = plt.subplots(1, 3, figsize=(fl.W_FULL, 2.6)); rows, stats = [], {}
    for ax, (k, ylab) in zip(axs[:2], [("r2", "cvR², adjacent sessions"), ("r", "Pearson's r, adjacent sessions")]):
        for x, m in enumerate(ms):
            for kind, filled, dx in [("ols", False, -0.12), ("ridge", True, 0.12)]:
                v = np.nanmedian(RT["res"][m][f"{kind}_{k}"], 1)
                ax.errorbar(x + dx, v.mean(), yerr=sem(v), fmt=S_MARK[m], ms=5, color=S_COL[m], mfc=S_COL[m] if filled else "white", capsize=0)
                rows.append(dict(measure=k, model=m, fit=kind, mean=v.mean(), sem=sem(v)))
                stats[f"{m} {kind} {k}"] = float(v.mean())
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([S_SHORT.get(m, m) for m in ms], fontsize=8); ax.set_ylabel(ylab)
    ax = axs[2]
    for x, m in enumerate(ms):
        lam = np.nanmedian(RT["res"][m]["lam"], 1); ax.plot(np.full(len(lam), x), lam, S_MARK[m], ms=3, color=S_COL[m], alpha=0.6)
    ax.set_yscale("log"); ax.set_xticks(range(len(ms))); ax.set_xticklabels([S_SHORT.get(m, m) for m in ms], fontsize=8)
    ax.set_ylabel("ridge λ / n (GCV)")
    axs[0].plot([], [], "o", mfc="white", mec="#444444", label="OLS"); axs[0].plot([], [], "o", color="#444444", label="ridge")
    axs[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle(f"Does ridge rescue single-session fits? (S{RT['subject']}, {RT['roi']}, sessions 1–{RT['n_sess']})", fontsize=11, fontweight="bold", y=1.04)
    plt.tight_layout()
    fl.save_fig(fig, name, dict(figure=name, subject=RT["subject"], roi=RT["roi"], n_sess=RT["n_sess"], n_voxels=len(RT["voxels"]),
        fit="per voxel: predictors z-scored with the training session; OLS vs ridge, lambda by GCV within the training session",
        stats=stats), rows)
    plt.show()
    for m in ms:
        g = {k: float(np.nanmedian(RT["res"][m][k])) for k in ["ols_r2", "ridge_r2", "ols_r", "ridge_r"]}
        print(f"{m:12s} cvR2 OLS {g['ols_r2']:.3f} -> ridge {g['ridge_r2']:.3f} (gain {g['ridge_r2'] - g['ols_r2']:+.3f});  r OLS {g['ols_r']:.3f} -> ridge {g['ridge_r']:.3f}")
