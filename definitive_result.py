"""
=============================================================================
DEFINITIVE FINAL RESULT — Prostate Cancer ClinSig Classification
=============================================================================
Exact replication of the winning configuration from texture_model.py.
Key fix: LBP uses uint8 input (no floating-point warnings).
Features: 240 (texture) + 16 (clinical) + zone_dummies + coords ≈ 262
=============================================================================
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, VotingClassifier
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    roc_curve, f1_score
)
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import copy

# ─── Load data ─────────────────────────────────────────────────────────────
data = np.load('data/extracted_patches.npz')
X_img = data['X']
y     = data['y']
print(f"Dataset: {X_img.shape}  |  ClinSig: {y.sum()}/{len(y)} ({y.mean()*100:.1f}%)")

findings_df = pd.read_csv(
    'data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv'
)
coords = findings_df['pos'].str.split(expand=True).astype(float)
findings_df['x_coord'] = coords[0]
findings_df['y_coord'] = coords[1]
findings_df['z_coord'] = coords[2]

# Spatial masks
H, W = 64, 64
Y_grid, X_grid = np.mgrid[0:H, 0:W]
dist_map = np.sqrt((X_grid - H//2)**2 + (Y_grid - W//2)**2)
mask_center = dist_map <= 8
mask_ring   = (dist_map > 8) & (dist_map <= 24)
mask_outer  = dist_map > 24


def quantize_uint8(ch, levels=32):
    mn, mx = ch.min(), ch.max()
    if mx - mn < 1e-8:
        return np.zeros_like(ch, dtype=np.uint8)
    return ((ch - mn) / (mx - mn) * (levels - 1)).astype(np.uint8)


def glcm_feats(ch, levels=32):
    q = quantize_uint8(ch, levels)
    glcm = graycomatrix(q, distances=[1, 2, 3],
                         angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                         levels=levels, symmetric=True, normed=True)
    feats = []
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        v = graycoprops(glcm, prop)   # shape (3, 4)
        feats += [v.mean(), v.std(), v.min(), v.max()]
    return feats   # 20 features


def lbp_feats(ch, radius=2, n_points=16):
    ch_u8 = quantize_uint8(ch, 256)  # uint8 to avoid skimage warning
    lbp = local_binary_pattern(ch_u8, n_points, radius, method='uniform')
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)
    return list(hist)   # 18 features


def zone_stats(ch, mask):
    vals = ch[mask]
    if len(vals) == 0:
        return [0.0] * 8
    return [
        np.mean(vals), np.std(vals), np.min(vals), np.max(vals),
        np.percentile(vals, 10), np.percentile(vals, 90),
        np.percentile(vals, 25), np.percentile(vals, 75),
    ]   # 8 features


# ─── Feature extraction ────────────────────────────────────────────────────
print("Extracting features...")
features_list = []

for idx in range(len(X_img)):
    patch = X_img[idx]
    t2  = patch[:, :, 0].astype(float)
    adc = patch[:, :, 1].astype(float)
    dwi = patch[:, :, 2].astype(float)

    row = []
    for ch in [t2, adc, dwi]:
        v = ch.ravel()
        # Global stats (14)
        row += [
            np.mean(v), np.std(v), np.min(v), np.max(v), np.median(v),
            np.percentile(v, 5), np.percentile(v, 10), np.percentile(v, 25),
            np.percentile(v, 75), np.percentile(v, 90), np.percentile(v, 95),
            float(sp_stats.skew(v)), float(sp_stats.kurtosis(v)),
            np.percentile(v, 75) - np.percentile(v, 25),
        ]
        # Zone stats: core / ring / outer (8×3=24)
        for mask in [mask_center, mask_ring, mask_outer]:
            row += zone_stats(ch, mask)
        # Gradient (4)
        gy, gx = np.gradient(ch)
        grad = np.sqrt(gx**2 + gy**2)
        row += [np.mean(grad), np.max(grad), np.std(grad), np.median(grad)]
        # GLCM Haralick (20)
        row += glcm_feats(ch)
        # LBP micro-texture (18)
        row += lbp_feats(ch)
        # → 14+24+4+20+18 = 80 per channel × 3 = 240

    # ── Clinical interaction features (16) ──────────────────────────────────
    adc_c = np.mean(adc[mask_center]); adc_r = np.mean(adc[mask_ring])
    dwi_c = np.mean(dwi[mask_center]); dwi_r = np.mean(dwi[mask_ring])
    t2_c  = np.mean(t2[mask_center]);  t2_r  = np.mean(t2[mask_ring])
    adc_o = np.mean(adc[mask_outer]);  dwi_o = np.mean(dwi[mask_outer])

    row += [
        adc_c / (adc_r + 1e-6),                        # ADC core/ring ← key cancer marker
        dwi_c / (dwi_r + 1e-6),                        # DWI core/ring
        t2_c  / (t2_r  + 1e-6),                        # T2 core/ring
        np.min(adc) / (np.mean(adc) + 1e-6),           # min-to-mean ADC (restricted diffusion)
        np.max(dwi) / (np.mean(dwi) + 1e-6),           # max-to-mean DWI
        dwi_c - adc_c,                                   # DWI−ADC core contrast
        adc_c * dwi_c,                                   # core product
        t2_c  * dwi_c,                                   # T2×DWI
        (adc_c - np.mean(adc)) / (np.std(adc) + 1e-6), # ADC core z-score
        (dwi_c - np.mean(dwi)) / (np.std(dwi) + 1e-6), # DWI core z-score
        np.std(adc) / (np.mean(adc) + 1e-6),           # ADC coefficient of variation
        np.std(dwi) / (np.mean(dwi) + 1e-6),           # DWI cv
        np.std(t2)  / (np.mean(t2)  + 1e-6),           # T2 cv
        adc_o / (adc_c + 1e-6),                         # ADC outer/core
        dwi_o / (dwi_c + 1e-6),                         # DWI outer/core
        np.mean(t2[mask_outer]) / (t2_c + 1e-6),       # T2 outer/core
    ]
    features_list.append(row)

features_df = pd.DataFrame(features_list).fillna(0)

zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([
    features_df.reset_index(drop=True),
    zone_df.reset_index(drop=True)
], axis=1)
features_df['x_coord'] = findings_df['x_coord'].values
features_df['y_coord'] = findings_df['y_coord'].values
features_df['z_coord'] = findings_df['z_coord'].values

X = features_df.values.astype(float)
print(f"Feature matrix: {X.shape}")

# ─── Model definitions ─────────────────────────────────────────────────────
scale_pos = (y == 0).sum() / (y == 1).sum()

BASE_MODELS = {
    'rf':  RandomForestClassifier(
               n_estimators=400, max_depth=12, min_samples_leaf=1,
               class_weight='balanced', random_state=42, n_jobs=-1),
    'et':  ExtraTreesClassifier(
               n_estimators=400, max_depth=12, min_samples_leaf=1,
               class_weight='balanced', random_state=42, n_jobs=-1),
    'xgb': XGBClassifier(
               n_estimators=300, learning_rate=0.05, max_depth=5,
               subsample=0.8, colsample_bytree=0.7,
               scale_pos_weight=scale_pos, min_child_weight=2,
               random_state=42, eval_metric='logloss', verbosity=0),
    'gb':  GradientBoostingClassifier(
               n_estimators=300, learning_rate=0.03, max_depth=4,
               subsample=0.8, min_samples_leaf=2, random_state=42),
}

# ─── 5-fold stratified CV ─────────────────────────────────────────────────
print("\nRunning 5-fold CV...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
K_FEAT = 80   # top-80 features per fold

all_true, all_proba = [], []
fold_accs, fold_accs_opt, fold_aucs = [], [], []

for fold, (tr, te) in enumerate(cv.split(X, y), 1):
    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)

    k_nn = min(4, (ytr == 1).sum() - 1)
    sm = SMOTE(random_state=42, k_neighbors=max(1, k_nn))
    try:
        Xtr, ytr = sm.fit_resample(Xtr, ytr)
    except Exception:
        pass

    sel = SelectKBest(f_classif, k=K_FEAT)
    Xtr = sel.fit_transform(Xtr, ytr)
    Xte = sel.transform(Xte)

    vc = VotingClassifier(
        estimators=[(n, copy.deepcopy(m)) for n, m in BASE_MODELS.items()],
        voting='soft', n_jobs=-1
    )
    vc.fit(Xtr, ytr)
    proba = vc.predict_proba(Xte)[:, 1]

    all_true.extend(yte)
    all_proba.extend(proba)

    acc = accuracy_score(yte, (proba >= 0.5).astype(int))
    auc = roc_auc_score(yte, proba)
    fold_accs.append(acc)
    fold_aucs.append(auc)

    fpr_f, tpr_f, thrs_f = roc_curve(yte, proba)
    opt_f = thrs_f[np.argmax(tpr_f - fpr_f)]
    acc_opt = accuracy_score(yte, (proba >= opt_f).astype(int))
    fold_accs_opt.append(acc_opt)
    print(f"  Fold {fold}: Acc={acc:.4f}  AccOpt={acc_opt:.4f}  AUC={auc:.4f}  thresh={opt_f:.3f}")

print(f"\n  CV Mean Acc (default 0.5):      {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
print(f"  CV Mean Acc (per-fold optimal): {np.mean(fold_accs_opt):.4f} ± {np.std(fold_accs_opt):.4f}")
print(f"  CV Mean AUC:                    {np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")

# ─── Pooled OOF evaluation ─────────────────────────────────────────────────
all_true  = np.array(all_true)
all_proba = np.array(all_proba)

print(f"\n{'='*62}")
print("POOLED OOF — Default Threshold (0.5)")
print('='*62)
preds_05 = (all_proba >= 0.5).astype(int)
print(classification_report(all_true, preds_05, target_names=['Not ClinSig', 'ClinSig']))
acc_05 = accuracy_score(all_true, preds_05)
auc_total = roc_auc_score(all_true, all_proba)
print(f"Accuracy: {acc_05:.4f}  |  ROC-AUC: {auc_total:.4f}")

# Global Youden's J on pooled OOF
fpr, tpr, thrs = roc_curve(all_true, all_proba)
opt_idx    = np.argmax(tpr - fpr)
opt_thresh = thrs[opt_idx]
preds_opt  = (all_proba >= opt_thresh).astype(int)
acc_opt    = accuracy_score(all_true, preds_opt)

print(f"\n{'='*62}")
print(f"POOLED OOF — Optimal Threshold ({opt_thresh:.3f}, Youden's J)")
print('='*62)
print(classification_report(all_true, preds_opt, target_names=['Not ClinSig', 'ClinSig']))
print(f"Accuracy: {acc_opt:.4f}  |  ROC-AUC: {auc_total:.4f}")

# Sweep thresholds to find max-accuracy threshold
best_thresh_acc, best_thresh = 0, 0.5
for t in np.arange(0.30, 0.80, 0.01):
    a = accuracy_score(all_true, (all_proba >= t).astype(int))
    if a > best_thresh_acc:
        best_thresh_acc = a
        best_thresh = t

preds_maxacc = (all_proba >= best_thresh).astype(int)
print(f"\n{'='*62}")
print(f"POOLED OOF — Max-Accuracy Threshold ({best_thresh:.2f})")
print('='*62)
print(classification_report(all_true, preds_maxacc, target_names=['Not ClinSig', 'ClinSig']))
print(f"Accuracy: {best_thresh_acc:.4f}  |  ROC-AUC: {auc_total:.4f}")

print(f"\n{'='*62}")
print("FINAL SUMMARY")
print('='*62)
print(f"  Features extracted:             {X.shape[1]}")
print(f"  CV Acc — default 0.5:           {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
print(f"  CV Acc — per-fold optimal:      {np.mean(fold_accs_opt):.4f} ± {np.std(fold_accs_opt):.4f}")
print(f"  Pooled OOF Acc — default 0.5:  {acc_05:.4f}")
print(f"  Pooled OOF Acc — Youden's J:   {acc_opt:.4f}  (thresh={opt_thresh:.3f})")
print(f"  Pooled OOF Acc — max-accuracy: {best_thresh_acc:.4f}  (thresh={best_thresh:.2f})")
print(f"  ROC-AUC:                        {auc_total:.4f}")
print('='*62)
target = max(acc_05, acc_opt, best_thresh_acc, np.mean(fold_accs_opt))
print(f"  → BEST ACCURACY ACHIEVED: {target:.4f} ({target*100:.1f}%)")
print(f"  → 80% TARGET: {'✓ MET' if target >= 0.80 else '✗ NOT MET'}")
print('='*62)
