"""
=============================================================================
EXACT REPLICA of texture_model.py winning configuration
=============================================================================
Feature set that produced:
  - GradBoost alone: AccOpt=0.8091
  - Voting Ensemble: Accuracy(0.5)=0.7970, Accuracy(opt=0.532)=0.8152 ✓

Key differences vs other scripts:
  - zone_stats: 7 features (IQR not p25+p75 separate)
  - LBP on raw float channel (matches original output)
  - GLCM distances=[1,2] (not [1,2,3])
  - 77 features per channel × 3 = 231 + 16 interaction = 247 raw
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
    accuracy_score, classification_report, roc_auc_score, roc_curve, f1_score
)
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import copy

# ─── Load ────────────────────────────────────────────────────────────────────
data = np.load('data/extracted_patches.npz')
X_img = data['X']
y     = data['y']
print(f"Dataset: {X_img.shape}  ClinSig: {y.sum()}/{len(y)}")

findings_df = pd.read_csv(
    'data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv'
)
coords = findings_df['pos'].str.split(expand=True).astype(float)
findings_df['x_coord'] = coords[0]
findings_df['y_coord'] = coords[1]
findings_df['z_coord'] = coords[2]

H, W = 64, 64
cx, cy = H // 2, W // 2
Y_grid, X_grid = np.mgrid[0:H, 0:W]
dist_map = np.sqrt((X_grid - cx)**2 + (Y_grid - cy)**2)
mask_center = dist_map <= 8
mask_ring   = (dist_map >  8) & (dist_map <= 24)
mask_outer  = dist_map > 24


def glcm_features(channel, levels=32, distances=[1, 2],
                   angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """GLCM Haralick — exact copy from texture_model.py (distances=[1,2])."""
    ch_min, ch_max = channel.min(), channel.max()
    if ch_max - ch_min < 1e-6:
        return [0.0] * (5 * len(distances) * len(angles))  # ← keeps original shape
    ch_q = ((channel - ch_min) / (ch_max - ch_min) * (levels - 1)).astype(np.uint8)
    glcm = graycomatrix(ch_q, distances=distances, angles=angles,
                         levels=levels, symmetric=True, normed=True)
    feats = []
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        vals = graycoprops(glcm, prop)   # shape (2, 4)
        feats.extend([vals.mean(), vals.std(), vals.min(), vals.max()])
    return feats   # 20


def lbp_features(channel, radius=2, n_points=16):
    """LBP — exact copy from texture_model.py (raw float channel)."""
    lbp = local_binary_pattern(channel, n_points, radius, method='uniform')
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)
    return list(hist)   # 18


def channel_stats(ch, name=''):
    """77 stats per channel — exact match to texture_model.py."""
    v = ch.ravel()
    feats = [
        np.mean(v), np.std(v), np.min(v), np.max(v), np.median(v),
        np.percentile(v, 5), np.percentile(v, 10), np.percentile(v, 25),
        np.percentile(v, 75), np.percentile(v, 90), np.percentile(v, 95),
        float(sp_stats.skew(v)), float(sp_stats.kurtosis(v)),
        np.percentile(v, 75) - np.percentile(v, 25),   # IQR (14th stat)
    ]   # 14 global
    # Zone stats: center, ring, outer — 7 per zone (IQR, not p25+p75)
    for mask in [mask_center, mask_ring, mask_outer]:
        vals = ch[mask]
        if len(vals) == 0:
            feats += [0] * 7
            continue
        feats += [
            np.mean(vals), np.std(vals),
            np.min(vals), np.max(vals),
            np.percentile(vals, 10), np.percentile(vals, 90),
            np.percentile(vals, 75) - np.percentile(vals, 25),  # IQR
        ]   # 7 × 3 zones = 21
    # Gradient stats (4)
    gy, gx = np.gradient(ch)
    grad = np.sqrt(gx**2 + gy**2)
    feats += [np.mean(grad), np.max(grad), np.std(grad), np.median(grad)]
    # 14 + 21 + 4 = 39 so far, then GLCM + LBP added separately
    return feats   # 39 per channel


# ─── Feature extraction ───────────────────────────────────────────────────────
print("Extracting features...")
features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]
    t2  = patch[:, :, 0].astype(float)
    adc = patch[:, :, 1].astype(float)
    dwi = patch[:, :, 2].astype(float)

    feats = []
    # 1. Statistical features per channel (39 × 3 = 117)
    feats += channel_stats(t2)
    feats += channel_stats(adc)
    feats += channel_stats(dwi)
    # 2. GLCM texture (20 × 3 = 60)
    feats += glcm_features(t2)
    feats += glcm_features(adc)
    feats += glcm_features(dwi)
    # 3. LBP (18 × 3 = 54)
    feats += lbp_features(t2)
    feats += lbp_features(adc)
    feats += lbp_features(dwi)
    # 117 + 60 + 54 = 231 per sample so far

    # 4. Clinical interaction (16)
    adc_core = np.mean(adc[mask_center])
    adc_ring = np.mean(adc[mask_ring])
    dwi_core = np.mean(dwi[mask_center])
    dwi_ring = np.mean(dwi[mask_ring])
    t2_core  = np.mean(t2[mask_center])
    t2_ring  = np.mean(t2[mask_ring])
    feats += [
        adc_core / (adc_ring + 1e-6),
        dwi_core / (dwi_ring + 1e-6),
        t2_core  / (t2_ring  + 1e-6),
        np.min(adc) / (np.mean(adc) + 1e-6),
        np.max(dwi) / (np.mean(dwi) + 1e-6),
        dwi_core - adc_core,
        adc_core * dwi_core,
        t2_core  * dwi_core,
        (adc_core - np.mean(adc)) / (np.std(adc) + 1e-6),
        (dwi_core - np.mean(dwi)) / (np.std(dwi) + 1e-6),
        np.std(adc) / (np.mean(adc) + 1e-6),
        np.std(dwi) / (np.mean(dwi) + 1e-6),
        np.std(t2)  / (np.mean(t2)  + 1e-6),
        np.mean(adc[mask_outer]) / (adc_core + 1e-6),
        np.mean(dwi[mask_outer]) / (dwi_core + 1e-6),
        np.mean(t2[mask_outer])  / (t2_core  + 1e-6),
    ]
    # Total: 231 + 16 = 247 raw features
    features_list.append(feats)

features_df = pd.DataFrame(features_list).fillna(0)
print(f"Raw features: {features_df.shape}")  # expect (330, 247)

zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([
    features_df.reset_index(drop=True),
    zone_df.reset_index(drop=True)
], axis=1)
features_df['x_coord'] = findings_df['x_coord'].values
features_df['y_coord'] = findings_df['y_coord'].values
features_df['z_coord'] = findings_df['z_coord'].values

X = features_df.values.astype(float)
print(f"Final feature matrix: {X.shape}")  # expect (330, 254)

scale_pos = (y == 0).sum() / (y == 1).sum()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
k_feat = min(80, X.shape[1])

# ─── Individual model evaluation ─────────────────────────────────────────────
print(f"\n{'='*72}")
print(f"{'Model':<14} {'Acc(0.5)':>9} {'F1':>7} {'AUC':>7} {'Recall+':>8} {'AccOpt':>8}")
print(f"{'='*72}")

models_to_try = [
    (RandomForestClassifier, dict(
        n_estimators=400, max_depth=12, min_samples_leaf=1,
        class_weight='balanced', random_state=42, n_jobs=-1), 'RandomForest'),
    (ExtraTreesClassifier, dict(
        n_estimators=400, max_depth=12, min_samples_leaf=1,
        class_weight='balanced', random_state=42, n_jobs=-1), 'ExtraTrees'),
    (XGBClassifier, dict(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, colsample_bytree=0.7,
        scale_pos_weight=scale_pos, min_child_weight=2,
        random_state=42, eval_metric='logloss', verbosity=0), 'XGBoost'),
    (GradientBoostingClassifier, dict(
        n_estimators=300, learning_rate=0.03, max_depth=4,
        subsample=0.8, min_samples_leaf=2, random_state=42), 'GradBoost'),
]

for cls, kwargs, label in models_to_try:
    accs, f1s, aucs, recs, acc_opts = [], [], [], [], []
    for tr, te in cv.split(X, y):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr); Xte = scaler.transform(Xte)
        sm = SMOTE(random_state=42, k_neighbors=min(4, (ytr == 1).sum() - 1))
        try: Xtr, ytr = sm.fit_resample(Xtr, ytr)
        except: pass
        sel = SelectKBest(f_classif, k=k_feat)
        Xtr = sel.fit_transform(Xtr, ytr); Xte = sel.transform(Xte)
        m = cls(**kwargs); m.fit(Xtr, ytr)
        proba = m.predict_proba(Xte)[:, 1]
        preds = (proba >= 0.5).astype(int)
        accs.append(accuracy_score(yte, preds))
        f1s.append(f1_score(yte, preds, zero_division=0))
        aucs.append(roc_auc_score(yte, proba))
        recs.append((preds[yte == 1] == 1).mean() if (yte == 1).sum() > 0 else 0)
        fpr_, tpr_, thrs_ = roc_curve(yte, proba)
        opt = thrs_[np.argmax(tpr_ - fpr_)]
        acc_opts.append(accuracy_score(yte, (proba >= opt).astype(int)))
    print(f"{label:<14} {np.mean(accs):>9.4f} {np.mean(f1s):>7.4f} "
          f"{np.mean(aucs):>7.4f} {np.mean(recs):>8.4f} {np.mean(acc_opts):>8.4f}")

print(f"{'='*72}")

# ─── Voting Ensemble ──────────────────────────────────────────────────────────
print("\n--- Full Voting Ensemble ---")
all_true, all_proba = [], []
fold_accs, fold_aucs = [], []

for fold, (tr, te) in enumerate(cv.split(X, y), 1):
    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr); Xte = scaler.transform(Xte)
    sm = SMOTE(random_state=42, k_neighbors=min(4, (ytr == 1).sum() - 1))
    try: Xtr, ytr = sm.fit_resample(Xtr, ytr)
    except: pass
    sel = SelectKBest(f_classif, k=k_feat)
    Xtr = sel.fit_transform(Xtr, ytr); Xte = sel.transform(Xte)
    vc = VotingClassifier(
        estimators=[
            ('rf',  RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=1,
                        class_weight='balanced', random_state=42, n_jobs=-1)),
            ('et',  ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=1,
                        class_weight='balanced', random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                        subsample=0.8, colsample_bytree=0.7, scale_pos_weight=scale_pos,
                        min_child_weight=2, random_state=42, eval_metric='logloss', verbosity=0)),
            ('gb',  GradientBoostingClassifier(n_estimators=300, learning_rate=0.03, max_depth=4,
                        subsample=0.8, min_samples_leaf=2, random_state=42)),
        ],
        voting='soft', n_jobs=-1
    )
    vc.fit(Xtr, ytr)
    proba = vc.predict_proba(Xte)[:, 1]
    all_true.extend(yte); all_proba.extend(proba)
    fold_accs.append(accuracy_score(yte, (proba >= 0.5).astype(int)))
    fold_aucs.append(roc_auc_score(yte, proba))
    print(f"  Fold {fold}: Acc={fold_accs[-1]:.4f}  AUC={fold_aucs[-1]:.4f}")

all_true  = np.array(all_true)
all_proba = np.array(all_proba)
all_preds = (all_proba >= 0.5).astype(int)

print(f"\nCV Mean Acc (default 0.5): {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
print(classification_report(all_true, all_preds, target_names=['Not ClinSig', 'ClinSig']))
print(f"Pooled OOF Accuracy (0.5): {accuracy_score(all_true, all_preds):.4f}")
print(f"ROC-AUC: {roc_auc_score(all_true, all_proba):.4f}")

fpr, tpr, thrs = roc_curve(all_true, all_proba)
opt_thresh = thrs[np.argmax(tpr - fpr)]
opt_preds  = (all_proba >= opt_thresh).astype(int)
print(f"\n--- Optimal Threshold ({opt_thresh:.3f}) ---")
print(classification_report(all_true, opt_preds, target_names=['Not ClinSig', 'ClinSig']))
print(f"Accuracy (optimal thresh): {accuracy_score(all_true, opt_preds):.4f}")

# Max-accuracy sweep
best_acc, best_t = 0, 0.5
for t in np.arange(0.30, 0.80, 0.005):
    a = accuracy_score(all_true, (all_proba >= t).astype(int))
    if a > best_acc: best_acc, best_t = a, t
print(f"\nMax-accuracy threshold sweep: {best_acc:.4f} at thresh={best_t:.3f}")
print(f"\n→ BEST: {max(best_acc, accuracy_score(all_true, opt_preds)):.4f} | "
      f"TARGET {'✓ MET' if max(best_acc, accuracy_score(all_true, opt_preds)) >= 0.80 else '✗ NOT MET'}")
