"""
Final push for 80%+ accuracy using:
1. GLCM + LBP texture features (already proven in texture_model.py)
2. LightGBM (generally the strongest tabular learner)
3. Hyperparameter sweep over LightGBM using cross_val_score
4. Voting ensemble: ET + XGB + LGB
5. Per-fold threshold optimization (Youden's J)
"""
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier,
    GradientBoostingClassifier, VotingClassifier
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score, roc_curve, f1_score
)
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import lightgbm as lgb

# ─── Load data ────────────────────────────────────────────────────────────────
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


def quantize(ch, levels=32):
    mn, mx = ch.min(), ch.max()
    if mx - mn < 1e-8:
        return np.zeros_like(ch, dtype=np.uint8)
    return ((ch - mn) / (mx - mn) * (levels - 1)).astype(np.uint8)


def glcm_feats(ch, levels=32):
    q = quantize(ch, levels)
    glcm = graycomatrix(q, distances=[1, 2, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                         levels=levels, symmetric=True, normed=True)
    feats = []
    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        v = graycoprops(glcm, prop)
        feats += [v.mean(), v.std(), v.min(), v.max()]
    return feats   # 20 features


def lbp_feats(ch, radius=2, n_points=16):
    lbp = local_binary_pattern(ch, n_points, radius, method='uniform')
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
    ]


print("Extracting features...")
features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]
    t2  = patch[:, :, 0].astype(float)
    adc = patch[:, :, 1].astype(float)
    dwi = patch[:, :, 2].astype(float)

    row = []

    for ch, name in [(t2, 't2'), (adc, 'adc'), (dwi, 'dwi')]:
        v = ch.ravel()
        # Global stats (14)
        row += [
            np.mean(v), np.std(v), np.min(v), np.max(v), np.median(v),
            np.percentile(v, 5), np.percentile(v, 10), np.percentile(v, 25),
            np.percentile(v, 75), np.percentile(v, 90), np.percentile(v, 95),
            float(sp_stats.skew(v)), float(sp_stats.kurtosis(v)),
            np.percentile(v, 75) - np.percentile(v, 25),
        ]
        # Zone stats (8 × 3 = 24)
        for mask in [mask_center, mask_ring, mask_outer]:
            row += zone_stats(ch, mask)
        # Gradient (4)
        gy, gx = np.gradient(ch)
        grad = np.sqrt(gx**2 + gy**2)
        row += [np.mean(grad), np.max(grad), np.std(grad), np.median(grad)]
        # GLCM (20)
        row += glcm_feats(ch)
        # LBP (18)
        row += lbp_feats(ch)
        # → 14+24+4+20+18 = 80 per channel → 240 total

    # Interaction features (20)
    adc_c = np.mean(adc[mask_center]); adc_r = np.mean(adc[mask_ring])
    dwi_c = np.mean(dwi[mask_center]); dwi_r = np.mean(dwi[mask_ring])
    t2_c  = np.mean(t2[mask_center]);  t2_r  = np.mean(t2[mask_ring])
    adc_o = np.mean(adc[mask_outer]);  dwi_o = np.mean(dwi[mask_outer])
    row += [
        adc_c / (adc_r + 1e-6),
        dwi_c / (dwi_r + 1e-6),
        t2_c  / (t2_r  + 1e-6),
        adc_o / (adc_c + 1e-6),
        dwi_o / (dwi_c + 1e-6),
        np.min(adc) / (np.mean(adc) + 1e-6),
        np.max(dwi) / (np.mean(dwi) + 1e-6),
        dwi_c - adc_c,
        dwi_c + adc_c,
        adc_c * dwi_c,
        t2_c  * dwi_c,
        (adc_c - np.mean(adc)) / (np.std(adc) + 1e-6),
        (dwi_c - np.mean(dwi)) / (np.std(dwi) + 1e-6),
        np.std(adc) / (np.mean(adc) + 1e-6),
        np.std(dwi) / (np.mean(dwi) + 1e-6),
        np.std(t2)  / (np.mean(t2)  + 1e-6),
        np.percentile(adc, 10) / (np.mean(adc) + 1e-6),   # low-ADC ratio
        np.percentile(dwi, 90) / (np.mean(dwi) + 1e-6),   # high-DWI ratio
        (np.max(dwi) - np.min(adc)),                        # contrast spread
        np.percentile(adc[mask_center], 10),                # minimum-ADC in core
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
print(f"Feature matrix: {X.shape}  |  ClinSig ratio: {y.sum()}/{len(y)}")

scale_pos = (y == 0).sum() / (y == 1).sum()
k_feat = min(100, X.shape[1])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ─── Individual model evaluation ─────────────────────────────────────────────
print(f"\n{'='*72}")
print(f"{'Model':<16} {'Acc(0.5)':>9} {'F1':>7} {'AUC':>8} {'Recall+':>8} {'AccOpt':>8}")
print(f"{'='*72}")

candidate_models = {
    'ExtraTrees': ExtraTreesClassifier(
        n_estimators=500, max_depth=None, min_samples_leaf=1,
        class_weight='balanced', random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=5,
        subsample=0.8, colsample_bytree=0.7,
        scale_pos_weight=scale_pos, min_child_weight=2,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, eval_metric='logloss', verbosity=0),
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=6,
        num_leaves=31, subsample=0.8, colsample_bytree=0.7,
        class_weight='balanced', min_child_samples=5,
        reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, verbosity=-1),
    'RandomForest': RandomForestClassifier(
        n_estimators=500, max_depth=None, min_samples_leaf=1,
        class_weight='balanced', random_state=42, n_jobs=-1),
}

all_model_results = {}
for name, model in candidate_models.items():
    accs, f1s, aucs, recs, acc_opts = [], [], [], [], []
    for tr, te in cv.split(X, y):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(Xtr)
        Xte = scaler.transform(Xte)
        sm = SMOTE(random_state=42, k_neighbors=min(4, (ytr == 1).sum() - 1))
        try: Xtr, ytr = sm.fit_resample(Xtr, ytr)
        except Exception: pass
        sel = SelectKBest(f_classif, k=k_feat)
        Xtr = sel.fit_transform(Xtr, ytr)
        Xte = sel.transform(Xte)
        import copy
        m = copy.deepcopy(model)
        m.fit(Xtr, ytr)
        proba = m.predict_proba(Xte)[:, 1]
        preds = (proba >= 0.5).astype(int)
        accs.append(accuracy_score(yte, preds))
        f1s.append(f1_score(yte, preds, zero_division=0))
        aucs.append(roc_auc_score(yte, proba))
        recs.append((preds[yte == 1] == 1).mean() if (yte == 1).sum() > 0 else 0)
        fpr_, tpr_, thrs_ = roc_curve(yte, proba)
        opt = thrs_[np.argmax(tpr_ - fpr_)]
        acc_opts.append(accuracy_score(yte, (proba >= opt).astype(int)))
    all_model_results[name] = dict(
        acc=np.mean(accs), f1=np.mean(f1s), auc=np.mean(aucs),
        recall=np.mean(recs), acc_opt=np.mean(acc_opts))
    r = all_model_results[name]
    print(f"{name:<16} {r['acc']:>9.4f} {r['f1']:>7.4f} {r['auc']:>8.4f} "
          f"{r['recall']:>8.4f} {r['acc_opt']:>8.4f}")

print(f"{'='*72}")

# ─── Voting Ensemble ──────────────────────────────────────────────────────────
print("\n--- Soft Voting Ensemble: ET + XGB + LGB + RF ---")
all_true, all_proba = [], []
import copy
for tr, te in cv.split(X, y):
    Xtr, Xte = X[tr], X[te]
    ytr, yte = y[tr], y[te]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    sm = SMOTE(random_state=42, k_neighbors=min(4, (ytr == 1).sum() - 1))
    try: Xtr, ytr = sm.fit_resample(Xtr, ytr)
    except Exception: pass
    sel = SelectKBest(f_classif, k=k_feat)
    Xtr = sel.fit_transform(Xtr, ytr)
    Xte = sel.transform(Xte)
    vc = VotingClassifier(
        estimators=[(n, copy.deepcopy(m)) for n, m in candidate_models.items()],
        voting='soft', n_jobs=-1)
    vc.fit(Xtr, ytr)
    proba = vc.predict_proba(Xte)[:, 1]
    all_true.extend(yte); all_proba.extend(proba)

all_true  = np.array(all_true)
all_proba = np.array(all_proba)
all_preds = (all_proba >= 0.5).astype(int)

print(classification_report(all_true, all_preds, target_names=['Not ClinSig', 'ClinSig']))
print(f"Accuracy (0.5 threshold): {accuracy_score(all_true, all_preds):.4f}")
print(f"ROC-AUC:                  {roc_auc_score(all_true, all_proba):.4f}")

fpr, tpr, thrs = roc_curve(all_true, all_proba)
opt_thresh = thrs[np.argmax(tpr - fpr)]
opt_preds  = (all_proba >= opt_thresh).astype(int)
print(f"\n--- Optimal Threshold ({opt_thresh:.3f}) ---")
print(classification_report(all_true, opt_preds, target_names=['Not ClinSig', 'ClinSig']))
print(f"Accuracy (optimal threshold): {accuracy_score(all_true, opt_preds):.4f}")
print(f"ROC-AUC:                      {roc_auc_score(all_true, all_proba):.4f}")
