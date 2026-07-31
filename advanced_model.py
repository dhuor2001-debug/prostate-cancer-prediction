"""
Advanced Prostate Cancer ClinSig Classification
Strategy:
  1. Rich radiomics: center vs ring statistics, texture, spatial moments
  2. ADC/DWI clinical features (low ADC = restricted diffusion = cancer)
  3. Stacking ensemble (RF + ET + XGB → LR meta)
  4. Threshold tuning per fold on ROC curve
  5. Stratified 5-fold cross-validation with balanced class weights
"""
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    roc_curve, f1_score
)
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# ─── 1. Load data ────────────────────────────────────────────────────────────
data = np.load('data/extracted_patches.npz')
X_img = data['X']   # (N, 64, 64, 3) — channels: T2, ADC, DWI
y     = data['y']   # (N,) — 0=not ClinSig, 1=ClinSig
print(f"Dataset: {X_img.shape}, positives: {y.sum()}/{len(y)}")

findings_df = pd.read_csv(
    'data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv'
)
coords = findings_df['pos'].str.split(expand=True).astype(float)
findings_df['x_coord'] = coords[0]
findings_df['y_coord'] = coords[1]
findings_df['z_coord'] = coords[2]

# ─── 2. Rich feature extraction ──────────────────────────────────────────────
H, W = 64, 64
# Define center/ring masks
cx, cy = H // 2, W // 2
r_inner, r_outer = 8, 24   # inner core and outer ring

Y_grid, X_grid = np.mgrid[0:H, 0:W]
dist_map = np.sqrt((X_grid - cx)**2 + (Y_grid - cy)**2)
mask_center = dist_map <= r_inner
mask_ring   = (dist_map > r_inner) & (dist_map <= r_outer)
mask_full   = np.ones((H, W), dtype=bool)


def channel_features(ch, name):
    """Extract comprehensive statistics from a single channel."""
    feats = {}
    # Global stats
    feats[f'{name}_mean']   = np.mean(ch)
    feats[f'{name}_std']    = np.std(ch)
    feats[f'{name}_min']    = np.min(ch)
    feats[f'{name}_max']    = np.max(ch)
    feats[f'{name}_median'] = np.median(ch)
    for pct in [5, 10, 25, 75, 90, 95]:
        feats[f'{name}_p{pct}'] = np.percentile(ch, pct)
    feats[f'{name}_skew']   = float(sp_stats.skew(ch.ravel()))
    feats[f'{name}_kurt']   = float(sp_stats.kurtosis(ch.ravel()))
    feats[f'{name}_iqr']    = np.percentile(ch, 75) - np.percentile(ch, 25)

    # Zone stats
    for zone_name, mask in [('core', mask_center), ('ring', mask_ring)]:
        vals = ch[mask]
        if len(vals) == 0:
            continue
        feats[f'{name}_{zone_name}_mean'] = np.mean(vals)
        feats[f'{name}_{zone_name}_std']  = np.std(vals)
        feats[f'{name}_{zone_name}_min']  = np.min(vals)
        feats[f'{name}_{zone_name}_max']  = np.max(vals)
        feats[f'{name}_{zone_name}_p10']  = np.percentile(vals, 10)
        feats[f'{name}_{zone_name}_p90']  = np.percentile(vals, 90)

    # Gradient magnitude (edge strength)
    gy, gx = np.gradient(ch)
    grad_mag = np.sqrt(gx**2 + gy**2)
    feats[f'{name}_grad_mean'] = np.mean(grad_mag)
    feats[f'{name}_grad_max']  = np.max(grad_mag)
    feats[f'{name}_grad_std']  = np.std(grad_mag)

    return feats


features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]
    t2  = patch[:, :, 0].astype(float)
    adc = patch[:, :, 1].astype(float)
    dwi = patch[:, :, 2].astype(float)

    feats = {}
    feats.update(channel_features(t2,  'T2'))
    feats.update(channel_features(adc, 'ADC'))
    feats.update(channel_features(dwi, 'DWI'))

    # ── Clinical/interaction features ────────────────────────────────────────
    # Low ADC in lesion center = restricted diffusion → cancer marker
    adc_core_mean = np.mean(adc[mask_center])
    adc_ring_mean = np.mean(adc[mask_ring])
    dwi_core_mean = np.mean(dwi[mask_center])
    dwi_ring_mean = np.mean(dwi[mask_ring])
    t2_core_mean  = np.mean(t2[mask_center])
    t2_ring_mean  = np.mean(t2[mask_ring])

    feats['ADC_core_to_ring_ratio']   = adc_core_mean / (adc_ring_mean + 1e-6)
    feats['DWI_core_to_ring_ratio']   = dwi_core_mean / (dwi_ring_mean + 1e-6)
    feats['T2_core_to_ring_ratio']    = t2_core_mean  / (t2_ring_mean  + 1e-6)
    feats['ADC_min_to_mean_ratio']    = np.min(adc)   / (np.mean(adc)  + 1e-6)
    feats['DWI_max_to_mean_ratio']    = np.max(dwi)   / (np.mean(dwi)  + 1e-6)
    feats['ADC_DWI_core_product']     = adc_core_mean * dwi_core_mean
    feats['DWI_minus_ADC_core']       = dwi_core_mean - adc_core_mean
    feats['T2_DWI_core_product']      = t2_core_mean  * dwi_core_mean

    # Normalized ADC (z-score within patch → lesion relative to surrounding)
    adc_global_mean = np.mean(adc)
    adc_global_std  = np.std(adc) + 1e-6
    feats['ADC_core_zscore'] = (adc_core_mean - adc_global_mean) / adc_global_std

    # DWI signal enhancement ratio
    dwi_global_mean = np.mean(dwi)
    feats['DWI_core_zscore'] = (dwi_core_mean - dwi_global_mean) / (np.std(dwi) + 1e-6)

    # Coefficient of variation
    feats['ADC_cv'] = np.std(adc) / (np.mean(adc) + 1e-6)
    feats['DWI_cv'] = np.std(dwi) / (np.mean(dwi) + 1e-6)
    feats['T2_cv']  = np.std(t2)  / (np.mean(t2)  + 1e-6)

    features_list.append(feats)

features_df = pd.DataFrame(features_list).fillna(0)
print(f"Features shape: {features_df.shape}")

# Add zone (one-hot) and coordinates
zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([features_df.reset_index(drop=True),
                          zone_df.reset_index(drop=True)], axis=1)
features_df['x_coord'] = findings_df['x_coord'].values
features_df['y_coord'] = findings_df['y_coord'].values
features_df['z_coord'] = findings_df['z_coord'].values

X = features_df.values.astype(float)
print(f"Final feature matrix: {X.shape}  |  Class balance: {y.sum()}/{len(y)}")

# ─── 3. Define models ────────────────────────────────────────────────────────
rf_params  = dict(n_estimators=300, max_depth=8, min_samples_leaf=2,
                  class_weight='balanced', random_state=42, n_jobs=-1)
et_params  = dict(n_estimators=300, max_depth=8, min_samples_leaf=2,
                  class_weight='balanced', random_state=42, n_jobs=-1)
xgb_params = dict(n_estimators=200, learning_rate=0.05, max_depth=4,
                  subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
                  random_state=42, eval_metric='logloss', verbosity=0)
gb_params  = dict(n_estimators=200, learning_rate=0.03, max_depth=3,
                  subsample=0.8, random_state=42)
svc_params = dict(C=1.0, kernel='rbf', class_weight='balanced',
                  probability=True, random_state=42)

base_estimators = [
    ('rf',  RandomForestClassifier(**rf_params)),
    ('et',  ExtraTreesClassifier(**et_params)),
    ('xgb', XGBClassifier(**xgb_params)),
    ('gb',  GradientBoostingClassifier(**gb_params)),
]

meta_lr = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced',
                              random_state=42)

stacker = StackingClassifier(
    estimators=base_estimators,
    final_estimator=meta_lr,
    cv=5,
    stack_method='predict_proba',
    n_jobs=-1
)

# ─── 4. Cross-validation with threshold optimization ─────────────────────────
def evaluate_with_threshold(model, X, y, n_splits=5, seed=42):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    all_acc, all_f1, all_auc, all_rec = [], [], [], []
    all_acc_thresh, all_f1_thresh = [], []
    
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        
        # Scale
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        # SMOTE on training fold
        sm = SMOTE(random_state=seed, k_neighbors=min(4, (y_tr == 1).sum() - 1))
        try:
            X_tr_res, y_tr_res = sm.fit_resample(X_tr_s, y_tr)
        except Exception:
            X_tr_res, y_tr_res = X_tr_s, y_tr
        
        # Feature selection
        sel = SelectKBest(f_classif, k=min(60, X_tr_res.shape[1]))
        X_tr_sel = sel.fit_transform(X_tr_res, y_tr_res)
        X_te_sel = sel.transform(X_te_s)
        
        # Fit model
        model.fit(X_tr_sel, y_tr_res)
        proba = model.predict_proba(X_te_sel)[:, 1]
        
        # Default threshold
        preds = (proba >= 0.5).astype(int)
        all_acc.append(accuracy_score(y_te, preds))
        all_f1.append(f1_score(y_te, preds, zero_division=0))
        all_auc.append(roc_auc_score(y_te, proba))
        all_rec.append((preds[y_te == 1] == 1).mean() if (y_te == 1).sum() else 0)
        
        # Optimal threshold (Youden's J on this fold)
        fpr, tpr, thresholds = roc_curve(y_te, proba)
        j_scores = tpr - fpr
        best_thresh = thresholds[np.argmax(j_scores)]
        preds_opt = (proba >= best_thresh).astype(int)
        all_acc_thresh.append(accuracy_score(y_te, preds_opt))
        all_f1_thresh.append(f1_score(y_te, preds_opt, zero_division=0))
    
    return {
        'acc_default':    np.mean(all_acc),
        'f1_default':     np.mean(all_f1),
        'auc':            np.mean(all_auc),
        'recall_pos':     np.mean(all_rec),
        'acc_opt_thresh': np.mean(all_acc_thresh),
        'f1_opt_thresh':  np.mean(all_f1_thresh),
    }


# ─── 5. Evaluate different models ────────────────────────────────────────────
models = {
    'Random Forest':       RandomForestClassifier(**rf_params),
    'Extra Trees':         ExtraTreesClassifier(**et_params),
    'XGBoost':             XGBClassifier(**xgb_params),
    'Stacking Ensemble':   stacker,
}

best_acc = 0
best_model = None
best_model_name = ''

print("\n" + "=" * 65)
print(f"{'Model':<22} {'Acc(0.5)':>9} {'F1(0.5)':>8} {'AUC':>7} {'Recall+':>8} {'AccOpt':>8}")
print("=" * 65)

for name, model in models.items():
    try:
        results = evaluate_with_threshold(model, X, y)
        print(f"{name:<22} {results['acc_default']:>9.4f} "
              f"{results['f1_default']:>8.4f} "
              f"{results['auc']:>7.4f} "
              f"{results['recall_pos']:>8.4f} "
              f"{results['acc_opt_thresh']:>8.4f}")
        if results['acc_default'] > best_acc:
            best_acc = results['acc_default']
            best_model = model
            best_model_name = name
    except Exception as e:
        print(f"{name:<22} ERROR: {e}")

print("=" * 65)
print(f"\nBest model (default threshold): {best_model_name}  Acc={best_acc:.4f}")

# ─── 6. Detailed report for the best model ───────────────────────────────────
print("\n--- Detailed 5-fold CV Report (Stacking Ensemble) ---")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_preds, all_true, all_proba = [], [], []

for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    sm = SMOTE(random_state=42, k_neighbors=min(4, (y_tr == 1).sum() - 1))
    try:
        X_tr_res, y_tr_res = sm.fit_resample(X_tr_s, y_tr)
    except Exception:
        X_tr_res, y_tr_res = X_tr_s, y_tr

    sel = SelectKBest(f_classif, k=min(60, X_tr_res.shape[1]))
    X_tr_sel = sel.fit_transform(X_tr_res, y_tr_res)
    X_te_sel = sel.transform(X_te_s)

    stacker_cv = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_lr,
        cv=5, stack_method='predict_proba', n_jobs=-1
    )
    stacker_cv.fit(X_tr_sel, y_tr_res)
    proba_fold = stacker_cv.predict_proba(X_te_sel)[:, 1]
    all_proba.extend(proba_fold)
    all_true.extend(y_te)
    all_preds.extend((proba_fold >= 0.5).astype(int))

all_true  = np.array(all_true)
all_preds = np.array(all_preds)
all_proba = np.array(all_proba)

print(classification_report(all_true, all_preds, target_names=['Not ClinSig', 'ClinSig']))
print(f"Overall Accuracy: {accuracy_score(all_true, all_preds):.4f}")
print(f"ROC-AUC:          {roc_auc_score(all_true, all_proba):.4f}")

# Optimal threshold on all held-out preds
fpr, tpr, thresholds = roc_curve(all_true, all_proba)
j = tpr - fpr
opt_thresh = thresholds[np.argmax(j)]
opt_preds  = (all_proba >= opt_thresh).astype(int)
print(f"\n--- With Optimal Threshold ({opt_thresh:.3f}) ---")
print(classification_report(all_true, opt_preds, target_names=['Not ClinSig', 'ClinSig']))
print(f"Optimal-Threshold Accuracy: {accuracy_score(all_true, opt_preds):.4f}")
