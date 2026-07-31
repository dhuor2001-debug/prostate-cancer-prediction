import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from xgboost import XGBClassifier

# Load extracted patches and labels
data = np.load('data/extracted_patches.npz')
X_img = data['X']  # (330, 64, 64, 3)
y = data['y']      # (330,)

# Load findings
findings_df = pd.read_csv('data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv')

# Extract coordinates from pos
coords = findings_df['pos'].str.split(expand=True).astype(float)
findings_df['x_coord'] = coords[0]
findings_df['y_coord'] = coords[1]
findings_df['z_coord'] = coords[2]

features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]  # (64, 64, 3)
    
    t2_patch = patch[:, :, 0]
    adc_patch = patch[:, :, 1]
    dwi_patch = patch[:, :, 2]
    
    t2_mean = np.mean(t2_patch)
    t2_std = np.std(t2_patch)
    t2_norm = (t2_patch - t2_mean) / (t2_std + 1e-5)
    
    adc_min = np.min(adc_patch)
    adc_mean = np.mean(adc_patch)
    adc_p10 = np.percentile(adc_patch, 10)
    
    dwi_max = np.max(dwi_patch)
    dwi_mean = np.mean(dwi_patch)
    dwi_p90 = np.percentile(dwi_patch, 90)
    
    stats = [
        np.min(t2_norm), np.mean(t2_norm), np.max(t2_norm), np.percentile(t2_norm, 10), np.percentile(t2_norm, 90),
        adc_min, adc_mean, adc_p10, np.max(adc_patch), np.std(adc_patch),
        dwi_max, dwi_mean, dwi_p90, np.min(dwi_patch), np.std(dwi_patch)
    ]
    features_list.append(stats)

col_names = [
    'T2_norm_min', 'T2_norm_mean', 'T2_norm_max', 'T2_norm_p10', 'T2_norm_p90',
    'ADC_raw_min', 'ADC_raw_mean', 'ADC_raw_p10', 'ADC_raw_max', 'ADC_raw_std',
    'DWI_raw_max', 'DWI_raw_mean', 'DWI_raw_p90', 'DWI_raw_min', 'DWI_raw_std'
]
features_df = pd.DataFrame(features_list, columns=col_names)

zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([features_df, zone_df], axis=1)

features_df['x_coord'] = findings_df['x_coord']
features_df['y_coord'] = findings_df['y_coord']
features_df['z_coord'] = findings_df['z_coord']

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, clf in [
    ("Random Forest", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)),
    ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)),
    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
    ("SVC", SVC(C=1.0, probability=True, random_state=42)),
    ("XGBoost", XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42))
]:
    # Pipeline with SMOTE
    pipeline = make_pipeline(StandardScaler(), SMOTE(random_state=42), clf)
    
    scores = cross_validate(
        pipeline, features_df, y, cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    )
    print(f"=== {model_name} (with SMOTE) ===")
    print("  Accuracy:  ", np.mean(scores['test_accuracy']))
    print("  Precision: ", np.mean(scores['test_precision']))
    print("  Recall:    ", np.mean(scores['test_recall']))
    print("  F1:        ", np.mean(scores['test_f1']))
    print("  ROC-AUC:   ", np.mean(scores['test_roc_auc']))
    print("-" * 30)
