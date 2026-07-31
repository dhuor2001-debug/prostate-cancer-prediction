import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline

# Load extracted patches and labels
data = np.load('data/extracted_patches.npz')
X_img = data['X']  # (330, 64, 64, 3)
y = data['y']      # (330,)

# Load findings to get anatomical zone and coordinates
findings_df = pd.read_csv('data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv')

# Extract coordinates from pos
coords = findings_df['pos'].str.split(expand=True).astype(float)
findings_df['x_coord'] = coords[0]
findings_df['y_coord'] = coords[1]
findings_df['z_coord'] = coords[2]

# Normalize patches and extract statistics
features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]  # (64, 64, 3)
    
    stats = []
    # 1. Raw patch statistics
    for c in range(3):
        channel_data = patch[:, :, c]
        stats.extend([
            np.mean(channel_data),
            np.std(channel_data),
            np.min(channel_data),
            np.max(channel_data),
            np.median(channel_data),
            np.percentile(channel_data, 5),
            np.percentile(channel_data, 10),
            np.percentile(channel_data, 25),
            np.percentile(channel_data, 75),
            np.percentile(channel_data, 90),
            np.percentile(channel_data, 95)
        ])
        
    # 2. Normalized patch statistics
    for c in range(3):
        channel_data = patch[:, :, c]
        mean = np.mean(channel_data)
        std = np.std(channel_data)
        if std > 1e-5:
            norm_channel = (channel_data - mean) / std
        else:
            norm_channel = channel_data - mean
        stats.extend([
            np.min(norm_channel),
            np.max(norm_channel),
            np.median(norm_channel),
            np.percentile(norm_channel, 5),
            np.percentile(norm_channel, 10),
            np.percentile(norm_channel, 25),
            np.percentile(norm_channel, 75),
            np.percentile(norm_channel, 90),
            np.percentile(norm_channel, 95)
        ])
    features_list.append(stats)

# Convert to DataFrame
col_names = []
for ptype in ['raw', 'norm']:
    for c_name in ['T2', 'ADC', 'DWI']:
        for stat in ['mean/min' if ptype=='norm' else 'mean', 'std/max' if ptype=='norm' else 'std', 'min/med' if ptype=='norm' else 'min', 'max', 'median', 'p5', 'p10', 'p25', 'p75', 'p90', 'p95']:
            col_names.append(f"{ptype}_{c_name}_{stat}")
col_names = col_names[:len(features_list[0])]

features_df = pd.DataFrame(features_list, columns=col_names)

# One-hot encode zone
zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([features_df, zone_df], axis=1)

# Add coordinates
features_df['x_coord'] = findings_df['x_coord']
features_df['y_coord'] = findings_df['y_coord']
features_df['z_coord'] = findings_df['z_coord']

print("Features shape:", features_df.shape)

# Define models
rf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42, class_weight='balanced')
et = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42, class_weight='balanced')
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
svc = make_pipeline(StandardScaler(), SVC(class_weight='balanced', C=0.5, probability=True, random_state=42))

# Ensemble
ensemble = VotingClassifier(
    estimators=[
        ('rf', rf),
        ('et', et),
        ('gb', gb),
        ('svc', svc)
    ],
    voting='soft'
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, model in [("Random Forest", rf), ("Extra Trees", et), ("Gradient Boosting", gb), ("SVC", svc), ("Ensemble", ensemble)]:
    scores = cross_validate(
        model, features_df, y, cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    )
    print(f"=== {model_name} ===")
    print("  Accuracy:  ", np.mean(scores['test_accuracy']))
    print("  Precision: ", np.mean(scores['test_precision']))
    print("  Recall:    ", np.mean(scores['test_recall']))
    print("  F1:        ", np.mean(scores['test_f1']))
    print("  ROC-AUC:   ", np.mean(scores['test_roc_auc']))
    print("-" * 30)
