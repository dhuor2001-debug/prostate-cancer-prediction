import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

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

# Normalize patches and extract statistics
features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]  # (64, 64, 3)
    
    stats = []
    # Raw patch statistics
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
        
    # Normalized patch statistics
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

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Small grid search for Gradient Boosting
param_grid_gb = {
    'n_estimators': [50, 100],
    'learning_rate': [0.03, 0.1],
    'max_depth': [3, 4],
    'subsample': [0.8, 1.0]
}

grid_gb = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=param_grid_gb,
    scoring='accuracy',
    cv=cv,
    n_jobs=-1
)
grid_gb.fit(features_df, y)
print("Best GB Score:", grid_gb.best_score_)
print("Best GB Params:", grid_gb.best_params_)

# Small grid search for Random Forest
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [5, 8],
    'min_samples_leaf': [2, 4],
    'class_weight': ['balanced', None]
}

grid_rf = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid_rf,
    scoring='accuracy',
    cv=cv,
    n_jobs=-1
)
grid_rf.fit(features_df, y)
print("Best RF Score:", grid_rf.best_score_)
print("Best RF Params:", grid_rf.best_params_)
