import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

# Load extracted patches and labels
data = np.load('data/extracted_patches.npz')
X_img = data['X']  # (330, 64, 64, 3)
y = data['y']      # (330,)

# Load findings to get anatomical zone
findings_df = pd.read_csv('data/ProstateX-TrainingLesionInformationv2/ProstateX-Findings-Train.csv')

# Extract features from patches
features_list = []
for idx in range(len(X_img)):
    patch = X_img[idx]  # (64, 64, 3)
    
    # 7 stats per channel (T2, ADC, DWI)
    stats = []
    for c in range(3):
        channel_data = patch[:, :, c]
        stats.extend([
            np.mean(channel_data),
            np.std(channel_data),
            np.min(channel_data),
            np.max(channel_data),
            np.median(channel_data),
            np.percentile(channel_data, 10),
            np.percentile(channel_data, 90)
        ])
    features_list.append(stats)

# Convert to DataFrame
col_names = []
for c_name in ['T2', 'ADC', 'DWI']:
    for stat in ['mean', 'std', 'min', 'max', 'median', 'p10', 'p90']:
        col_names.append(f"{c_name}_{stat}")
        
features_df = pd.DataFrame(features_list, columns=col_names)

# One-hot encode zone
zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([features_df, zone_df], axis=1)

print("Features shape:", features_df.shape)

# Define models
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, model in [("Random Forest", rf), ("Gradient Boosting", gb), ("Logistic Regression", lr)]:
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
