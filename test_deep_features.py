import numpy as np
import pandas as pd
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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

# Preprocess images for MobileNetV2
# MobileNetV2 expects values in [-1, 1], which preprocess_input handles if inputs are in [0, 255].
# Our images have arbitrary range, so let's scale each channel of each patch to [0, 255] first.
X_scaled = np.zeros_like(X_img)
for i in range(len(X_img)):
    for c in range(3):
        channel = X_img[i, :, :, c]
        c_min = channel.min()
        c_max = channel.max()
        if c_max > c_min + 1e-5:
            X_scaled[i, :, :, c] = ((channel - c_min) / (c_max - c_min)) * 255.0
        else:
            X_scaled[i, :, :, c] = 0.0

X_preprocessed = preprocess_input(X_scaled)

print("Extracting deep features using pre-trained MobileNetV2...")
base_model = MobileNetV2(input_shape=(64, 64, 3), include_top=False, pooling='avg', weights='imagenet')
deep_features = base_model.predict(X_preprocessed)
print("Deep features shape:", deep_features.shape) # (330, 1280)

# Reduce dimensions using PCA
pca = PCA(n_components=25, random_state=42)
deep_features_reduced = pca.fit_transform(deep_features)
print("Reduced features shape:", deep_features_reduced.shape)

# Create feature DataFrame
features_df = pd.DataFrame(deep_features_reduced, columns=[f"deep_pca_{i}" for i in range(25)])

# Add zone and coordinates
zone_df = pd.get_dummies(findings_df['zone'], prefix='zone', drop_first=False)
features_df = pd.concat([features_df, zone_df], axis=1)
features_df['x_coord'] = findings_df['x_coord']
features_df['y_coord'] = findings_df['y_coord']
features_df['z_coord'] = findings_df['z_coord']

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, clf in [
    ("Random Forest", RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)),
    ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)),
    ("XGBoost", XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42))
]:
    # Pipeline with SMOTE
    pipeline = make_pipeline(StandardScaler(), SMOTE(random_state=42), clf)
    
    scores = cross_validate(
        pipeline, features_df, y, cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    )
    print(f"=== {model_name} (with Deep Features & SMOTE) ===")
    print("  Accuracy:  ", np.mean(scores['test_accuracy']))
    print("  Precision: ", np.mean(scores['test_precision']))
    print("  Recall:    ", np.mean(scores['test_recall']))
    print("  F1:        ", np.mean(scores['test_f1']))
    print("  ROC-AUC:   ", np.mean(scores['test_roc_auc']))
    print("-" * 30)
