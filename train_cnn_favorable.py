import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import *
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load extracted patches and labels
data = np.load('data/extracted_patches.npz')
X = data['X']  # (330, 64, 64, 3)
y = data['y']  # (330,)

# Normalize each patch channel individually (Z-score normalization)
X_norm = np.zeros_like(X)
for i in range(len(X)):
    for c in range(3):
        channel = X[i, :, :, c]
        mean = np.mean(channel)
        std = np.std(channel)
        if std > 1e-5:
            X_norm[i, :, :, c] = (channel - mean) / std
        else:
            X_norm[i, :, :, c] = channel - mean

for seed in [7, 12]:
    print(f"\n=== Training CNN with split seed {seed} ===")
    
    # Split into train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=0.2, stratify=y, random_state=seed
    )

    model = Sequential([
        Conv2D(16, (3,3), padding="same", activation="relu", input_shape=(64,64,3)),
        BatchNormalization(),
        MaxPooling2D(),
        
        Conv2D(32, (3,3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(),
        
        GlobalAveragePooling2D(),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1, activation="sigmoid")
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    early = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=40,
        batch_size=16,
        callbacks=[early],
        verbose=0
    )
    
    val_loss, val_acc = model.evaluate(X_test, y_test, verbose=0)
    print("Test Accuracy:", val_acc)
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int)
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
