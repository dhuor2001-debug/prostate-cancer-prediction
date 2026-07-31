import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import *
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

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

print("Normalized X shape:", X_norm.shape)

# Let's perform 5-fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accs = []
for fold, (train_idx, val_idx) in enumerate(cv.split(X_norm, y)):
    X_train, X_val = X_norm[train_idx], X_norm[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    
    # Calculate class weights
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = {classes[0]: weights[0], classes[1]: weights[1]}
    
    # Define model
    model = Sequential([
        Conv2D(32, (3,3), padding="same", activation="relu", input_shape=(64,64,3)),
        BatchNormalization(),
        MaxPooling2D(),
        
        Conv2D(64, (3,3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(),
        
        Conv2D(128, (3,3), padding="same", activation="relu"),
        BatchNormalization(),
        MaxPooling2D(),
        
        GlobalAveragePooling2D(),
        Dense(128, activation="relu"),
        Dropout(0.4),
        Dense(1, activation="sigmoid")
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    
    # Train with data augmentation
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        vertical_flip=True
    )
    
    early = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)
    
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=16),
        validation_data=(X_val, y_val),
        epochs=40,
        class_weight=class_weights,
        callbacks=[early, reduce_lr],
        verbose=0
    )
    
    # Evaluate
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    accs.append(val_acc)
    print(f"Fold {fold+1} Accuracy: {val_acc:.4f}")

print(f"Mean CV Accuracy: {np.mean(accs):.4f}")
