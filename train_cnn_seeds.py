import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import *
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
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

# Split exactly like cell 174
X_train, X_temp, y_train, y_temp = train_test_split(
    X_norm, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

# Compute class weights
classes = np.unique(y_train)
weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weights = {0: weights[0], 1: weights[1]}

for use_weights in [True, False]:
    print(f"\n--- Training CNN with class_weights={use_weights} ---")
    
    # Define model exactly like cell 175
    model = Sequential([
        Conv2D(32,(3,3),padding="same",activation="relu", input_shape=(64,64,3)),
        BatchNormalization(),
        MaxPooling2D(),

        Conv2D(64,(3,3),padding="same",activation="relu"),
        BatchNormalization(),
        MaxPooling2D(),

        Conv2D(128,(3,3),padding="same",activation="relu"),
        BatchNormalization(),
        MaxPooling2D(),

        Conv2D(256,(3,3),padding="same",activation="relu"),
        BatchNormalization(),

        GlobalAveragePooling2D(),

        Dense(256,activation="relu"),
        Dropout(0.5),

        Dense(64,activation="relu"),
        Dropout(0.3),

        Dense(1,activation="sigmoid")
    ])

    optimizer = Adam(learning_rate=3e-4)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early = EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)

    datagen = ImageDataGenerator(
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        vertical_flip=True
    )

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=16),
        validation_data=(X_val, y_val),
        epochs=80,
        class_weight=class_weights if use_weights else None,
        callbacks=[early, reduce_lr],
        verbose=0
    )

    # Evaluate on test set
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int)

    print("Test Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
