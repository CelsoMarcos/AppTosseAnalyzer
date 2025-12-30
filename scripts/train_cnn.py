import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, utils

DATA_ROOT = Path("data_npy/real")
CLASSES = ["normal", "bronquite", "pneumonia"]

def load_data():
    X = []
    y = []
    for idx, cls in enumerate(CLASSES):
        cls_dir = DATA_ROOT / cls
        for npy_file in cls_dir.glob("*.npy"):
            spec = np.load(npy_file)          # (freq, tempo)
            spec = np.expand_dims(spec, -1)   # (freq, tempo, 1)
            X.append(spec)
            y.append(idx)
    X = np.stack(X)
    y = utils.to_categorical(y, num_classes=len(CLASSES))
    return X, y

def build_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

if __name__ == "__main__":
    print("📦 Carregando dados...")
    X, y = load_data()
    print("Shape X:", X.shape, "Shape y:", y.shape)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🏗️ Construindo modelo...")
    model = build_model(input_shape=X.shape[1:], num_classes=len(CLASSES))

    print("🎯 Treinando modelo...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=8,
        verbose=1,
    )

    model.save("model/cnn_synthetic.h5")
    print("💾 Modelo salvo em model/cnn_synthetic.h5")
