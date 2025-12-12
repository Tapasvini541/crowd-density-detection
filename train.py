import os
import cv2
import numpy as np
from pathlib import Path
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import joblib


base_path = Path(r"Jhu crowd")

# ---------------------------
# Feature extraction (grayscale + resize)
# ---------------------------
def extract_features(img_path, size=(128,128)):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)  # grayscale
    img = cv2.resize(img, size)
    return img.flatten() / 255.0  # normalize

# ---------------------------
# Load dataset
# ---------------------------
def load_data(split="train"):
    img_path = base_path / split / "images"
    label_path = base_path / split / "labels"

    X, y = [], []

    img_files = [f for f in os.listdir(img_path) if f.endswith(".jpg")]
    for img_file in img_files:
        label_file = label_path / img_file.replace(".jpg", ".txt")
        with open(label_file, "r") as f:
            count = sum(1 for line in f if line.strip())
        if count == 0:
            continue
        feat = extract_features(img_path / img_file)
        X.append(feat)
        y.append(count)

    return np.array(X), np.array(y)

# ---------------------------
# Load datasets
# ---------------------------
print("Loading training data...")
X_train, y_train = load_data("train")
print(f"Training samples: {X_train.shape[0]}")

print("Loading validation data...")
X_val, y_val = load_data("valid")
print(f"Validation samples: {X_val.shape[0]}")

# ---------------------------
# Normalize features
# ---------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# ---------------------------
# Train MLP Regressor
# ---------------------------
print("Training MLP Regressor...")
mlp = MLPRegressor(
    hidden_layer_sizes=(512, 256, 128),
    activation='relu',
    solver='adam',
    learning_rate_init=0.009,
    max_iter=100,
    random_state=42,
    verbose=True
)

mlp.fit(X_train, y_train)

# ---------------------------
# Evaluate
# ---------------------------
y_pred = mlp.predict(X_val)
mae = mean_absolute_error(y_val, y_pred)
rmse = np.sqrt(mean_squared_error(y_val, y_pred))
print(f"MLP Validation MAE: {mae:.2f}, RMSE: {rmse:.2f}")

# ---------------------------
# Save model + scaler
# ---------------------------
joblib.dump(mlp, "mlp_model.pkl")
joblib.dump(scaler, "mlp_scaler.pkl")
print("MLP model and scaler saved.")