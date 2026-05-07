import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import shap

# ---------- LOAD DATA ----------
csv_path = "rc4_data.csv"
df = pd.read_csv(csv_path)

feature_cols = [c for c in df.columns if c != "target_byte"]
X = df[feature_cols].values
y = df["target_byte"].values

num_classes = len(np.unique(y))
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Num classes:", num_classes)

# ---------- TRAIN–TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------- SCALE + ONE-HOT ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_test_cat  = to_categorical(y_test, num_classes=num_classes)

# ---------- BUILD & TRAIN MODEL ----------
input_dim = X_train_scaled.shape[1]

model = Sequential([
    Dense(128, activation="relu", input_shape=(input_dim,)),
    Dense(64, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train_scaled,
    y_train_cat,
    validation_split=0.1,
    epochs=10,
    batch_size=256,
    verbose=1
)

test_loss, test_acc = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")

# ---------- SHAP EXPLANATION (SIMPLIFIED) ----------

background_size = min(30, X_train_scaled.shape[0])
bg_idx = np.random.choice(X_train_scaled.shape[0], background_size, replace=False)
background = X_train_scaled[bg_idx]

num_explain = 50
X_explain = X_test_scaled[:num_explain]
y_explain = y_test[:num_explain]

explainer = shap.KernelExplainer(model.predict, background)

print("Computing SHAP values...")
shap_values = explainer.shap_values(X_explain, nsamples=30)
print("Done computing SHAP values.")

# shap_values is a list: one array per class (num_classes)
# We compute global importance as mean(|SHAP|) over:
#  - all classes
#  - all explained samples

# Convert list of arrays -> 3D array: (num_classes, num_explain, num_features)
shap_array = np.array(shap_values)  # shape: (C, N, F)

# Take absolute values
shap_abs = np.abs(shap_array)

# Average over classes and samples -> importance per feature
# Axis 0 = classes, axis 1 = samples
global_importance = shap_abs.mean(axis=(0, 1))  # shape: (num_features,)

# Print importance per key byte
print("\nApproximate global SHAP importance per key byte:")
for name, score in zip(feature_cols, global_importance):
    print(f"{name}: {score:.6f}")