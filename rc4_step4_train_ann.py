import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# ---------- STEP 4: LOAD CSV ----------

csv_path = "rc4_data.csv"   # generated in step 3
df = pd.read_csv(csv_path)

# Features = k0..k15, target = target_byte
feature_cols = [c for c in df.columns if c != "target_byte"]
X = df[feature_cols].values
y = df["target_byte"].values

num_classes = len(np.unique(y))
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Num classes:", num_classes)

# ---------- TRAIN–TEST SPLIT (80/20) ----------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", X_train.shape[0])
print("Test size :", X_test.shape[0])

# ---------- SCALING + ONE-HOT ENCODING ----------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_test_cat = to_categorical(y_test, num_classes=num_classes)

print("X_train_scaled shape:", X_train_scaled.shape)
print("y_train_cat shape   :", y_train_cat.shape)

# ---------- BUILD ANN MODEL ----------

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

model.summary()

# ---------- TRAIN MODEL ----------

history = model.fit(
    X_train_scaled,
    y_train_cat,
    validation_split=0.1,   # 10% of train as validation
    epochs=20,
    batch_size=256,
    verbose=1
)

# ---------- EVALUATE ON TEST SET ----------

test_loss, test_acc = model.evaluate(X_test_scaled, y_test_cat, verbose=0)
print(f"\nTest loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")