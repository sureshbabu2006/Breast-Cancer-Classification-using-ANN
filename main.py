"""
Breast Cancer Classification Using Artificial Neural Network (ANN)

Dataset: Breast Cancer Wisconsin Diagnostic (Scikit-learn)
Target: 0 = Malignant, 1 = Benign

Install:
    pip install tensorflow numpy pandas matplotlib scikit-learn

Run:
    python breast_cancer_ann.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)

# Make results more reproducible
np.random.seed(42)
tf.random.set_seed(42)

# 1. LOAD DATASET
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
feature_names = cancer.feature_names
target_names = cancer.target_names

print("\n========== DATASET EXPLORATION ==========")
df = pd.DataFrame(X, columns=feature_names)
df["target"] = y
df["diagnosis"] = pd.Series(y).map(
    {0: "Malignant", 1: "Benign"}
).values

print("\nFirst five records:")
print(df.head())
print("\nDataset shape (rows, columns):")
print(df.shape)
print("\nNumber of input features:", len(feature_names))
print("\nTarget class counts:")
print(df["diagnosis"].value_counts())
print("\nTarget mapping:")
print("0 =", target_names[0], "(Malignant)")
print("1 =", target_names[1], "(Benign)")

# 2. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\n========== DATA SPLIT ==========")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

# 3. FEATURE SCALING
# Fit only on training data to prevent data leakage.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nFeature scaling completed using StandardScaler.")

# 4. BUILD ANN MODEL
# Architecture: 30 input features -> 16 -> 8 -> 1 output
model = tf.keras.Sequential([
    tf.keras.Input(shape=(X_train_scaled.shape[1],), name="input_layer"),
    tf.keras.layers.Dense(16, activation="relu", name="hidden_layer_1"),
    tf.keras.layers.Dense(8, activation="relu", name="hidden_layer_2"),
    tf.keras.layers.Dense(1, activation="sigmoid", name="output_layer"),
])

print("\n========== MODEL ARCHITECTURE ==========")
model.summary()

# 5. COMPILE MODEL
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# 6. TRAIN MODEL
print("\n========== MODEL TRAINING ==========")
history = model.fit(
    X_train_scaled,
    y_train,
    epochs=30,
    batch_size=16,
    validation_split=0.20,
    verbose=1,
)

# 7. EVALUATE MODEL
print("\n========== MODEL EVALUATION ==========")
test_loss, test_accuracy = model.evaluate(
    X_test_scaled,
    y_test,
    verbose=0,
)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# 8. MAKE PREDICTIONS
predicted_probabilities = model.predict(X_test_scaled, verbose=0)
y_pred = (predicted_probabilities >= 0.5).astype(int).ravel()

print("\nFirst 10 predictions:")
for actual, probability, predicted in zip(
    y_test[:10],
    predicted_probabilities[:10].ravel(),
    y_pred[:10],
):
    print(
        f"Actual: {target_names[actual]:10s} | "
        f"Probability of Benign: {probability:.4f} | "
        f"Predicted: {target_names[predicted]}"
    )

# 9. PERFORMANCE METRICS
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n========== PERFORMANCE METRICS ==========")
print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")

# Labels are explicitly ordered: Malignant (0), Benign (1).
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Malignant", "Benign"],
        zero_division=0,
    )
)

# 10. TRAINING AND VALIDATION ACCURACY GRAPH
plt.figure(figsize=(8, 5))
plt.plot(
    history.history["accuracy"],
    label="Training Accuracy",
    linewidth=2,
)
plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy",
    linewidth=2,
)
plt.title("ANN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("training_accuracy.png", dpi=300)
plt.show()

# 11. CONFUSION MATRIX GRAPH
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Malignant", "Benign"],
)
display.plot(cmap="Blues", values_format="d")
plt.title("Breast Cancer Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("\nProject completed successfully.")
print("Saved graphs: training_accuracy.png and confusion_matrix.png")
print("Note: This model is for educational purposes, not clinical diagnosis.")
