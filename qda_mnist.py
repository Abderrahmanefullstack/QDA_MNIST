import os
import numpy as np
import matplotlib

# Avoid Tkinter issue
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =========================================================
# Create images folder
# =========================================================

os.makedirs("images", exist_ok=True)


# =========================================================
# 1. Load MNIST Dataset
# =========================================================

print("Loading MNIST dataset...")

mnist = fetch_openml("mnist_784", version=1)

X = mnist.data
y = mnist.target.astype(int)

print("Dataset loaded successfully.")

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))


# =========================================================
# 2. Display Sample Digits
# =========================================================

plt.figure(figsize=(12, 6))

for i in range(10):
    plt.subplot(2, 5, i + 1)

    image = X.iloc[i].values.reshape(28, 28)

    plt.imshow(image, cmap="gray")

    plt.title(f"Label: {y.iloc[i]}")

    plt.axis("off")

plt.suptitle("Sample Digits from MNIST Dataset")

plt.tight_layout()

plt.savefig("images/sample_digits.png")

plt.close()


# =========================================================
# 3. Split Dataset
# =========================================================

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# =========================================================
# 4. Standardize Data
# =========================================================

print("Standardizing data...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# =========================================================
# 5. Train QDA Model
# =========================================================

print("Training QDA model...")

qda = QuadraticDiscriminantAnalysis(reg_param=0.1)

qda.fit(X_train_scaled, y_train)

print("Model trained successfully.")


# =========================================================
# 6. Predictions
# =========================================================

print("Making predictions...")

y_pred = qda.predict(X_test_scaled)


# =========================================================
# 7. Evaluate Model
# =========================================================

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("QDA Accuracy:", accuracy)
print("==============================")

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))


# =========================================================
# 8. Confusion Matrix
# =========================================================

print("Generating confusion matrix...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))

sns.heatmap(cm, annot=False, cmap="Blues")

plt.title("Confusion Matrix - QDA on MNIST")

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.tight_layout()

plt.savefig("images/confusion_matrix.png")

plt.close()


# =========================================================
# 9. Accuracy Plot
# =========================================================

plt.figure(figsize=(6, 5))

plt.bar(["QDA"], [accuracy])

plt.ylim(0, 1)

plt.ylabel("Accuracy")

plt.title("QDA Accuracy on MNIST")

plt.tight_layout()

plt.savefig("images/accuracy_plot.png")

plt.close()


# =========================================================
# 10. End Message
# =========================================================

print("\nImages saved in 'images' folder.")

print("Project completed successfully.")
