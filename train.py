import csv
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

DATA_PATH = "data/landmarks.csv"
MODEL_PATH = "models/model.pkl"
LABELS_PATH = "models/labels.pkl"


def load_data():
    X, y = [], []
    with open(DATA_PATH, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            y.append(row[0])
            X.append([float(v) for v in row[1:]])
    return np.array(X), np.array(y)


def mirror_augment(X, y):
    """
    Flip x coordinates (every 3rd value starting at index 0) to simulate
    the opposite hand. Doubles the dataset without any extra data collection.
    """
    X_mirror = X.copy()
    X_mirror[:, 0::3] *= -1
    return np.concatenate([X, X_mirror]), np.concatenate([y, y])


print("Loading data...")
X, y = load_data()
print(f"  {len(X)} real samples across {len(sorted(set(y)))} classes")

X, y = mirror_augment(X, y)
labels = sorted(set(y))
print(f"  {len(X)} samples after mirror augmentation")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train)}   Test: {len(X_test)}\n")

print("Training Random Forest...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = (y_pred == y_test).mean()
print(f"Test accuracy: {accuracy * 100:.1f}%\n")

print("Per-letter breakdown:")
print(classification_report(y_test, y_pred, target_names=labels))

print("Confusion matrix (rows = actual, cols = predicted):")
cm = confusion_matrix(y_test, y_pred, labels=labels)
header = "     " + "  ".join(f"{l:>2}" for l in labels)
print(header)
for i, label in enumerate(labels):
    row = f"  {label}  " + "  ".join(f"{cm[i,j]:>2}" for j in range(len(labels)))
    print(row)

os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(labels, LABELS_PATH)
print(f"\nModel saved to {MODEL_PATH}")
print(f"Labels saved to {LABELS_PATH}")