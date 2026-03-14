import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from skimage.feature import hog

print("=== BASELINE: HOG + SVM V2 ===")

# -----------------------------
# 1. Paths
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_dir = os.path.join(project_root, "data", "raw")
results_dir = os.path.join(project_root, "results")
os.makedirs(results_dir, exist_ok=True)

good_dir = os.path.join(data_dir, "good")
bad_dir = os.path.join(data_dir, "bad")

# -----------------------------
# 2. Load images + labels
# -----------------------------
X = []
y = []

def load_folder(folder, label):
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        img = cv2.imread(path)
        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, (128, 128))

        features = hog(
            img,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )

        X.append(features)
        y.append(label)

load_folder(bad_dir, 0)
load_folder(good_dir, 1)

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))
print("Feature vector shape:", X.shape)

# -----------------------------
# 3. Train/val/test split
# -----------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("Train size:", len(X_train))
print("Val size:", len(X_val))
print("Test size:", len(X_test))

# -----------------------------
# 4. Train SVM
# -----------------------------
model = SVC(kernel="linear", random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 5. Validation results
# -----------------------------
y_val_pred = model.predict(X_val)
val_acc = accuracy_score(y_val, y_val_pred)
val_cm = confusion_matrix(y_val, y_val_pred)

print("\nValidation Accuracy:", val_acc)
print("Validation Confusion Matrix:")
print(val_cm)

# -----------------------------
# 6. Test results
# -----------------------------
y_test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)
test_cm = confusion_matrix(y_test, y_test_pred)

print("\nTest Accuracy:", test_acc)
print("Test Confusion Matrix:")
print(test_cm)

print("\nClassification Report:")
print(classification_report(y_test, y_test_pred, target_names=["bad", "good"]))

# -----------------------------
# 7. Plot confusion matrix
# -----------------------------
labels = ["Bad Ramp", "Good Ramp"]

plt.figure(figsize=(5, 4))
plt.imshow(test_cm, interpolation="nearest", cmap="Blues")
plt.title("Baseline Model Confusion Matrix (HOG + SVM)")
plt.colorbar()

tick_marks = np.arange(len(labels))
plt.xticks(tick_marks, labels)
plt.yticks(tick_marks, labels)

for i in range(test_cm.shape[0]):
    for j in range(test_cm.shape[1]):
        plt.text(j, i, str(test_cm[i, j]), ha="center", va="center", color="black")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
cm_path = os.path.join(results_dir, "baseline_confusion_matrix_v2.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()

# -----------------------------
# 8. Plot val vs test accuracy
# -----------------------------
plt.figure(figsize=(5, 4))
plt.bar(["Validation", "Test"], [val_acc, test_acc])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Baseline Model Accuracy (HOG + SVM)")
for i, v in enumerate([val_acc, test_acc]):
    plt.text(i, v + 0.02, f"{v:.3f}", ha="center")
acc_path = os.path.join(results_dir, "baseline_accuracy_bar_v2.png")
plt.tight_layout()
plt.savefig(acc_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nSaved confusion matrix to:", cm_path)
print("Saved accuracy bar chart to:", acc_path)