import os
import copy
import json
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from torchvision import datasets, transforms, models
from torch.utils.data import random_split, DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)

print("=== TRAIN RESNET V3 ===")

# -----------------------------
# 1. Paths
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

data_dir = os.path.join(project_root, "data", "raw")
models_dir = os.path.join(project_root, "models")
results_dir = os.path.join(project_root, "results")

os.makedirs(models_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

print("Project root:", project_root)
print("Data dir:", data_dir)
print("Models dir:", models_dir)
print("Results dir:", results_dir)

# -----------------------------
# 2. Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# -----------------------------
# 3. Reproducibility
# -----------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# -----------------------------
# 4. Transforms
# -----------------------------
# Different image sizes are OK because Resize standardizes them.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# 5. Dataset
# -----------------------------
# Use ImageFolder first to get file list / class mapping
base_dataset = datasets.ImageFolder(root=data_dir)

print("Classes:", base_dataset.classes)
print("Class mapping:", base_dataset.class_to_idx)
print("Total images found:", len(base_dataset))

total_size = len(base_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

generator = torch.Generator().manual_seed(SEED)

train_indices, val_indices, test_indices = random_split(
    range(total_size),
    [train_size, val_size, test_size],
    generator=generator
)

train_indices = train_indices.indices
val_indices = val_indices.indices
test_indices = test_indices.indices

# Build datasets with different transforms
full_train_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)
full_eval_dataset = datasets.ImageFolder(root=data_dir, transform=eval_transform)

train_dataset = torch.utils.data.Subset(full_train_dataset, train_indices)
val_dataset = torch.utils.data.Subset(full_eval_dataset, val_indices)
test_dataset = torch.utils.data.Subset(full_eval_dataset, test_indices)

print("Train size:", len(train_dataset))
print("Val size:", len(val_dataset))
print("Test size:", len(test_dataset))

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# -----------------------------
# 6. Load pretrained ResNet18
# -----------------------------
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Freeze backbone
for param in model.parameters():
    param.requires_grad = False

# Replace final layer for binary classification
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

model = model.to(device)

# -----------------------------
# 7. Loss / optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# -----------------------------
# 8. Training loop
# -----------------------------
num_epochs = 10
best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

train_history = []
val_history = []

for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")

    # ---- TRAIN ----
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_train = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        _, preds = torch.max(outputs, 1)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_train += labels.size(0)

    epoch_train_loss = running_loss / total_train
    epoch_train_acc = running_corrects / total_train

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0.0
    val_corrects = 0
    total_val = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)

            val_loss += loss.item() * images.size(0)
            val_corrects += torch.sum(preds == labels).item()
            total_val += labels.size(0)

    epoch_val_loss = val_loss / total_val
    epoch_val_acc = val_corrects / total_val

    train_history.append((epoch_train_loss, epoch_train_acc))
    val_history.append((epoch_val_loss, epoch_val_acc))

    print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
    print(f"Val   Loss: {epoch_val_loss:.4f} | Val   Acc: {epoch_val_acc:.4f}")

    if epoch_val_acc > best_val_acc:
        best_val_acc = epoch_val_acc
        best_model_wts = copy.deepcopy(model.state_dict())

# -----------------------------
# 9. Save best model
# -----------------------------
model.load_state_dict(best_model_wts)
save_path = os.path.join(models_dir, "resnet18_v3_best.pth")
torch.save(model.state_dict(), save_path)

print("\nBest validation accuracy:", best_val_acc)
print("Model saved to:", save_path)

# -----------------------------
# 10. Final test evaluation
# -----------------------------
model.eval()
all_test_labels = []
all_test_preds = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_test_labels.extend(labels.cpu().numpy().tolist())
        all_test_preds.extend(preds.cpu().numpy().tolist())

test_acc = accuracy_score(all_test_labels, all_test_preds)
precision, recall, f1, _ = precision_recall_fscore_support(
    all_test_labels,
    all_test_preds,
    average="binary",
    pos_label=1
)

print("\n=== FINAL TEST METRICS ===")
print("Test Accuracy:", test_acc)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

cm = confusion_matrix(all_test_labels, all_test_preds)
print("\nConfusion Matrix:")
print(cm)

report = classification_report(
    all_test_labels,
    all_test_preds,
    target_names=["bad", "good"]
)
print("\nClassification Report:")
print(report)

# -----------------------------
# 11. Save metrics to text file
# -----------------------------
metrics_txt_path = os.path.join(results_dir, "resnet_v3_metrics.txt")
with open(metrics_txt_path, "w", encoding="utf-8") as f:
    f.write("=== TRAIN RESNET V3 METRICS ===\n")
    f.write(f"Total images: {total_size}\n")
    f.write(f"Train size: {len(train_dataset)}\n")
    f.write(f"Val size: {len(val_dataset)}\n")
    f.write(f"Test size: {len(test_dataset)}\n\n")

    f.write(f"Best validation accuracy: {best_val_acc:.4f}\n")
    f.write(f"Test accuracy: {test_acc:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 score: {f1:.4f}\n\n")

    f.write("Confusion Matrix:\n")
    f.write(np.array2string(cm))
    f.write("\n\nClassification Report:\n")
    f.write(report)

print("Metrics text saved to:", metrics_txt_path)

# -----------------------------
# 12. Save metrics JSON
# -----------------------------
metrics_json_path = os.path.join(results_dir, "resnet_v3_metrics.json")
metrics_data = {
    "total_images": total_size,
    "train_size": len(train_dataset),
    "val_size": len(val_dataset),
    "test_size": len(test_dataset),
    "best_validation_accuracy": float(best_val_acc),
    "test_accuracy": float(test_acc),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "confusion_matrix": cm.tolist(),
}
with open(metrics_json_path, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4)

print("Metrics json saved to:", metrics_json_path)

# -----------------------------
# 13. Plot accuracy / loss curves
# -----------------------------
epochs = range(1, len(train_history) + 1)

train_losses = [x[0] for x in train_history]
train_accs = [x[1] for x in train_history]
val_losses = [x[0] for x in val_history]
val_accs = [x[1] for x in val_history]

plt.figure(figsize=(7, 5))
plt.plot(epochs, train_accs, marker="o", label="Train Accuracy")
plt.plot(epochs, val_accs, marker="o", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet18 V3 Training Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
acc_plot_path = os.path.join(results_dir, "resnet_v3_accuracy_curve.png")
plt.savefig(acc_plot_path, dpi=300, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 5))
plt.plot(epochs, train_losses, marker="o", label="Train Loss")
plt.plot(epochs, val_losses, marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 V3 Training Loss")
plt.legend()
plt.grid(True, alpha=0.3)
loss_plot_path = os.path.join(results_dir, "resnet_v3_loss_curve.png")
plt.savefig(loss_plot_path, dpi=300, bbox_inches="tight")
plt.close()

print("Accuracy plot saved to:", acc_plot_path)
print("Loss plot saved to:", loss_plot_path)

# -----------------------------
# 14. Plot confusion matrix
# -----------------------------
labels = ["Bad Ramp", "Good Ramp"]

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)
plt.title("ResNet18 V3 Test Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

cm_plot_path = os.path.join(results_dir, "resnet_v3_confusion_matrix.png")
plt.savefig(cm_plot_path, dpi=300, bbox_inches="tight")
plt.close()

print("Confusion matrix plot saved to:", cm_plot_path)

# -----------------------------
# 15. Simple comparison reminder
# -----------------------------
print("\n=== COMPARISON NOTE ===")
print("Old progress-report run (V2, 101 images):")
print("  Best Val Acc ~ 0.8667")
print("  Test Acc     ~ 0.8750")
print("New V3 run uses the expanded 206-image dataset.")
print("Compare V3 metrics against the old V2 metrics manually in your report.")