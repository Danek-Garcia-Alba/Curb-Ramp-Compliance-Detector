import os
import copy
import json
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)

# =========================================================
# 0. SETTINGS
# =========================================================
SEED = 42
BATCH_SIZE = 8
NUM_EPOCHS = 10
LEARNING_RATE = 0.001

# Old V2 reference results (101-image run)
OLD_V2_TOTAL_IMAGES = 101
OLD_V2_BEST_VAL_ACC = 0.8666666666666667
OLD_V2_TEST_ACC = 0.875

# =========================================================
# 1. REPRODUCIBILITY
# =========================================================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =========================================================
# 2. PATHS
# =========================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

data_dir = os.path.join(project_root, "data", "raw")
models_dir = os.path.join(project_root, "models")
results_dir = os.path.join(project_root, "results")

os.makedirs(models_dir, exist_ok=True)
os.makedirs(results_dir, exist_ok=True)

print("=== TRAIN RESNET V4 ===")
print("Project root:", project_root)
print("Data dir:", data_dir)
print("Models dir:", models_dir)
print("Results dir:", results_dir)

# =========================================================
# 3. DEVICE
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# =========================================================
# 4. TRANSFORMS
# Different original image sizes are OK.
# Resize() standardizes them for the network.
# =========================================================
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

# =========================================================
# 5. LOAD BASE DATASET
# =========================================================
base_dataset = datasets.ImageFolder(root=data_dir)

print("Classes:", base_dataset.classes)
print("Class mapping:", base_dataset.class_to_idx)

samples = base_dataset.samples
targets = [label for _, label in samples]
indices = np.arange(len(samples))

total_size = len(samples)
print("Total images found:", total_size)

# =========================================================
# 6. STRATIFIED SPLIT
# This keeps good/bad proportions balanced across splits.
# =========================================================
train_idx, temp_idx, y_train, y_temp = train_test_split(
    indices,
    targets,
    test_size=0.30,
    random_state=SEED,
    stratify=targets
)

val_idx, test_idx, y_val, y_test = train_test_split(
    temp_idx,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Train size:", len(train_idx))
print("Val size:", len(val_idx))
print("Test size:", len(test_idx))

# =========================================================
# 7. DATASET OBJECTS WITH DIFFERENT TRANSFORMS
# =========================================================
train_full = datasets.ImageFolder(root=data_dir, transform=train_transform)
eval_full = datasets.ImageFolder(root=data_dir, transform=eval_transform)

train_dataset = Subset(train_full, train_idx)
val_dataset = Subset(eval_full, val_idx)
test_dataset = Subset(eval_full, test_idx)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# =========================================================
# 8. SAVE SPLIT MANIFEST
# =========================================================
manifest_path = os.path.join(results_dir, "resnet_v4_split_manifest.csv")
with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["index", "filename", "label_index", "label_name", "split"])

    for idx in train_idx:
        filepath, label = samples[idx]
        writer.writerow([idx, os.path.basename(filepath), label, base_dataset.classes[label], "train"])

    for idx in val_idx:
        filepath, label = samples[idx]
        writer.writerow([idx, os.path.basename(filepath), label, base_dataset.classes[label], "val"])

    for idx in test_idx:
        filepath, label = samples[idx]
        writer.writerow([idx, os.path.basename(filepath), label, base_dataset.classes[label], "test"])

print("Split manifest saved to:", manifest_path)

# =========================================================
# 9. CLASS COUNTS
# =========================================================
def count_labels(index_list):
    counts = {cls: 0 for cls in base_dataset.classes}
    for idx in index_list:
        _, label = samples[idx]
        counts[base_dataset.classes[label]] += 1
    return counts

full_counts = count_labels(indices)
train_counts = count_labels(train_idx)
val_counts = count_labels(val_idx)
test_counts = count_labels(test_idx)

print("\nClass counts:")
print("Full :", full_counts)
print("Train:", train_counts)
print("Val  :", val_counts)
print("Test :", test_counts)

# =========================================================
# 10. MODEL
# =========================================================
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)
model = model.to(device)

# =========================================================
# 11. LOSS / OPTIMIZER
# =========================================================
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# =========================================================
# 12. HELPERS
# =========================================================
def evaluate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * images.size(0)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    avg_loss = running_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, all_labels, all_preds


def save_confusion_matrix(cm, labels, title, save_path):
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 13. TRAINING LOOP
# =========================================================
best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

train_history = []
val_history = []

for epoch in range(NUM_EPOCHS):
    print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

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

    epoch_val_loss, epoch_val_acc, _, _ = evaluate_model(model, val_loader, criterion, device)

    train_history.append((epoch_train_loss, epoch_train_acc))
    val_history.append((epoch_val_loss, epoch_val_acc))

    print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
    print(f"Val   Loss: {epoch_val_loss:.4f} | Val   Acc: {epoch_val_acc:.4f}")

    if epoch_val_acc > best_val_acc:
        best_val_acc = epoch_val_acc
        best_model_wts = copy.deepcopy(model.state_dict())

# =========================================================
# 14. LOAD BEST MODEL
# =========================================================
model.load_state_dict(best_model_wts)

model_path = os.path.join(models_dir, "resnet18_v4_best.pth")
torch.save(model.state_dict(), model_path)

print("\nBest validation accuracy:", best_val_acc)
print("Best model saved to:", model_path)

# =========================================================
# 15. FINAL VAL + TEST EVALUATION
# =========================================================
val_loss, val_acc, val_labels, val_preds = evaluate_model(model, val_loader, criterion, device)
test_loss, test_acc, test_labels, test_preds = evaluate_model(model, test_loader, criterion, device)

val_precision, val_recall, val_f1, _ = precision_recall_fscore_support(
    val_labels, val_preds, average="binary", pos_label=1
)
test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
    test_labels, test_preds, average="binary", pos_label=1
)

val_cm = confusion_matrix(val_labels, val_preds)
test_cm = confusion_matrix(test_labels, test_preds)

val_report = classification_report(val_labels, val_preds, target_names=["bad", "good"])
test_report = classification_report(test_labels, test_preds, target_names=["bad", "good"])

print("\n=== VALIDATION RESULTS ===")
print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Validation Precision: {val_precision:.4f}")
print(f"Validation Recall: {val_recall:.4f}")
print(f"Validation F1: {val_f1:.4f}")
print("Validation Confusion Matrix:")
print(val_cm)
print("\nValidation Classification Report:")
print(val_report)

print("\n=== TEST RESULTS ===")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")
print(f"Test F1: {test_f1:.4f}")
print("Test Confusion Matrix:")
print(test_cm)
print("\nTest Classification Report:")
print(test_report)

# =========================================================
# 16. SAVE METRICS FILES
# =========================================================
metrics_txt_path = os.path.join(results_dir, "resnet_v4_metrics.txt")
with open(metrics_txt_path, "w", encoding="utf-8") as f:
    f.write("=== RESNET V4 METRICS ===\n\n")

    f.write(f"Total images: {total_size}\n")
    f.write(f"Train size: {len(train_idx)}\n")
    f.write(f"Val size: {len(val_idx)}\n")
    f.write(f"Test size: {len(test_idx)}\n\n")

    f.write(f"Full counts: {full_counts}\n")
    f.write(f"Train counts: {train_counts}\n")
    f.write(f"Val counts: {val_counts}\n")
    f.write(f"Test counts: {test_counts}\n\n")

    f.write(f"Best validation accuracy during training: {best_val_acc:.4f}\n\n")

    f.write("VALIDATION RESULTS\n")
    f.write(f"Loss: {val_loss:.4f}\n")
    f.write(f"Accuracy: {val_acc:.4f}\n")
    f.write(f"Precision: {val_precision:.4f}\n")
    f.write(f"Recall: {val_recall:.4f}\n")
    f.write(f"F1: {val_f1:.4f}\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(val_cm))
    f.write("\n")
    f.write(val_report)
    f.write("\n")

    f.write("TEST RESULTS\n")
    f.write(f"Loss: {test_loss:.4f}\n")
    f.write(f"Accuracy: {test_acc:.4f}\n")
    f.write(f"Precision: {test_precision:.4f}\n")
    f.write(f"Recall: {test_recall:.4f}\n")
    f.write(f"F1: {test_f1:.4f}\n")
    f.write("Confusion Matrix:\n")
    f.write(np.array2string(test_cm))
    f.write("\n")
    f.write(test_report)
    f.write("\n")

print("Metrics text saved to:", metrics_txt_path)

metrics_json_path = os.path.join(results_dir, "resnet_v4_metrics.json")
metrics_data = {
    "total_images": int(total_size),
    "train_size": int(len(train_idx)),
    "val_size": int(len(val_idx)),
    "test_size": int(len(test_idx)),
    "full_counts": full_counts,
    "train_counts": train_counts,
    "val_counts": val_counts,
    "test_counts": test_counts,
    "best_validation_accuracy_training": float(best_val_acc),
    "validation": {
        "loss": float(val_loss),
        "accuracy": float(val_acc),
        "precision": float(val_precision),
        "recall": float(val_recall),
        "f1": float(val_f1),
        "confusion_matrix": val_cm.tolist(),
    },
    "test": {
        "loss": float(test_loss),
        "accuracy": float(test_acc),
        "precision": float(test_precision),
        "recall": float(test_recall),
        "f1": float(test_f1),
        "confusion_matrix": test_cm.tolist(),
    },
}
with open(metrics_json_path, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4)

print("Metrics json saved to:", metrics_json_path)

# =========================================================
# 17. PLOTS: ACCURACY AND LOSS
# =========================================================
epochs = range(1, len(train_history) + 1)
train_losses = [x[0] for x in train_history]
train_accs = [x[1] for x in train_history]
val_losses = [x[0] for x in val_history]
val_accs = [x[1] for x in val_history]

acc_plot_path = os.path.join(results_dir, "resnet_v4_accuracy_curve.png")
plt.figure(figsize=(7, 5))
plt.plot(epochs, train_accs, marker="o", label="Train Accuracy")
plt.plot(epochs, val_accs, marker="o", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet18 V4 Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(acc_plot_path, dpi=300, bbox_inches="tight")
plt.close()

loss_plot_path = os.path.join(results_dir, "resnet_v4_loss_curve.png")
plt.figure(figsize=(7, 5))
plt.plot(epochs, train_losses, marker="o", label="Train Loss")
plt.plot(epochs, val_losses, marker="o", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 V4 Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(loss_plot_path, dpi=300, bbox_inches="tight")
plt.close()

print("Accuracy plot saved to:", acc_plot_path)
print("Loss plot saved to:", loss_plot_path)

# =========================================================
# 18. PLOTS: CONFUSION MATRICES
# =========================================================
val_cm_path = os.path.join(results_dir, "resnet_v4_val_confusion_matrix.png")
test_cm_path = os.path.join(results_dir, "resnet_v4_test_confusion_matrix.png")

save_confusion_matrix(val_cm, ["Bad", "Good"], "ResNet18 V4 Validation Confusion Matrix", val_cm_path)
save_confusion_matrix(test_cm, ["Bad", "Good"], "ResNet18 V4 Test Confusion Matrix", test_cm_path)

print("Validation confusion matrix saved to:", val_cm_path)
print("Test confusion matrix saved to:", test_cm_path)

# =========================================================
# 19. BEFORE/AFTER COMPARISON
# =========================================================
comparison_txt_path = os.path.join(results_dir, "v2_vs_v4_comparison.txt")
val_delta = best_val_acc - OLD_V2_BEST_VAL_ACC
test_delta = test_acc - OLD_V2_TEST_ACC

with open(comparison_txt_path, "w", encoding="utf-8") as f:
    f.write("=== V2 VS V4 COMPARISON ===\n\n")
    f.write(f"V2 total images: {OLD_V2_TOTAL_IMAGES}\n")
    f.write(f"V2 best validation accuracy: {OLD_V2_BEST_VAL_ACC:.4f}\n")
    f.write(f"V2 test accuracy: {OLD_V2_TEST_ACC:.4f}\n\n")

    f.write(f"V4 total images: {total_size}\n")
    f.write(f"V4 best validation accuracy: {best_val_acc:.4f}\n")
    f.write(f"V4 test accuracy: {test_acc:.4f}\n\n")

    f.write(f"Validation accuracy change (V4 - V2): {val_delta:.4f}\n")
    f.write(f"Test accuracy change (V4 - V2): {test_delta:.4f}\n")

print("Comparison text saved to:", comparison_txt_path)

comparison_plot_path = os.path.join(results_dir, "v2_vs_v4_accuracy_comparison.png")
x = np.arange(2)
labels = ["Best Val Acc", "Test Acc"]
v2_vals = [OLD_V2_BEST_VAL_ACC, OLD_V2_TEST_ACC]
v4_vals = [best_val_acc, test_acc]
width = 0.35

plt.figure(figsize=(7, 5))
plt.bar(x - width/2, v2_vals, width, label="V2 (101 images)")
plt.bar(x + width/2, v4_vals, width, label=f"V4 ({total_size} images)")
plt.xticks(x, labels)
plt.ylim(0, 1.0)
plt.ylabel("Accuracy")
plt.title("V2 vs V4 Accuracy Comparison")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(comparison_plot_path, dpi=300, bbox_inches="tight")
plt.close()

print("Comparison plot saved to:", comparison_plot_path)

# =========================================================
# 20. FINAL SUMMARY
# =========================================================
print("\n=== FINAL SUMMARY ===")
print(f"Total images: {total_size}")
print(f"Train / Val / Test: {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
print(f"Best validation accuracy during training: {best_val_acc:.4f}")
print(f"Validation accuracy (best model): {val_acc:.4f}")
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test precision: {test_precision:.4f}")
print(f"Test recall: {test_recall:.4f}")
print(f"Test F1: {test_f1:.4f}")
print("All outputs saved to the results folder.")