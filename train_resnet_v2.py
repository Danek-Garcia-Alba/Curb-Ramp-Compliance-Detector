import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import random_split, DataLoader

print("=== TRAIN RESNET V2 ===")

# -----------------------------
# 1. Paths
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_dir = os.path.join(project_root, "data", "raw")
models_dir = os.path.join(project_root, "models")
os.makedirs(models_dir, exist_ok=True)

print("Project root:", project_root)
print("Data dir:", data_dir)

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
torch.manual_seed(42)

# -----------------------------
# 4. Transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# 5. Dataset and fixed split
# -----------------------------
full_dataset = datasets.ImageFolder(root=data_dir, transform=transform)

print("Classes:", full_dataset.classes)
print("Class mapping:", full_dataset.class_to_idx)
print("Total images:", len(full_dataset))

total_size = len(full_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

generator = torch.Generator().manual_seed(42)

train_dataset, val_dataset, test_dataset = random_split(
    full_dataset,
    [train_size, val_size, test_size],
    generator=generator
)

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

for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 2)

model = model.to(device)

# -----------------------------
# 7. Loss and optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# -----------------------------
# 8. Training loop
# -----------------------------
num_epochs = 8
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
save_path = os.path.join(models_dir, "resnet18_v2_best.pth")
torch.save(model.state_dict(), save_path)

print("\nBest validation accuracy:", best_val_acc)
print("Model saved to:", save_path)

# -----------------------------
# 10. Final test accuracy
# -----------------------------
model.eval()
test_corrects = 0
total_test = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        test_corrects += torch.sum(preds == labels).item()
        total_test += labels.size(0)

test_acc = test_corrects / total_test
print("Test Accuracy:", test_acc)

# -----------------------------
# 11. Plot training curves
# -----------------------------
import matplotlib.pyplot as plt

epochs = range(1, len(train_history) + 1)

train_losses = [x[0] for x in train_history]
train_accs = [x[1] for x in train_history]

val_losses = [x[0] for x in val_history]
val_accs = [x[1] for x in val_history]

# Accuracy plot
plt.figure()
plt.plot(epochs, train_accs, label="Train Accuracy")
plt.plot(epochs, val_accs, label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet18 Training Accuracy")
plt.legend()
plt.savefig(os.path.join(project_root, "results", "resnet_accuracy_curve.png"))
plt.close()

# Loss plot
plt.figure()
plt.plot(epochs, train_losses, label="Train Loss")
plt.plot(epochs, val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 Training Loss")
plt.legend()
plt.savefig(os.path.join(project_root, "results", "resnet_loss_curve.png"))
plt.close()

print("Training curves saved to results folder.")