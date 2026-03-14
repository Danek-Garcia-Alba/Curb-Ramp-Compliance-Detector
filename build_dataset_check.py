import os
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader

# --- Find project root ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

data_dir = os.path.join(project_root, "data", "raw")

print("Project root:", project_root)
print("Data directory:", data_dir)

# --- Image transforms ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- Load dataset from folder structure ---
dataset = datasets.ImageFolder(root=data_dir, transform=transform)

print("\nClasses found:", dataset.classes)
print("Class to index mapping:", dataset.class_to_idx)
print("Total images:", len(dataset))

# --- Split dataset: 70% train, 15% val, 15% test ---
total_size = len(dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    dataset, [train_size, val_size, test_size]
)

print("\nSplit sizes:")
print("Train:", len(train_dataset))
print("Val:", len(val_dataset))
print("Test:", len(test_dataset))

# --- Build loaders ---
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)

# --- Check one batch ---
images, labels = next(iter(train_loader))

print("\nOne batch check:")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Labels:", labels)