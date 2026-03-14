import os
import matplotlib.pyplot as plt
from PIL import Image

# -----------------------------
# Paths
# -----------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

good_dir = os.path.join(project_root, "data", "raw", "good")
bad_dir = os.path.join(project_root, "data", "raw", "bad")
results_dir = os.path.join(project_root, "results")

os.makedirs(results_dir, exist_ok=True)

# -----------------------------
# Pick first 2 good and first 2 bad images
# -----------------------------
good_files = sorted(os.listdir(good_dir))[:2]
bad_files = sorted(os.listdir(bad_dir))[:2]

image_paths = [
    os.path.join(good_dir, good_files[0]),
    os.path.join(good_dir, good_files[1]),
    os.path.join(bad_dir, bad_files[0]),
    os.path.join(bad_dir, bad_files[1]),
]

titles = [
    "Good Example 1",
    "Good Example 2",
    "Bad Example 1",
    "Bad Example 2",
]

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(2, 2, figsize=(8, 8))

for ax, img_path, title in zip(axes.flatten(), image_paths, titles):
    img = Image.open(img_path).convert("RGB")
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
save_path = os.path.join(results_dir, "dataset_examples.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved to:", save_path)