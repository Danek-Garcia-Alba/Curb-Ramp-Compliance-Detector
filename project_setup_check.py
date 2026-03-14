import os
import torch

print("=== APS360 PROJECT SETUP CHECK ===")

# Get project root = parent of this script's folder
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

print("\nScript directory:")
print(script_dir)

print("\nProject root:")
print(project_root)

print("\nCUDA status:")
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

folders = [
    "data",
    "models",
    "notebooks",
    "report_assets",
    "results",
    "scripts"
]

print("\nChecking project folders:")

for f in folders:
    full_path = os.path.join(project_root, f)
    if os.path.exists(full_path):
        print(f"{f}  -> OK")
    else:
        print(f"{f}  -> MISSING")