
import os

BASE = "/mnt/dados/PROJECT_TRAINING/sheida/SCAFFOLD_VALIDATION"

print("=== SCAFFOLD_VALIDATION CONTENTS ===\n")

for root, dirs, files in os.walk(BASE):
    level = root.replace(BASE, "").count(os.sep)
    indent = " " * 4 * level
    print(f"{indent}{os.path.basename(root)}/")

    for filename in files:
        path = os.path.join(root, filename)
        size = os.path.getsize(path) / (1024 * 1024)
        print(f"{indent}    {filename} ({size:.2f} MB)")
