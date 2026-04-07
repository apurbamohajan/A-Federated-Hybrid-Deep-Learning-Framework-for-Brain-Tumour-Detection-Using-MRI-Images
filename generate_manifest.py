"""
Run this once to regenerate manifest.json with train/val/test splits per client.
Usage: python generate_manifest.py
"""
import os
import json
import random

BRATS_DIR  = "brats_subset"
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# remainder goes to test

random.seed(42)

manifest = {}
for client in sorted(os.listdir(BRATS_DIR)):
    client_path = os.path.join(BRATS_DIR, client)
    if not os.path.isdir(client_path):
        continue

    cases = sorted([
        d for d in os.listdir(client_path)
        if os.path.isdir(os.path.join(client_path, d))
    ])
    random.shuffle(cases)

    n       = len(cases)
    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)

    manifest[client] = {
        "train": cases[:n_train],
        "val":   cases[n_train:n_train + n_val],
        "test":  cases[n_train + n_val:],
    }
    print(f"{client}: {n} total → {len(manifest[client]['train'])} train / "
          f"{len(manifest[client]['val'])} val / {len(manifest[client]['test'])} test")

out_path = os.path.join(BRATS_DIR, "manifest.json")
with open(out_path, "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nSaved → {out_path}")
