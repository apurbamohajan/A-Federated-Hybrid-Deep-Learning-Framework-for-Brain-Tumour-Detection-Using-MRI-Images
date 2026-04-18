import torch
import numpy as np
from torch.utils.data import DataLoader


LABEL_NAMES = {1: "NCR", 2: "ED", 3: "ET"}

# Composite regions used in BraTS scoring
REGIONS = {
    "WT": [1, 2, 3],   # Whole Tumour
    "TC": [1, 3],      # Tumour Core
    "ET": [3],         # Enhancing Tumour
}


def dice_score(pred, target, labels):
    p = torch.zeros_like(pred, dtype=torch.bool)
    t = torch.zeros_like(target, dtype=torch.bool)
    for l in labels:
        p |= (pred == l)
        t |= (target == l)
    intersection = (p & t).sum().float()
    return (2.0 * intersection / (p.sum() + t.sum() + 1e-8)).item()


def sensitivity(pred, target, labels):
    p = torch.zeros_like(pred, dtype=torch.bool)
    t = torch.zeros_like(target, dtype=torch.bool)
    for l in labels:
        p |= (pred == l)
        t |= (target == l)
    tp = (p & t).sum().float()
    return (tp / (t.sum() + 1e-8)).item()


def specificity(pred, target, labels):
    p = torch.zeros_like(pred, dtype=torch.bool)
    t = torch.zeros_like(target, dtype=torch.bool)
    for l in labels:
        p |= (pred == l)
        t |= (target == l)
    tn = (~p & ~t).sum().float()
    fp = (p & ~t).sum().float()
    return (tn / (tn + fp + 1e-8)).item()


@torch.no_grad()
def evaluate_model(model, dataset, device, batch_size=1):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    results = {r: {"dice": [], "sens": [], "spec": []} for r in REGIONS}

    for img, seg in loader:
        img  = img.to(device)
        seg  = seg.to(device)
        pred = model(img).argmax(dim=1)

        for region, labels in REGIONS.items():
            results[region]["dice"].append(dice_score(pred, seg, labels))
            results[region]["sens"].append(sensitivity(pred, seg, labels))
            results[region]["spec"].append(specificity(pred, seg, labels))

    summary = {}
    for region in REGIONS:
        summary[region] = {
            "Dice":        np.mean(results[region]["dice"]),
            "Sensitivity": np.mean(results[region]["sens"]),
            "Specificity": np.mean(results[region]["spec"]),
        }
    return summary


def print_results(summary, label=""):
    print(f"\n{'='*50}")
    if label:
        print(f"  {label}")
    print(f"{'='*50}")
    print(f"{'Region':<8} {'Dice':>8} {'Sensitivity':>13} {'Specificity':>13}")
    print("-" * 50)
    for region, metrics in summary.items():
        print(f"{region:<8} {metrics['Dice']:>8.4f} "
              f"{metrics['Sensitivity']:>13.4f} {metrics['Specificity']:>13.4f}")
    print("=" * 50)
