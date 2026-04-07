"""
Federated Training — Three Experiments
  E1: BaselineCNN  centralized  (all data pooled, no FL)
  E2: BaselineCNN  federated    (FedAvg)
  E3: HybridSegNet federated    (FedAvg)  ← proposed method
"""

import os
import json
import copy
import torch
import argparse

from federated_brats.config import (
    SUBSET_DIR, MANIFEST, CKPT_DIR,
    PATCH_SIZE, NUM_CLASSES, IN_CHANNELS,
    EMBED_DIM, NUM_HEADS, DEPTH,
    FL_ROUNDS, LOCAL_EPOCHS, LEARNING_RATE, BATCH_SIZE, DEVICE,
)
from federated_brats.data.dataset import BraTSDataset
from federated_brats.models.baseline_cnn import BaselineCNN
from federated_brats.models.hybrid_model import HybridSegNet
from federated_brats.federated.client import FederatedClient
from federated_brats.federated.server import FederatedServer
from federated_brats.evaluate import evaluate_model, print_results
from federated_brats.models.losses import DiceCELoss
from torch.utils.data import ConcatDataset, DataLoader
import shutil


def build_datasets(manifest):
    """Return per-client train/val datasets and a pooled test dataset."""
    train_datasets = {}
    val_datasets   = {}
    test_cases     = []   # (client_dir, case) pairs for pooled test set

    for cid, splits in manifest.items():
        client_dir = os.path.join(SUBSET_DIR, cid)

        train_datasets[cid] = BraTSDataset(
            client_dir=client_dir,
            case_list=splits["train"],
            patch_size=PATCH_SIZE,
            augment=True,
        )
        val_datasets[cid] = BraTSDataset(
            client_dir=client_dir,
            case_list=splits["val"],
            patch_size=PATCH_SIZE,
            augment=False,
        )
        # collect test cases per client
        test_cases.append(BraTSDataset(
            client_dir=client_dir,
            case_list=splits["test"],
            patch_size=PATCH_SIZE,
            augment=False,
        ))

    test_dataset = ConcatDataset(test_cases)
    return train_datasets, val_datasets, test_dataset


def save_to_drive(experiment_name):
    """Auto-save checkpoints to Google Drive if available."""
    drive_path = '/content/drive/MyDrive/brats_checkpoints'
    if os.path.exists('/content/drive'):
        try:
            os.makedirs(drive_path, exist_ok=True)
            if os.path.exists(CKPT_DIR):
                for f in os.listdir(CKPT_DIR):
                    src = os.path.join(CKPT_DIR, f)
                    dst = os.path.join(drive_path, f)
                    shutil.copy2(src, dst)
                print(f"  ✓ Checkpoint auto-saved to Drive")
        except Exception as e:
            print(f"  ⚠ Drive save failed: {e}")
    # If not on Colab/Drive, silently skip


def save_training_state(experiment_name, round_num, best_val_loss, best_weights, history, optimizer_state=None):
    """Save complete training state for resuming - saves both latest and best checkpoints."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    
    state = {
        'experiment': experiment_name,
        'round': round_num,
        'best_val_loss': best_val_loss,
        'best_weights': best_weights,
        'history': history,
    }
    if optimizer_state is not None:
        state['optimizer_state'] = optimizer_state
    
    # Save latest checkpoint (for resuming from interruption)
    latest_path = os.path.join(CKPT_DIR, f"{experiment_name.replace(' ', '_')}_latest.pth")
    torch.save(state, latest_path)
    
    # Save best checkpoint separately
    best_path = os.path.join(CKPT_DIR, f"{experiment_name.replace(' ', '_')}_best.pth")
    torch.save(state, best_path)
    
    # Save round-specific checkpoint every 5 rounds for safety
    if round_num % 5 == 0:
        round_path = os.path.join(CKPT_DIR, f"{experiment_name.replace(' ', '_')}_round_{round_num}.pth")
        torch.save(state, round_path)
        print(f"  💾 Checkpoint saved: round {round_num}")
        
        # Create a backup zip every 5 rounds for easy download
        try:
            import zipfile
            zip_path = os.path.join(CKPT_DIR, f"backup_round_{round_num}.zip")
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                zipf.write(latest_path, os.path.basename(latest_path))
                zipf.write(best_path, os.path.basename(best_path))
                zipf.write(round_path, os.path.basename(round_path))
            print(f"  📦 Backup zip created: backup_round_{round_num}.zip")
        except Exception as e:
            print(f"  ⚠️ Backup zip failed: {e}")
    
    # Also save to Drive if available
    drive_path = '/content/drive/MyDrive/brats_checkpoints'
    if os.path.exists('/content/drive'):
        try:
            os.makedirs(drive_path, exist_ok=True)
            shutil.copy2(latest_path, os.path.join(drive_path, os.path.basename(latest_path)))
            shutil.copy2(best_path, os.path.join(drive_path, os.path.basename(best_path)))
        except:
            pass


def load_training_state(experiment_name):
    """Load training state to resume from checkpoint - tries latest checkpoint first."""
    latest_file = f"{experiment_name.replace(' ', '_')}_latest.pth"
    best_file = f"{experiment_name.replace(' ', '_')}_best.pth"
    
    # Try Drive first (latest checkpoint)
    drive_latest = f'/content/drive/MyDrive/brats_checkpoints/{latest_file}'
    local_latest = os.path.join(CKPT_DIR, latest_file)
    local_best = os.path.join(CKPT_DIR, best_file)
    
    # Priority: Drive latest > Local latest > Local best
    if os.path.exists(drive_latest):
        state = torch.load(drive_latest)
        print(f"  📂 Found checkpoint in Drive, resuming from round {state['round']}...")
        return state
    elif os.path.exists(local_latest):
        state = torch.load(local_latest)
        print(f"  📂 Found local checkpoint, resuming from round {state['round']}...")
        return state
    elif os.path.exists(local_best):
        state = torch.load(local_best)
        print(f"  📂 Found best checkpoint, resuming from round {state['round']}...")
        return state
    
    return None


@torch.no_grad()
def validate(model, val_datasets, device):
    """Compute average DiceCE loss over all validation sets."""
    model.eval()
    loss_fn = DiceCELoss(num_classes=NUM_CLASSES)
    total_loss, total_batches = 0.0, 0
    for ds in val_datasets.values():
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        for img, seg in loader:
            img, seg = img.to(device), seg.to(device)
            total_loss += loss_fn(model(img), seg).item()
            total_batches += 1
    return total_loss / max(total_batches, 1)


def run_federated(model_fn, experiment_name, manifest,
                  train_datasets, val_datasets):
    print(f"\n{'#'*60}")
    print(f"  {experiment_name}")
    print(f"{'#'*60}")

    global_model = model_fn().to(DEVICE)
    server       = FederatedServer(global_model)

    clients = [
        FederatedClient(
            client_id=cid,
            dataset=train_datasets[cid],
            model=model_fn(),
            device=DEVICE,
            lr=LEARNING_RATE,
            local_epochs=LOCAL_EPOCHS,
            batch_size=BATCH_SIZE,
        )
        for cid in manifest.keys()
    ]

    # Try to resume from checkpoint
    state = load_training_state(experiment_name)
    if state:
        start_round = state['round'] + 1
        best_val_loss = state['best_val_loss']
        best_weights = state['best_weights']
        history = state['history']
        server.model.load_state_dict(best_weights)
        print(f"  Resuming from round {start_round}/{FL_ROUNDS}")
    else:
        start_round = 1
        best_val_loss = float("inf")
        best_weights = None
        history = []
        print(f"  Starting fresh training")

    for rnd in range(start_round, FL_ROUNDS + 1):
        import time
        round_start = time.time()
        
        print(f"\n── Round {rnd}/{FL_ROUNDS} ──────────────────────────────")
        print(f"  Starting client training...")
        
        global_w = server.model.state_dict()
        updates  = [c.train(copy.deepcopy(global_w)) for c in clients]
        
        print(f"  Aggregating updates...")
        server.aggregate(updates)

        train_loss = sum(
            loss for _, _, losses in updates for loss in losses
        ) / sum(len(losses) for _, _, losses in updates)

        print(f"  Running validation...")
        val_loss = validate(server.model, val_datasets, DEVICE)
        
        history.append({"round": rnd, "train_loss": train_loss, "val_loss": val_loss})
        
        round_time = time.time() - round_start
        print(f"  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  time={round_time:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights  = copy.deepcopy(server.model.state_dict())
            print(f"  ✓ New best val_loss={best_val_loss:.4f} — checkpoint saved")
        
        # Save training state after EVERY round (not just best)
        print(f"  Saving checkpoint...")
        save_training_state(experiment_name, rnd, best_val_loss, best_weights, history)
        print(f"  💾 Auto-saved checkpoint: round {rnd}/{FL_ROUNDS}")

    # restore best weights
    server.model.load_state_dict(best_weights)

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{experiment_name.replace(' ', '_')}.pth")
    server.save(ckpt_path)
    return server.model, history


def run_centralized(model_fn, experiment_name, train_datasets, val_datasets):
    print(f"\n{'#'*60}")
    print(f"  {experiment_name}")
    print(f"{'#'*60}")

    all_train = ConcatDataset(list(train_datasets.values()))
    loader    = DataLoader(all_train, batch_size=BATCH_SIZE, shuffle=True)
    model     = model_fn().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    loss_fn   = DiceCELoss(num_classes=NUM_CLASSES)

    total_epochs  = FL_ROUNDS * LOCAL_EPOCHS

    # Try to resume from checkpoint
    state = load_training_state(experiment_name)
    if state:
        start_epoch = state['round'] + 1
        best_val_loss = state['best_val_loss']
        best_weights = state['best_weights']
        history = state['history']
        model.load_state_dict(best_weights)
        optimizer.load_state_dict(state.get('optimizer_state', optimizer.state_dict()))
        print(f"  Resuming from epoch {start_epoch}/{total_epochs}")
    else:
        start_epoch = 1
        best_val_loss = float("inf")
        best_weights = None
        history = []
        print(f"  Starting fresh training")

    for epoch in range(start_epoch, total_epochs + 1):
        import time
        epoch_start = time.time()
        
        model.train()
        epoch_loss = 0.0
        batch_count = 0
        
        for img, seg in loader:
            img, seg = img.to(DEVICE), seg.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(img), seg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1

        train_loss = epoch_loss / max(len(loader), 1)
        
        print(f"  Running validation...")
        val_loss   = validate(model, val_datasets, DEVICE)
        
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        
        epoch_time = time.time() - epoch_start
        print(f"  Epoch {epoch}/{total_epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  time={epoch_time:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights  = copy.deepcopy(model.state_dict())
            print(f"  ✓ New best val_loss={best_val_loss:.4f}")
        
        # Save checkpoint after EVERY epoch (not just every 10)
        print(f"  Saving checkpoint...")
        save_training_state(
            experiment_name, epoch, best_val_loss, best_weights, 
            history, optimizer.state_dict()
        )
        print(f"  💾 Auto-saved checkpoint: epoch {epoch}/{total_epochs}")

    model.load_state_dict(best_weights)

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{experiment_name.replace(' ', '_')}.pth")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Centralized model saved → {ckpt_path}")
    return model, history


def main(args):
    manifest = json.load(open(MANIFEST))
    train_datasets, val_datasets, test_dataset = build_datasets(manifest)

    print(f"\nDataset split summary:")
    for cid, splits in manifest.items():
        print(f"  {cid}: {len(splits['train'])} train / "
              f"{len(splits['val'])} val / {len(splits['test'])} test")
    print(f"  Pooled test set: {len(test_dataset)} cases\n")

    results = {}

    if args.experiment in ("E1", "all"):
        model, _ = run_centralized(
            lambda: BaselineCNN(IN_CHANNELS, NUM_CLASSES),
            "E1 BaselineCNN Centralized",
            train_datasets, val_datasets,
        )
        results["E1"] = evaluate_model(model, test_dataset, DEVICE)
        print_results(results["E1"], "E1 BaselineCNN Centralized")

    if args.experiment in ("E2", "all"):
        model, _ = run_federated(
            lambda: BaselineCNN(IN_CHANNELS, NUM_CLASSES),
            "E2 BaselineCNN Federated",
            manifest, train_datasets, val_datasets,
        )
        results["E2"] = evaluate_model(model, test_dataset, DEVICE)
        print_results(results["E2"], "E2 BaselineCNN Federated")

    if args.experiment in ("E3", "all"):
        model, _ = run_federated(
            lambda: HybridSegNet(IN_CHANNELS, NUM_CLASSES, EMBED_DIM, NUM_HEADS, DEPTH),
            "E3 HybridSegNet Federated",
            manifest, train_datasets, val_datasets,
        )
        results["E3"] = evaluate_model(model, test_dataset, DEVICE)
        print_results(results["E3"], "E3 HybridSegNet Federated (Proposed)")

    # Comparison table
    if len(results) > 1:
        print("\n\n" + "="*70)
        print("  COMPARISON TABLE  (evaluated on held-out test set)")
        print("="*70)
        print(f"{'Experiment':<30} {'Region':<6} {'Dice':>8} {'Sens':>8} {'Spec':>8}")
        print("-"*70)
        for exp, summary in results.items():
            for region, metrics in summary.items():
                print(f"{exp:<30} {region:<6} "
                      f"{metrics['Dice']:>8.4f} "
                      f"{metrics['Sensitivity']:>8.4f} "
                      f"{metrics['Specificity']:>8.4f}")
        print("="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["E1", "E2", "E3", "all"],
                        default="all", help="Which experiment to run")
    main(parser.parse_args())
