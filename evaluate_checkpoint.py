"""
Evaluate a trained checkpoint on the test set.

Usage:
    python evaluate_checkpoint.py --checkpoint checkpoints/E3_HybridSegNet_Federated_best.pth
    python evaluate_checkpoint.py --checkpoint checkpoints/E1_BaselineCNN_Centralized_best.pth
    python evaluate_checkpoint.py --all  # Evaluate all available checkpoints
"""

import os
import json
import torch
import argparse
from torch.utils.data import ConcatDataset

from federated_brats.config import (
    SUBSET_DIR, MANIFEST, CKPT_DIR,
    PATCH_SIZE, NUM_CLASSES, IN_CHANNELS,
    EMBED_DIM, NUM_HEADS, DEPTH, DEVICE
)
from federated_brats.data.dataset import BraTSDataset
from federated_brats.models.baseline_cnn import BaselineCNN
from federated_brats.models.hybrid_model import HybridSegNet
from federated_brats.evaluate import evaluate_model, print_results


def build_test_dataset(manifest):
    """Build pooled test dataset from all clients."""
    test_cases = []
    for cid, splits in manifest.items():
        client_dir = os.path.join(SUBSET_DIR, cid)
        test_cases.append(BraTSDataset(
            client_dir=client_dir,
            case_list=splits["test"],
            patch_size=PATCH_SIZE,
            augment=False,
        ))
    return ConcatDataset(test_cases)


def load_checkpoint(checkpoint_path):
    """Load checkpoint and return model with weights loaded."""
    print(f"\nLoading checkpoint: {checkpoint_path}")
    
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    
    # Determine experiment type and create appropriate model
    if isinstance(ckpt, dict) and 'experiment' in ckpt:
        # Training state checkpoint (has metadata)
        experiment = ckpt['experiment']
        weights = ckpt['best_weights']
        round_num = ckpt.get('round', '?')
        val_loss = ckpt.get('best_val_loss', '?')
        
        print(f"  Experiment: {experiment}")
        print(f"  Round: {round_num}")
        print(f"  Best Val Loss: {val_loss:.4f}" if isinstance(val_loss, float) else f"  Best Val Loss: {val_loss}")
        
    else:
        # Direct state_dict checkpoint
        weights = ckpt
        experiment = os.path.basename(checkpoint_path).replace('.pth', '')
        print(f"  Experiment: {experiment}")
    
    # Create model based on experiment name
    if 'Hybrid' in experiment or 'E3' in experiment:
        model = HybridSegNet(IN_CHANNELS, NUM_CLASSES, EMBED_DIM, NUM_HEADS, DEPTH)
        print(f"  Model: HybridSegNet")
    else:
        model = BaselineCNN(IN_CHANNELS, NUM_CLASSES)
        print(f"  Model: BaselineCNN")
    
    # Load weights
    model.load_state_dict(weights)
    model = model.to(DEVICE)
    
    return model, experiment


def evaluate_checkpoint(checkpoint_path, test_dataset):
    """Load checkpoint and evaluate on test set."""
    model, experiment = load_checkpoint(checkpoint_path)
    
    print(f"\nEvaluating on test set ({len(test_dataset)} cases)...")
    results = evaluate_model(model, test_dataset, DEVICE)
    print_results(results, experiment)
    
    return results


def main(args):
    # Load manifest and build test dataset
    manifest = json.load(open(MANIFEST))
    test_dataset = build_test_dataset(manifest)
    
    print(f"Test dataset: {len(test_dataset)} cases")
    
    if args.all:
        # Evaluate all checkpoints in checkpoint directory
        if not os.path.exists(CKPT_DIR):
            print(f"❌ Checkpoint directory not found: {CKPT_DIR}")
            return
        
        checkpoint_files = [f for f in os.listdir(CKPT_DIR) 
                          if f.endswith('.pth') and 'best' in f]
        
        if not checkpoint_files:
            print(f"❌ No checkpoint files found in {CKPT_DIR}")
            return
        
        print(f"\nFound {len(checkpoint_files)} checkpoint(s):")
        for f in checkpoint_files:
            print(f"  - {f}")
        
        all_results = {}
        for ckpt_file in sorted(checkpoint_files):
            ckpt_path = os.path.join(CKPT_DIR, ckpt_file)
            results = evaluate_checkpoint(ckpt_path, test_dataset)
            all_results[ckpt_file] = results
        
        # Print comparison table
        if len(all_results) > 1:
            print("\n\n" + "="*80)
            print("  COMPARISON TABLE")
            print("="*80)
            print(f"{'Checkpoint':<40} {'Region':<6} {'Dice':>8} {'Sens':>8} {'Spec':>8}")
            print("-"*80)
            for ckpt_name, summary in all_results.items():
                exp_name = ckpt_name.replace('_best.pth', '')[:40]
                for region, metrics in summary.items():
                    print(f"{exp_name:<40} {region:<6} "
                          f"{metrics['Dice']:>8.4f} "
                          f"{metrics['Sensitivity']:>8.4f} "
                          f"{metrics['Specificity']:>8.4f}")
            print("="*80)
    
    else:
        # Evaluate single checkpoint
        if not os.path.exists(args.checkpoint):
            print(f"❌ Checkpoint not found: {args.checkpoint}")
            print(f"\nAvailable checkpoints in {CKPT_DIR}:")
            if os.path.exists(CKPT_DIR):
                for f in os.listdir(CKPT_DIR):
                    if f.endswith('.pth'):
                        print(f"  - {f}")
            return
        
        evaluate_checkpoint(args.checkpoint, test_dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint on test set")
    parser.add_argument("--checkpoint", type=str, 
                       help="Path to checkpoint file (e.g., checkpoints/E3_HybridSegNet_Federated_best.pth)")
    parser.add_argument("--all", action="store_true",
                       help="Evaluate all available checkpoints")
    
    args = parser.parse_args()
    
    if not args.checkpoint and not args.all:
        parser.error("Please specify either --checkpoint or --all")
    
    main(args)
