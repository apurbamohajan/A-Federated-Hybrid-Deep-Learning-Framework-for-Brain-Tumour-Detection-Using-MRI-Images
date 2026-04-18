#!/usr/bin/env python3
"""
Checkpoint Manager - View and manage training checkpoints

Usage:
    python check_checkpoints.py              # List all checkpoints
    python check_checkpoints.py --detail     # Show detailed info
    python check_checkpoints.py --clean      # Remove old round checkpoints
"""

import os
import sys
import torch
from datetime import datetime
import argparse


def format_size(bytes_size):
    """Convert bytes to human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.1f} TB"


def list_checkpoints(checkpoint_dir, detailed=False):
    """List all checkpoints with optional details."""
    if not os.path.exists(checkpoint_dir):
        print(f"❌ Checkpoint directory not found: {checkpoint_dir}")
        return
    
    checkpoints = sorted(os.listdir(checkpoint_dir))
    
    if not checkpoints:
        print("📭 No checkpoints found")
        return
    
    print(f"\n{'='*80}")
    print(f"  CHECKPOINTS in {checkpoint_dir}")
    print(f"{'='*80}\n")
    
    total_size = 0
    checkpoint_info = []
    
    for file in checkpoints:
        filepath = os.path.join(checkpoint_dir, file)
        size = os.path.getsize(filepath)
        total_size += size
        mod_time = datetime.fromtimestamp(os.path.getmtime(filepath))
        
        info = {
            'file': file,
            'size': size,
            'mod_time': mod_time,
            'filepath': filepath
        }
        
        # Try to load checkpoint details
        if file.endswith('.pth'):
            try:
                ckpt = torch.load(filepath, map_location='cpu')
                info['experiment'] = ckpt.get('experiment', 'Unknown')
                info['round'] = ckpt.get('round', '?')
                info['val_loss'] = ckpt.get('best_val_loss', None)
                info['history_len'] = len(ckpt.get('history', []))
            except Exception as e:
                info['error'] = str(e)
        
        checkpoint_info.append(info)
    
    # Print checkpoint list
    for info in checkpoint_info:
        print(f"📦 {info['file']}")
        print(f"   Size: {format_size(info['size'])}")
        print(f"   Modified: {info['mod_time'].strftime('%Y-%m-%d %H:%M:%S')}")
        
        if detailed and 'experiment' in info:
            print(f"   Experiment: {info['experiment']}")
            print(f"   Round: {info['round']}")
            if info['val_loss'] is not None:
                print(f"   Best Val Loss: {info['val_loss']:.4f}")
            print(f"   History Length: {info['history_len']}")
        
        if 'error' in info:
            print(f"   ⚠️  Error loading: {info['error']}")
        
        print()
    
    print(f"{'='*80}")
    print(f"Total: {len(checkpoints)} files | {format_size(total_size)}")
    print(f"{'='*80}\n")


def clean_round_checkpoints(checkpoint_dir, dry_run=True):
    """Remove round-specific checkpoints, keep only latest and best."""
    if not os.path.exists(checkpoint_dir):
        print(f"❌ Checkpoint directory not found: {checkpoint_dir}")
        return
    
    checkpoints = os.listdir(checkpoint_dir)
    round_checkpoints = [f for f in checkpoints if '_round_' in f]
    
    if not round_checkpoints:
        print("✅ No round-specific checkpoints to clean")
        return
    
    print(f"\n{'='*80}")
    print(f"  CLEANUP - Round-specific checkpoints")
    print(f"{'='*80}\n")
    
    total_size = 0
    for file in round_checkpoints:
        filepath = os.path.join(checkpoint_dir, file)
        size = os.path.getsize(filepath)
        total_size += size
        
        if dry_run:
            print(f"🗑️  Would delete: {file} ({format_size(size)})")
        else:
            os.remove(filepath)
            print(f"✅ Deleted: {file} ({format_size(size)})")
    
    print(f"\n{'='*80}")
    if dry_run:
        print(f"Would free: {format_size(total_size)}")
        print(f"Run with --clean --confirm to actually delete")
    else:
        print(f"Freed: {format_size(total_size)}")
    print(f"{'='*80}\n")


def show_training_progress(checkpoint_dir):
    """Show training progress from checkpoint history."""
    if not os.path.exists(checkpoint_dir):
        print(f"❌ Checkpoint directory not found: {checkpoint_dir}")
        return
    
    # Look for latest checkpoints
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('_latest.pth')]
    
    if not checkpoints:
        print("📭 No latest checkpoints found")
        return
    
    print(f"\n{'='*80}")
    print(f"  TRAINING PROGRESS")
    print(f"{'='*80}\n")
    
    for ckpt_file in sorted(checkpoints):
        filepath = os.path.join(checkpoint_dir, ckpt_file)
        
        try:
            ckpt = torch.load(filepath, map_location='cpu')
            exp = ckpt.get('experiment', 'Unknown')
            current_round = ckpt.get('round', 0)
            best_val_loss = ckpt.get('best_val_loss', float('inf'))
            history = ckpt.get('history', [])
            
            print(f"🔬 {exp}")
            print(f"   Current Round: {current_round}")
            print(f"   Best Val Loss: {best_val_loss:.4f}")
            print(f"   History Length: {len(history)} rounds")
            
            if history:
                # Show last 5 rounds
                print(f"\n   Last 5 rounds:")
                for h in history[-5:]:
                    if 'round' in h:
                        print(f"      Round {h['round']}: train={h['train_loss']:.4f}, val={h['val_loss']:.4f}")
                    elif 'epoch' in h:
                        print(f"      Epoch {h['epoch']}: train={h['train_loss']:.4f}, val={h['val_loss']:.4f}")
            
            print()
        
        except Exception as e:
            print(f"⚠️  Error loading {ckpt_file}: {e}\n")
    
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(description='Checkpoint Manager')
    parser.add_argument('--dir', default='checkpoints', 
                       help='Checkpoint directory (default: checkpoints)')
    parser.add_argument('--detail', action='store_true',
                       help='Show detailed checkpoint information')
    parser.add_argument('--clean', action='store_true',
                       help='Remove round-specific checkpoints (dry run)')
    parser.add_argument('--confirm', action='store_true',
                       help='Confirm cleanup (actually delete files)')
    parser.add_argument('--progress', action='store_true',
                       help='Show training progress from checkpoints')
    
    args = parser.parse_args()
    
    # Handle Kaggle path
    if not os.path.exists(args.dir) and os.path.exists('/kaggle/working/checkpoints'):
        args.dir = '/kaggle/working/checkpoints'
    
    if args.progress:
        show_training_progress(args.dir)
    elif args.clean:
        clean_round_checkpoints(args.dir, dry_run=not args.confirm)
    else:
        list_checkpoints(args.dir, detailed=args.detail)


if __name__ == '__main__':
    main()
