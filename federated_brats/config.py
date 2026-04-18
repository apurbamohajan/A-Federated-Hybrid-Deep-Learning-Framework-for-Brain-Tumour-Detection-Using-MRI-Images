import torch
import os

# Paths — resolved relative to this config file so they work from any cwd
_HERE      = os.path.dirname(os.path.abspath(__file__))
_ROOT      = os.path.dirname(_HERE)     # workspace root (one level up)

SUBSET_DIR = os.path.join(_ROOT, "brats_subset")
MANIFEST   = os.path.join(_ROOT, "brats_subset", "manifest.json")
CKPT_DIR   = os.path.join(_ROOT, "checkpoints")

# Data
PATCH_SIZE    = (128, 128, 128)
NUM_CLASSES   = 4   # 0=BG, 1=NCR, 2=ED, 3=ET
IN_CHANNELS   = 4   # T1n, T1c, T2w, T2f

# Model
EMBED_DIM  = 256
NUM_HEADS  = 8
DEPTH      = 4

# Federated
FL_ROUNDS     = 25
LOCAL_EPOCHS  = 1
LEARNING_RATE = 1e-4
BATCH_SIZE    = 1  # back to 1 for local testing

# System
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
