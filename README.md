# A Federated Hybrid Deep Learning Framework for Brain Tumour Detection Using MRI Images

A federated learning implementation for multi-institutional brain tumor segmentation using the BraTS 2023 dataset. This project demonstrates privacy-preserving collaborative learning across different tumor types without sharing raw patient data.

## Overview

This project implements three experimental setups:
- **E1**: Centralized baseline using BaselineCNN (all data pooled)
- **E2**: Federated baseline using BaselineCNN with FedAvg
- **E3**: Proposed method using HybridSegNet (CNN-Transformer) with FedAvg

## Features

- Federated learning with FedAvg aggregation
- Support for heterogeneous data (Glioma, Pediatric, Meningioma)
- Hybrid CNN-Transformer architecture (HybridSegNet)
- Combined Dice + Cross-Entropy loss
- Data augmentation (random flips, crops)
- Comprehensive evaluation metrics (Dice, Sensitivity, Specificity)

## Project Structure

```
.
├── federated_brats/
│   ├── data/
│   │   ├── dataset.py          # BraTS dataset loader
│   │   └── __init__.py
│   ├── federated/
│   │   ├── client.py           # Federated client implementation
│   │   ├── server.py           # Federated server with FedAvg
│   │   └── __init__.py
│   ├── models/
│   │   ├── baseline_cnn.py     # Simple 3D CNN baseline
│   │   ├── hybrid_model.py     # Hybrid CNN-Transformer
│   │   ├── losses.py           # DiceCE loss
│   │   └── __init__.py
│   ├── config.py               # Configuration parameters
│   ├── train_federated.py      # Main training script
│   ├── evaluate.py             # Evaluation utilities
│   └── requirements.txt
└── brats_subset/               # Data directory (not included)
    └── manifest.json           # Client data distribution
```

## Installation

```bash
# Clone the repository
git clone https://github.com/apurbamohajan/A-Federated-Hybrid-Deep-Learning-Framework-for-Brain-Tumour-Detection-Using-MRI-Images.git
cd A-Federated-Hybrid-Deep-Learning-Framework-for-Brain-Tumour-Detection-Using-MRI-Images

# Install dependencies
pip install -r federated_brats/requirements.txt
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- nibabel
- numpy
- CUDA-capable GPU (recommended)

## Data Preparation

1. Download BraTS 2023 dataset
2. Organize data into client folders:
   ```
   brats_subset/
   ├── client_1/  # Glioma cases
   ├── client_2/  # Glioma cases
   ├── client_3/  # Pediatric cases
   ├── client_4/  # Meningioma cases
   └── manifest.json
   ```
3. Each case should contain:
   - `*-t1n.nii.gz` (T1-weighted native)
   - `*-t1c.nii.gz` (T1-weighted contrast-enhanced)
   - `*-t2w.nii.gz` (T2-weighted)
   - `*-t2f.nii.gz` (T2-FLAIR)
   - `*-seg.nii.gz` (segmentation mask)

## Usage

### Train All Experiments
```bash
python federated_brats/train_federated.py --experiment all
```

### Train Individual Experiments
```bash
# Centralized baseline
python federated_brats/train_federated.py --experiment E1

# Federated baseline
python federated_brats/train_federated.py --experiment E2

# Proposed method
python federated_brats/train_federated.py --experiment E3
```

## Configuration

Edit `federated_brats/config.py` to modify:
- `FL_ROUNDS`: Number of federated rounds (default: 50)
- `LOCAL_EPOCHS`: Local training epochs per round (default: 3)
- `LEARNING_RATE`: Learning rate (default: 1e-4)
- `BATCH_SIZE`: Batch size (default: 1)
- `PATCH_SIZE`: 3D patch size (default: 128×128×128)

## Model Architecture

### BaselineCNN
- Simple 3D CNN with encoder-decoder structure
- 4 encoder blocks with max pooling
- 4 decoder blocks with transposed convolutions
- Skip connections between encoder and decoder

### HybridSegNet (Proposed)
- CNN encoder for local feature extraction
- Transformer blocks for global context modeling
- CNN decoder for segmentation
- Combines local and global information

## Evaluation Metrics

- Dice Similarity Coefficient
- Sensitivity (Recall)
- Specificity
- Evaluated per tumor region: NCR, ED, ET

## Results

Models are saved to `checkpoints/` and automatically evaluated after training. A comparison table shows performance across all experiments.

## Federated Learning Details

- **Algorithm**: FedAvg (Federated Averaging)
- **Clients**: 4 (heterogeneous tumor types)
- **Privacy**: Raw data never leaves client institutions
- **Aggregation**: Weighted by number of samples per client

## License

MIT License

## Citation

If you use this code, please cite:
```
BraTS 2023 Challenge: https://www.synapse.org/brats2023
```

## Acknowledgments

- BraTS 2023 Challenge organizers
- Medical Image Computing and Computer Assisted Intervention (MICCAI)
