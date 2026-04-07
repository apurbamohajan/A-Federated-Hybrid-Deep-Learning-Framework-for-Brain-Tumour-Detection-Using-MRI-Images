import os
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset


class BraTSDataset(Dataset):
    def __init__(self, client_dir, case_list, patch_size=(128, 128, 128), augment=False):
        self.root      = client_dir
        self.cases     = case_list
        self.patch     = patch_size
        self.augment   = augment
        self.modalities = ['t1n', 't1c', 't2w', 't2f']

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case = self.cases[idx]
        base = os.path.join(self.root, case, case)

        vols = [nib.load(f"{base}-{m}.nii.gz").get_fdata(dtype=np.float32)
                for m in self.modalities]
        seg  = nib.load(f"{base}-seg.nii.gz").get_fdata(dtype=np.float32)

        vols = [self._znorm(v) for v in vols]
        img  = np.stack(vols, axis=0)          # (4, H, W, D)
        seg  = self._remap_labels(seg)

        img, seg = self._crop(img, seg)

        if self.augment:
            img, seg = self._augment(img, seg)

        return torch.from_numpy(img), torch.from_numpy(seg).long()

    # ── helpers ────────────────────────────────────────────────────────────

    def _znorm(self, v):
        mask = v > 0
        if mask.sum() == 0:
            return v
        v = v.copy()
        v[mask] = (v[mask] - v[mask].mean()) / (v[mask].std() + 1e-8)
        return v

    def _remap_labels(self, seg):
        # BraTS 2023: 1=NCR, 2=ED, 3=ET  (no label 4)
        out = np.zeros_like(seg, dtype=np.int64)
        out[seg == 1] = 1
        out[seg == 2] = 2
        out[seg == 3] = 3
        return out

    def _crop(self, img, seg):
        ph, pw, pd = self.patch
        _, H, W, D = img.shape
        h = np.random.randint(0, max(H - ph, 1))
        w = np.random.randint(0, max(W - pw, 1))
        d = np.random.randint(0, max(D - pd, 1))
        return (img[:, h:h+ph, w:w+pw, d:d+pd],
                seg[h:h+ph, w:w+pw, d:d+pd])

    def _augment(self, img, seg):
        # random flip along each axis
        for axis in [1, 2, 3]:
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=axis).copy()
                seg = np.flip(seg, axis=axis - 1).copy()
        return img, seg
