"""
PyTorch Dataset and DataLoader for Multi-Temporal Landslide Prediction & Segmentation.
Loads (C x T x H x W) = (11 x 4 x 256 x 256) multi-modal tensors and returns:
- tensor: FloatTensor of shape (11, 4, 256, 256)
- mask: FloatTensor of shape (1, 256, 256) (Binary segmentation mask)
- label: FloatTensor of shape (1,) (Binary slide occurrence label)
"""
import glob
import json
import os
from datetime import datetime
import numpy as np
from .preprocessing import standardize_physical_tensor

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object


class LandslideDataset(Dataset):
    def __init__(self, data_dir="./data/processed", split="train", augment=False, cache_in_ram=True, return_event_flags=False):
        """
        Args:
            data_dir: Path to processed dataset directory (default: './data/processed')
            split: 'train', 'test_holdout', or 'test_india'
            augment: Whether to apply spatial flips/rotations during training
            cache_in_ram: Pre-standardize and cache tensors in memory for fast multi-epoch training
            return_event_flags: If True, also yields 4-step factual post-event flags (s2_dates[k] >= event_date)
        """
        self.data_dir = data_dir
        self.split = split
        self.augment = augment
        self.return_event_flags = return_event_flags

        search_path = os.path.join(data_dir, split, "*", "*.npz")
        self.file_list = sorted(glob.glob(search_path))
        self.cache = None
        if cache_in_ram and len(self.file_list) > 0:
            self.cache = [self._load_item(fp) for fp in self.file_list]

    @staticmethod
    def _load_item(file_path):
        data = np.load(file_path)
        tensor = standardize_physical_tensor(data["tensor"])  # (11, 4, 256, 256)
        mask = data["mask"].astype(np.float32)                # (256, 256)
        label = np.float32(data["label"])                     # 0.0 or 1.0
        # Row 0: lead-time survival risk hazard h(t) = exp(-max(0, days_to_event)/50)
        # Row 1: factual post-event physical scar visibility (1.0 iff s2_dates[k] >= event_date)
        t_len = int(tensor.shape[1])
        event_targets = np.zeros((2, t_len), dtype=np.float32)
        if label >= 0.5 and "metadata_json" in data:
            meta = json.loads(str(data["metadata_json"]))
            ev = meta.get("event_date", "")
            s2_dates = meta.get("s2_dates", [])
            if ev and len(s2_dates) == t_len:
                try:
                    ev_dts = [datetime.fromisoformat(s.strip()) for s in str(ev).split(",") if s.strip()]
                    ev_dt = max(ev_dts)
                    for k, obs in enumerate(s2_dates):
                        days = (ev_dt - datetime.fromisoformat(obs)).days
                        event_targets[0, k] = 1.0 if days <= 0 else float(np.exp(-days / 50.0))
                        event_targets[1, k] = 1.0 if days <= 0 else 0.0
                except ValueError:
                    event_targets[0, 3] = 1.0
                    event_targets[1, 3] = 1.0
            else:
                event_targets[0, 3] = 1.0
                event_targets[1, 3] = 1.0
        return tensor, mask, label, event_targets

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        if self.cache is not None:
            tensor, mask, label, event_flags = self.cache[idx]
            tensor = tensor.copy()
            mask = mask.copy()
        else:
            tensor, mask, label, event_flags = self._load_item(self.file_list[idx])

        if self.augment:
            if np.random.rand() > 0.5:
                tensor = np.flip(tensor, axis=3).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() > 0.5:
                tensor = np.flip(tensor, axis=2).copy()
                mask = np.flip(mask, axis=0).copy()
            k_rot = int(np.random.randint(0, 4))
            if k_rot > 0:
                tensor = np.rot90(tensor, k=k_rot, axes=(2, 3)).copy()
                mask = np.rot90(mask, k=k_rot, axes=(0, 1)).copy()

        if TORCH_AVAILABLE:
            tensor_torch = torch.from_numpy(tensor)
            mask_torch = torch.from_numpy(mask).unsqueeze(0)  # (1, 256, 256)
            label_torch = torch.tensor([label], dtype=torch.float32)
            if self.return_event_flags:
                return tensor_torch, mask_torch, label_torch, torch.from_numpy(event_flags)
            return tensor_torch, mask_torch, label_torch

        if self.return_event_flags:
            return tensor, np.expand_dims(mask, 0), label, event_flags
        return tensor, np.expand_dims(mask, 0), label


def get_dataloaders(data_dir="./data/processed", batch_size=4, num_workers=0, return_event_flags=False):
    """Returns (train_loader, val_holdout_loader)."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch must be installed to create DataLoaders.")

    train_dataset = LandslideDataset(data_dir, split="train", augment=True, return_event_flags=return_event_flags)
    test_dataset = LandslideDataset(data_dir, split="test_holdout", augment=False, return_event_flags=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    return train_loader, test_loader


def split_dual_horizon(tensors):
    """
    Splits a 5-window tensor `(B, 11, 5, H, W)` or `(11, 5, H, W)` into two 4-frame views:
      - x_pre: indices [0, 1, 2, 3] = [T-6M, T-3M, T-1M, T-1W] (100% Pure Pre-Event Prediction),
        applying overcast optical cloud-gap compositing (`>=45%` bright white cloud -> carry prior clear
        optical pass while keeping 100% live Sentinel-1 SAR, ERA5 Rainfall & Copernicus DEM intact).
      - x_seg: indices [0, 1, 3, 4] = [T-6M, T-3M, T-1W, Post-Event] (Post-Event Scar Verification).
    Falls back cleanly for legacy 4-window tensors.
    """
    t_dim = -3
    n_t = tensors.shape[t_dim]
    is_torch = TORCH_AVAILABLE and isinstance(tensors, torch.Tensor)
    if n_t < 5:
        return tensors, tensors

    x_pre = tensors[..., :4, :, :].clone() if is_torch else tensors[..., :4, :, :].copy()
    x_seg = tensors[..., [0, 1, 3, 4], :, :]

    def _clean_item(item):
        for k in range(1, 4):
            # Standardized thresholds (+1.0, +0.8, +0.6) correspond to raw B02>0.30, B03>0.27, B04>0.24
            cld = (item[2, k] > 1.0) & (item[3, k] > 0.8) & (item[4, k] > 0.6)
            frac = float(cld.float().mean().item()) if is_torch else float(np.mean(cld))
            if frac >= 0.45:
                if is_torch:
                    item[2:8, k] = torch.where(cld.unsqueeze(0), item[2:8, k - 1], item[2:8, k])
                else:
                    for ch in range(2, 8):
                        item[ch, k, cld] = item[ch, k - 1, cld]

    if x_pre.ndim == 4:
        _clean_item(x_pre)
    else:
        for b in range(x_pre.shape[0]):
            _clean_item(x_pre[b])
    return x_pre, x_seg


def build_causal_prefix_batch(tensors, masks, labels, event_flags=None):
    """
    Constructs a matching causal prefix batch (padding future timesteps with t=k)
    using lead-time survival hazard risk and factual scar occurrence:
    - Samples a causal window k in {0, 1, 2} (T1, T2, T3).
    - Classification risk target uses event_flags[b, 0, k] = exp(-max(0, days_to_event)/50)
      so true pre-event passes learn smooth rising early-warning trajectories while negatives stay 0.
    - Physical segmentation mask is kept strictly 0 until post-event observation (event_flags[b, 1, k] == 1).
    """
    t_pref = tensors.clone()
    m_pref = masks.clone()
    l_pref = labels.clone()
    B = tensors.shape[0]
    for b in range(B):
        k = int(np.random.randint(0, 3))
        t_pref[b, :, k + 1 :, :, :] = t_pref[b, :, k : k + 1, :, :]
        if event_flags is not None:
            l_pref[b, 0] = event_flags[b, 0, k]
            if float(event_flags[b, 1, k].item()) < 0.5:
                m_pref[b].zero_()
        else:
            m_pref[b].zero_()
            l_pref[b].zero_()
    return t_pref, m_pref, l_pref
