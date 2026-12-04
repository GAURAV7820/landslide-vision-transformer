"""
PyTorch Dataset and DataLoader for Multi-Temporal Landslide Prediction & Segmentation.
Loads (C x T x H x W) = (11 x 4 x 256 x 256) multi-modal tensors and returns:
- tensor: FloatTensor of shape (11, 4, 256, 256)
- mask: FloatTensor of shape (1, 256, 256) (Binary segmentation mask)
- label: FloatTensor of shape (1,) (Binary slide occurrence label)
"""
import glob
import os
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
    def __init__(self, data_dir="./data/processed", split="train", augment=False, cache_in_ram=True):
        """
        Args:
            data_dir: Path to processed dataset directory (default: './data/processed')
            split: 'train', 'test_holdout', or 'test_india'
            augment: Whether to apply spatial flips/rotations during training
            cache_in_ram: Pre-standardize and cache tensors in memory for fast multi-epoch training
        """
        self.data_dir = data_dir
        self.split = split
        self.augment = augment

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
        return tensor, mask, label

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        if self.cache is not None:
            tensor, mask, label = self.cache[idx]
            tensor = tensor.copy()
            mask = mask.copy()
        else:
            tensor, mask, label = self._load_item(self.file_list[idx])

        if self.augment:
            if np.random.rand() > 0.5:
                tensor = np.flip(tensor, axis=3).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.rand() > 0.5:
                tensor = np.flip(tensor, axis=2).copy()
                mask = np.flip(mask, axis=0).copy()

        if TORCH_AVAILABLE:
            tensor_torch = torch.from_numpy(tensor)
            mask_torch = torch.from_numpy(mask).unsqueeze(0)  # (1, 256, 256)
            label_torch = torch.tensor([label], dtype=torch.float32)
            return tensor_torch, mask_torch, label_torch

        return tensor, np.expand_dims(mask, 0), label


def get_dataloaders(data_dir="./data/processed", batch_size=4, num_workers=0):
    """Returns (train_loader, val_holdout_loader)."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch must be installed to create DataLoaders.")

    train_dataset = LandslideDataset(data_dir, split="train", augment=True)
    test_dataset = LandslideDataset(data_dir, split="test_holdout", augment=False)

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


def build_causal_prefix_batch(tensors, masks, labels):
    """
    Constructs a matching causal prefix batch (padding future timesteps with t=k)
    so training includes sequential early-warning inputs alongside full [T1..T4] passes:
    - Stable control patches (label == 0): random prefix k in {0, 1, 2} keeps target (0, 0).
    - Landslide patches (label == 1): early dry-season baseline k = 0 has target (0, 0),
      ensuring predictions respond to multi-temporal evolution rather than static elevation.
    """
    t_pref = tensors.clone()
    m_pref = masks.clone()
    l_pref = labels.clone()
    B = tensors.shape[0]
    for b in range(B):
        k = int(np.random.randint(0, 3)) if float(labels[b].item()) < 0.5 else 0
        t_pref[b, :, k + 1 :, :, :] = t_pref[b, :, k : k + 1, :, :]
        m_pref[b].zero_()
        l_pref[b].zero_()
    return t_pref, m_pref, l_pref
