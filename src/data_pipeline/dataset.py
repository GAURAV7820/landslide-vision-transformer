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

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    Dataset = object

class LandslideDataset(Dataset):
    def __init__(self, data_dir="./data/processed", split="train", transform=None):
        """
        Args:
            data_dir: Path to processed dataset directory (default: './data/processed')
            split: 'train' or 'test_holdout'
            transform: Optional data augmentation/transformations
        """
        self.data_dir = data_dir
        self.split = split
        self.transform = transform
        
        search_path = os.path.join(data_dir, split, "*", "*.npz")
        self.file_list = sorted(glob.glob(search_path))

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]
        data = np.load(file_path)

        tensor = data["tensor"].astype(np.float32)  # (11, 4, 256, 256)
        mask = data["mask"].astype(np.float32)      # (256, 256)
        label = np.float32(data["label"])           # 0.0 or 1.0

        # Normalization across channels
        mean = np.mean(tensor, axis=(2, 3), keepdims=True)
        std = np.std(tensor, axis=(2, 3), keepdims=True) + 1e-6
        tensor = (tensor - mean) / std

        if TORCH_AVAILABLE:
            import torch
            tensor_torch = torch.from_numpy(tensor)
            mask_torch = torch.from_numpy(mask).unsqueeze(0)  # (1, 256, 256)
            label_torch = torch.tensor([label], dtype=torch.float32)
            return tensor_torch, mask_torch, label_torch

        return tensor, np.expand_dims(mask, 0), label

def get_dataloaders(data_dir="./data/processed", batch_size=4, num_workers=2):
    """
    Returns (train_loader, val_holdout_loader).
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch must be installed to create DataLoaders.")

    train_dataset = LandslideDataset(data_dir, split="train")
    test_dataset = LandslideDataset(data_dir, split="test_holdout")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    return train_loader, test_loader
