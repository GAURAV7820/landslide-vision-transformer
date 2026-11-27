"""
Training Script for Proposed Multi-Temporal Swin Transformer with Temporal Attention Fusion
Trains on Catchments A, B, C; evaluates hold-out cross-validation on Catchment D.
Uses Compound Loss: 0.5 * Focal Loss + 0.5 * Dice Loss.
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.device import get_device, print_hardware_summary
from src.data_pipeline.dataset import get_dataloaders
from src.models.landslide_swin_model import LandslideSwinModel
from src.loss.compound_loss import CompoundLandslideLoss
from src.utils.metrics import compute_segmentation_metrics, compute_classification_metrics

def train_proposed(data_dir, epochs=10, batch_size=2, lr=5e-4, checkpoint_dir="./checkpoints"):
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is required to train the proposed model.")
        print("Install PyTorch using: pip install torch torchvision")
        return

    device = get_device()
    print_hardware_summary()

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(checkpoint_dir, "proposed_best.pth")

    print(f"\n[1/4] Loading Multi-Temporal Satellite Patches from: {data_dir}")
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=batch_size, num_workers=0)
    print(f"      Training batches: {len(train_loader)}, Holdout Validation batches: {len(val_loader)}")

    print("\n[2/4] Initializing Proposed Swin Transformer + Temporal Attention Model...")
    model = LandslideSwinModel(in_channels=11, num_timesteps=4, embed_dim=48).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      Trainable Parameters: {total_params:,}")

    criterion = CompoundLandslideLoss(focal_weight=0.5, dice_weight=0.5, cls_weight=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_iou = 0.0
    print(f"\n[3/4] Starting Proposed Architecture Training for {epochs} Epochs on {device}...")

    history = []
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        train_loss = 0.0
        train_focal = 0.0
        train_dice = 0.0

        for batch_idx, (tensors, masks, labels) in enumerate(train_loader):
            tensors = tensors.to(device)  # (B, 11, 4, 256, 256)
            masks = masks.to(device)      # (B, 1, 256, 256)
            labels = labels.to(device)    # (B, 1)

            optimizer.zero_grad()
            pred_prob, pred_mask = model(tensors)

            loss, loss_dict = criterion(pred_prob, pred_mask, labels, masks)
            loss.backward()
            
            # Gradient clipping for stable transformer training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_focal += loss_dict["focal_loss"]
            train_dice += loss_dict["dice_loss"]

        train_loss /= max(len(train_loader), 1)
        train_focal /= max(len(train_loader), 1)
        train_dice /= max(len(train_loader), 1)
        scheduler.step()

        # Validation on Unseen Catchment D
        model.eval()
        val_loss = 0.0
        val_ious = []
        val_dices = []
        with torch.no_grad():
            for tensors, masks, labels in val_loader:
                tensors = tensors.to(device)
                masks = masks.to(device)
                labels = labels.to(device)

                pred_prob, pred_mask = model(tensors)
                loss, _ = criterion(pred_prob, pred_mask, labels, masks)
                val_loss += loss.item()

                seg_metrics = compute_segmentation_metrics(masks, pred_mask)
                val_ious.append(seg_metrics["IoU"])
                val_dices.append(seg_metrics["Dice"])

        val_loss /= max(len(val_loader), 1)
        mean_iou = sum(val_ious) / max(len(val_ious), 1)
        mean_dice = sum(val_dices) / max(len(val_dices), 1)
        duration = time.time() - start_time

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({duration:.1f}s) | Train Loss: {train_loss:.4f} (Focal: {train_focal:.3f}, Dice: {train_dice:.3f}) | Val Loss: {val_loss:.4f} | Val IoU: {mean_iou:.4f} | Val Dice: {mean_dice:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_iou": mean_iou,
            "val_dice": mean_dice
        })

        if mean_iou > best_val_iou:
            best_val_iou = mean_iou
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "best_iou": best_val_iou,
                "history": history
            }, best_checkpoint_path)
            print(f"  --> Saved new best proposed model checkpoint (IoU: {best_val_iou:.4f})")

    print(f"\n[4/4] Proposed Model Training Completed! Checkpoint saved: {best_checkpoint_path}")
    return history

if __name__ == "__main__":
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
    train_proposed(data_path, epochs=5, batch_size=2)
