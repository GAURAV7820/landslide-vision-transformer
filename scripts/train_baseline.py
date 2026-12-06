"""
Training Script for Baseline Multi-Temporal 3D-CNN / U-Net
Trains on Catchments A, B, C + West Kodagu (India) with Zero Label Leakage; evaluates on unseen Indian Mountain Hold-Out.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.device import get_device, print_hardware_summary
from src.data_pipeline.dataset import get_dataloaders, build_causal_prefix_batch, split_dual_horizon
from src.models.baselines import MultiTemporalUNetBaseline
from src.loss.compound_loss import CompoundLandslideLoss
from src.utils.metrics import compute_segmentation_metrics, compute_classification_metrics


def train_baseline(data_dir, epochs=8, batch_size=4, lr=1e-3, checkpoint_dir="./checkpoints"):
    import torch

    device = get_device()
    print_hardware_summary()

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(checkpoint_dir, "baseline_best.pth")

    print(f"\n[1/4] Loading Real Multi-Temporal Satellite Patches from: {data_dir}")
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=batch_size, num_workers=0, return_event_flags=True)
    print(f"      Training samples: {len(train_loader.dataset)}, Holdout samples: {len(val_loader.dataset)}")

    print("\n[2/4] Initializing Baseline Multi-Temporal U-Net...")
    model = MultiTemporalUNetBaseline(in_channels=11, num_timesteps=4, base_features=24).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      Trainable Parameters: {total_params:,}")

    criterion = CompoundLandslideLoss(focal_weight=12.0, dice_weight=2.5, cls_weight=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)

    best_score = -1.0
    print(f"\n[3/4] Starting Baseline Real-Data Training for {epochs} Epochs on {device}...")

    history = []
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        train_loss = 0.0

        for tensors, masks, labels, event_flags in train_loader:
            tensors = tensors.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            event_flags = event_flags.to(device)

            x_pre, x_seg = split_dual_horizon(tensors)

            optimizer.zero_grad()
            pred_prob_seg, pred_mask_seg = model(x_seg)
            loss_seg_full, _ = criterion(pred_prob_seg, pred_mask_seg, labels, masks)

            pred_prob_pre, _ = model(x_pre)
            loss_pre_cls = criterion.bce_cls(pred_prob_pre, labels)

            t_pref, m_pref, l_pref = build_causal_prefix_batch(x_pre, masks, labels, event_flags=event_flags)
            p_pref, mk_pref = model(t_pref)
            loss_pref, _ = criterion(p_pref, mk_pref, l_pref, m_pref)
            loss_hazard = criterion.bce_cls(p_pref, l_pref)

            loss = loss_seg_full + 1.5 * loss_pre_cls + 0.25 * loss_pref + 1.25 * loss_hazard
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0
        all_masks, all_pred_masks = [], []
        all_labels, all_probs = [], []
        with torch.no_grad():
            for tensors, masks, labels in val_loader:
                tensors = tensors.to(device)
                masks = masks.to(device)
                labels = labels.to(device)

                x_pre, x_seg = split_dual_horizon(tensors)
                pred_prob_pre, _ = model(x_pre)
                _, pred_mask_seg = model(x_seg)
                loss, _ = criterion(pred_prob_pre, pred_mask_seg, labels, masks)
                val_loss += loss.item()

                all_masks.append(masks.cpu().numpy())
                all_pred_masks.append(pred_mask_seg.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                all_probs.append(pred_prob_pre.cpu().numpy())

        val_loss /= max(len(val_loader), 1)
        y_m_true = np.concatenate(all_masks, axis=0)
        y_m_pred = np.concatenate(all_pred_masks, axis=0)
        y_c_true = np.concatenate(all_labels, axis=0)
        y_c_prob = np.concatenate(all_probs, axis=0)

        seg_m = compute_segmentation_metrics(y_m_true, y_m_pred, threshold=0.50)
        cls_m = compute_classification_metrics(y_c_true, y_c_prob, threshold=0.50)
        val_score = 5.0 * seg_m["IoU"] + 0.50 * cls_m["F1"] + 0.25 * cls_m["ROC-AUC"] - 0.05 * train_loss
        duration = time.time() - start_time

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({duration:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Holdout IoU: {seg_m['IoU']:.4f} | Cls Acc: {cls_m['Accuracy']:.4f} | Cls F1: {cls_m['F1']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_iou": seg_m["IoU"],
            "val_dice": seg_m["Dice"],
            "val_acc": cls_m["Accuracy"],
            "val_f1": cls_m["F1"],
        })

        if epoch >= 4 and val_score > best_score:
            best_score = val_score
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "best_iou": seg_m["IoU"],
                "best_score": val_score,
                "history": history,
            }, best_checkpoint_path)
            print(f"  --> Saved best Baseline U-Net checkpoint (IoU: {seg_m['IoU']:.4f}, Cls F1: {cls_m['F1']:.4f})")

    print(f"\n[4/4] Baseline Training Completed! Checkpoint: {best_checkpoint_path}")
    return history


if __name__ == "__main__":
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
    train_baseline(data_path, epochs=8, batch_size=4)
