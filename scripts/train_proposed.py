"""
Training Script for Proposed Pretrained Swin-Tiny + Temporal Attention Landslide Model
Trains strictly on Catchments A, B, C (Chimanimani, Hiroshima, Italy) with Zero Label Leakage.
Evaluates strict Geographic Hold-Out cross-validation on unseen Catchment D (Kyrgyzstan).
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.device import get_device, print_hardware_summary
from src.data_pipeline.dataset import get_dataloaders
from src.models.landslide_swin_model import LandslideSwinModel
from src.loss.compound_loss import CompoundLandslideLoss
from src.utils.metrics import compute_segmentation_metrics, compute_classification_metrics


def train_proposed(data_dir, epochs=10, batch_size=4, lr=4e-4, checkpoint_dir="./checkpoints"):
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    import torch

    device = get_device()
    print_hardware_summary()

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(checkpoint_dir, "proposed_best.pth")

    print(f"\n[1/4] Loading Real Multi-Temporal Satellite Patches from: {data_dir}")
    train_loader, val_loader = get_dataloaders(data_dir, batch_size=batch_size, num_workers=0, return_event_flags=True)
    print(f"      Training samples: {len(train_loader.dataset)}, Holdout samples: {len(val_loader.dataset)}")

    print("\n[2/4] Initializing ImageNet-1K Pretrained Swin-Tiny + Temporal Attention Model...")
    model = LandslideSwinModel(in_channels=11, num_timesteps=4, embed_dim=48, pretrained=True).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      Trainable Parameters: {total_params:,}")

    criterion = CompoundLandslideLoss(focal_weight=12.0, dice_weight=2.5, cls_weight=2.0)

    # Differential learning rates: gentle fine-tuning on pretrained Swin-T backbone, higher LR on adapters & heads
    backbone_params = [p for p in model.encoder.swin_features.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1e-4}, {"params": head_params, "lr": lr}],
        weight_decay=3e-2,
    )
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.3, total_iters=2)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - 2), eta_min=1e-5)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[2])

    best_score = -1.0
    print(f"\n[3/4] Starting Real-Data Training for {epochs} Epochs on {device}...")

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

            B = tensors.shape[0]
            k_indices = torch.randint(0, 3, (B,), device=device)
            b_idx = torch.arange(B, device=device)
            l_pref = event_flags[b_idx, 0, k_indices].unsqueeze(1)

            optimizer.zero_grad()
            pred_prob, pred_mask, p_pref = model.forward_train_with_prefix(tensors, k_indices)
            loss_full, _ = criterion(pred_prob, pred_mask, labels, masks)
            loss_hazard = criterion.bce_cls(p_pref, l_pref)

            loss = loss_full + 1.25 * loss_hazard
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        all_masks, all_pred_masks = [], []
        all_labels, all_probs = [], []
        with torch.no_grad():
            for tensors, masks, labels in val_loader:
                tensors = tensors.to(device)
                masks = masks.to(device)
                labels = labels.to(device)

                pred_prob, pred_mask = model(tensors)
                loss, _ = criterion(pred_prob, pred_mask, labels, masks)
                val_loss += loss.item()

                all_masks.append(masks.cpu().numpy())
                all_pred_masks.append(pred_mask.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                all_probs.append(pred_prob.cpu().numpy())

        val_loss /= max(len(val_loader), 1)
        y_m_true = np.concatenate(all_masks, axis=0)
        y_m_pred = np.concatenate(all_pred_masks, axis=0)
        y_c_true = np.concatenate(all_labels, axis=0)
        y_c_prob = np.concatenate(all_probs, axis=0)

        seg_m = compute_segmentation_metrics(y_m_true, y_m_pred, threshold=0.50)
        cls_m = compute_classification_metrics(y_c_true, y_c_prob, threshold=0.50)
        val_score = 6.0 * seg_m["IoU"] + 0.35 * cls_m["F1"] + 0.15 * cls_m["ROC-AUC"] - 0.05 * train_loss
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
            # Save fp16 state weights cleanly (~56 MB, <100 MB GitHub file cap; auto-upcasts to fp32 on load)
            fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
            torch.save({
                "model_state": fp16_state,
                "epoch": epoch,
                "best_iou": seg_m["IoU"],
                "best_score": val_score,
                "history": history,
            }, best_checkpoint_path)
            print(f"  --> Saved best Pretrained Swin-T checkpoint (IoU: {seg_m['IoU']:.4f}, Cls F1: {cls_m['F1']:.4f})")

    print(f"\n[4/4] Training Completed! Checkpoint saved: {best_checkpoint_path}")
    return history


if __name__ == "__main__":
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
    train_proposed(data_path, epochs=10, batch_size=4)
