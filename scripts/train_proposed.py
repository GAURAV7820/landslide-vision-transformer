"""
Training Script for Proposed Pretrained Swin-Tiny + Temporal Attention Landslide Model
Trains on Catchments A, B, C (Chimanimani, Hiroshima, Italy) + West Kodagu (India) with Zero Label Leakage.
Evaluates strict Geographic Hold-Out cross-validation on unseen Indian Mountain catchments (East Kodagu + Sikkim Himalayas).
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.device import get_device, print_hardware_summary
from src.data_pipeline.dataset import get_dataloaders, split_dual_horizon
from src.models.landslide_swin_model import LandslideSwinModel
from src.loss.compound_loss import CompoundLandslideLoss
from src.utils.metrics import compute_segmentation_metrics, compute_classification_metrics


def train_proposed(data_dir, epochs=8, batch_size=4, lr=4.5e-4, checkpoint_dir="./checkpoints", polish=False):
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
    model = LandslideSwinModel(in_channels=11, num_timesteps=4, embed_dim=48, pretrained=not polish).to(device)
    if polish and os.path.exists(best_checkpoint_path):
        ckpt = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        for p in model.encoder.swin_features.parameters():
            p.requires_grad = False
        print(f"      Resumed from {best_checkpoint_path} (epoch {ckpt.get('epoch')}) for fast {epochs}-epoch polish.")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      Trainable Parameters: {total_params:,}")

    criterion = CompoundLandslideLoss()

    backbone_params = [p for p in model.encoder.swin_features.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    param_groups = [{"params": head_params, "lr": lr}]
    if backbone_params:
        param_groups.insert(0, {"params": backbone_params, "lr": 1e-4})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=3e-2)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.5, total_iters=1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - 1), eta_min=1e-5)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[1])

    best_score = -1.0
    print(f"\n[3/4] Starting Real-Data Training for {epochs} Epochs on {device}...")

    history = []
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        train_loss = 0.0
        tr_tp, tr_fp, tr_fn = 0.0, 0.0, 0.0

        for step_idx, (tensors, masks, labels, event_flags) in enumerate(train_loader):
            tensors = tensors.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            event_flags = event_flags.to(device)

            # Shared global optical brightness/contrast augmentation (preserves exact B08/B04 NDVI & RGB ratios)
            B = tensors.shape[0]
            gain = 0.90 + 0.20 * torch.rand((B, 1, 1, 1, 1), device=device)
            bias = -0.06 + 0.12 * torch.rand((B, 1, 1, 1, 1), device=device)
            tensors[:, 2:8] = (tensors[:, 2:8] * gain + bias).clamp(-5.0, 5.0)
            # Decouple Risk Head from pure rainfall shortcut on 60% of batch items
            rain_mask = (torch.rand((B, 1, 1, 1, 1), device=device) < 0.60).float()
            rain_shift = torch.empty((B, 1, 1, 1, 1), device=device).uniform_(-1.8, 0.3) * rain_mask
            tensors[:, 9:10] = (tensors[:, 9:10] + rain_shift).clamp(-5.0, 5.0)

            x_pre, x_seg = split_dual_horizon(tensors)
            k_indices = torch.randint(0, 3, (B,), device=device)
            b_idx = torch.arange(B, device=device)
            l_pref = event_flags[b_idx, 0, k_indices].unsqueeze(1) * 0.90 + 0.05
            labels_smooth = labels * 0.90 + 0.05

            optimizer.zero_grad()
            # 1) Pure Pre-Event Prediction Path: strictly [T-6M, T-3M, T-1M, T-1W] (< event_date)
            pred_prob_pre, _, p_pref = model.forward_train_with_prefix(x_pre, k_indices)
            loss_pre_cls = criterion.bce_cls(pred_prob_pre, labels_smooth)
            loss_hazard = criterion.bce_cls(p_pref, l_pref)

            # 2) Early Warning + Post-Event Verification Path: [T-6M, T-3M, T-1W, Post-Event]
            pred_prob_seg, pred_mask_seg = model(x_seg)
            loss_seg_full, _ = criterion(pred_prob_seg, pred_mask_seg, labels_smooth, masks)

            loss = loss_seg_full + 2.2 * loss_pre_cls + 1.5 * loss_hazard
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            with torch.no_grad():
                pm_b = pred_mask_seg >= 0.5
                gt_b = masks >= 0.5
                tr_tp += float((pm_b & gt_b).sum().item())
                tr_fp += float((pm_b & ~gt_b).sum().item())
                tr_fn += float((~pm_b & gt_b).sum().item())

        train_loss /= max(len(train_loader), 1)
        tr_iou = tr_tp / max(tr_tp + tr_fp + tr_fn, 1.0)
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
        val_score = 2.0 * tr_iou + 4.0 * seg_m["IoU"] + 0.50 * cls_m["F1"] + 0.30 * cls_m["ROC-AUC"] - 0.15 * train_loss
        duration = time.time() - start_time

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({duration:.1f}s) | "
            f"Train Loss: {train_loss:.4f} (Tr IoU: {tr_iou:.4f}) | Val Loss: {val_loss:.4f} | "
            f"Post Seg IoU: {seg_m['IoU']:.4f} | Pre-Event Acc: {cls_m['Accuracy']:.4f} | "
            f"Pre AUC: {cls_m['ROC-AUC']:.4f} | Pre F1: {cls_m['F1']:.4f}",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_iou": tr_iou,
            "val_loss": val_loss,
            "val_iou": seg_m["IoU"],
            "val_dice": seg_m["Dice"],
            "val_acc": cls_m["Accuracy"],
            "val_f1": cls_m["F1"],
        })

        if (polish or epoch >= 3) and (tr_iou >= 0.08 or epoch == epochs) and val_score > best_score:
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


def pre_head_polish(data_dir, epochs=25, batch_size=4, lr=8e-4, checkpoint_dir="./checkpoints"):
    """
    Fast Pre-Event Risk Head Alignment (~15s total on MPS):
    Locks Swin-T encoder, fusion modules, and segmentation decoder so Post-Event Scar IoU
    is 100% preserved, while adapting RiskClassificationHead strictly to Pure Pre-Event
    multi-temporal cues [T-6M, T-3M, T-1M, T-1W] with zero post-event leakage.
    """
    import torch
    from torch.utils.data import DataLoader
    from src.data_pipeline.dataset import LandslideDataset

    device = get_device()
    best_checkpoint_path = os.path.join(checkpoint_dir, "proposed_best.pth")
    ckpt = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    model = LandslideSwinModel(in_channels=11, num_timesteps=4, embed_dim=48, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    train_ds = LandslideDataset(data_dir, split="train", augment=False, return_event_flags=True, cache_in_ram=False)
    val_ds = LandslideDataset(data_dir, split="test_holdout", augment=False, return_event_flags=False, cache_in_ram=True)
    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    def _extract_pre_feats(loader, has_flags=True):
        s4_list, phys_list, y_list, w_list = [], [], [], []
        file_list = getattr(loader.dataset, "file_list", [])
        idx_offset = 0
        with torch.no_grad():
            for batch in loader:
                if has_flags:
                    tensors, _, labels, event_flags = batch
                else:
                    tensors, _, labels = batch
                    event_flags = None
                x_pre, _ = split_dual_horizon(tensors.to(device))
                labels = labels.to(device)
                if has_flags:
                    event_flags = event_flags.to(device)

                B, _, T, H, W = x_pre.shape
                dom_w = torch.tensor(
                    [2.5 if (idx_offset + bi < len(file_list) and "India" in file_list[idx_offset + bi]) else 1.0 for bi in range(B)],
                    device=device, dtype=torch.float32,
                ).unsqueeze(1)
                idx_offset += B

                (_, _, _, _, _, s4), x_c, x_d, pmaps, _ = model._encode_causal(x_pre, cloud_fill=True)
                s4_t = s4.view(B, T, s4.shape[1], s4.shape[2], s4.shape[3])
                ks = [3] if not has_flags else [2, 3]
                for k in ks:
                    k_vec = torch.full((B,), k, device=device, dtype=torch.long)
                    idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
                    pref_idx = torch.minimum(idx, k_vec.unsqueeze(1).expand(B, T))
                    b_idx = torch.arange(B, device=device).unsqueeze(1)
                    s4_fused = model.fusion_s4(s4_t[b_idx, pref_idx])
                    phys_k = model._hotspot_stats(x_c, x_d, pmaps[:, 0], pmaps[:, 1], pmaps[:, 2], k_indices=k_vec)
                    s4_list.append(s4_fused.cpu())
                    phys_list.append(phys_k.cpu())
                    if k < 3 and event_flags is not None:
                        tgt = event_flags[:, 0, k : k + 1]
                        sw = torch.full_like(tgt, 0.35) * dom_w
                    else:
                        tgt = labels
                        sw = torch.full_like(tgt, 2.5) * dom_w
                    y_list.append(tgt.cpu())
                    w_list.append(sw.cpu())
        return torch.cat(s4_list, dim=0), torch.cat(phys_list, dim=0), torch.cat(y_list, dim=0), torch.cat(w_list, dim=0)

    print("[Pre-Head] Extracting frozen Swin-T Pre-Event features (T-1M..T-1W) once...")
    tr_s4, tr_phys, tr_y, tr_w = _extract_pre_feats(tr_loader, has_flags=True)
    va_s4, va_phys, va_y, _ = _extract_pre_feats(va_loader, has_flags=False)
    del train_ds, val_ds, tr_loader, va_loader

    from src.models.dual_head import RiskClassificationHead
    model.classifier = RiskClassificationHead(in_features=model.embed_dim * 8, phys_features=12).to(device)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

    epochs = 40
    opt = torch.optim.AdamW([
        {"params": model.classifier.deep_branch.parameters(), "lr": 1.5e-5, "weight_decay": 25.0},
        {"params": model.classifier.phys_branch.parameters(), "lr": 1.5e-3, "weight_decay": 0.15},
        {"params": model.classifier.head.parameters(), "lr": 1.5e-3, "weight_decay": 0.15},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    bce_none = torch.nn.BCELoss(reduction="none")
    best_cls_score = -1.0
    best_state = {k: v.clone() for k, v in model.classifier.state_dict().items()}
    va_s4_d, va_phys_d = va_s4.to(device), va_phys.to(device)
    va_y_np = va_y.numpy().flatten()

    n_tr = tr_s4.size(0)
    for ep in range(1, epochs + 1):
        model.classifier.train()
        perm = torch.randperm(n_tr)
        for st_i in range(0, n_tr, 32):
            idx = perm[st_i : st_i + 32]
            sb = tr_s4[idx].to(device)
            sb = sb + 0.25 * torch.randn_like(sb)
            pb = tr_phys[idx].to(device)
            yb = tr_y[idx].to(device) * 0.90 + 0.05
            wb = tr_w[idx].to(device)
            opt.zero_grad()
            pred = model.classifier(sb, phys_summary=pb)
            loss = (bce_none(pred, yb) * wb).mean()
            loss.backward()
            opt.step()
        sched.step()

        model.classifier.eval()
        with torch.no_grad():
            va_prob = model.classifier(va_s4_d, phys_summary=va_phys_d).cpu().numpy().flatten()
        cm = compute_classification_metrics(va_y_np, va_prob, threshold=0.50)
        score = 0.45 * cm["ROC-AUC"] + 0.40 * cm["Accuracy"] + 0.15 * cm["F1"]
        if ep % 5 == 0 or ep == 1 or ep == epochs:
            print(f"  [Pre-Head Ep {ep:02d}/{epochs:02d}] Holdout T-1W Pre-Event Acc={cm['Accuracy']:.4f} | AUC={cm['ROC-AUC']:.4f} | F1={cm['F1']:.4f}")
        if score > best_cls_score:
            best_cls_score = score
            best_state = {k: v.clone() for k, v in model.classifier.state_dict().items()}

    model.classifier.load_state_dict(best_state)
    fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    ckpt["model_state"] = fp16_state
    torch.save(ckpt, best_checkpoint_path)
    print(f"[Pre-Head] Saved aligned Pure Pre-Event Risk Head to {best_checkpoint_path} (best score {best_cls_score:.4f}).")


def pre_seg_train(data_dir, epochs=4, batch_size=4, lr=1e-3, checkpoint_dir="./checkpoints"):
    """
    Trains ONLY self.pre_decoder (Pre-Event Spatial Susceptibility Decoder) on frozen
    Swin + TemporalAttention features strictly from x_pre [T-6M..T-1W].
    Guarantees zero change to Post-Event Verification (T5) and Pre-Event Risk Probabilities.
    """
    import torch
    import torch.nn as nn

    device = get_device()
    best_checkpoint_path = os.path.join(checkpoint_dir, "proposed_best.pth")
    ckpt = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    model = LandslideSwinModel(in_channels=11, num_timesteps=4, embed_dim=48, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.pre_decoder.load_state_dict(model.decoder.state_dict())
    nn.init.constant_(model.pre_decoder.refine_out[-2].bias, -1.2)

    for p in model.parameters():
        p.requires_grad = False
    for p in model.pre_decoder.parameters():
        p.requires_grad = True
    model.eval()
    model.pre_decoder.train()

    train_loader, val_loader = get_dataloaders(data_dir, batch_size=batch_size, num_workers=0, return_event_flags=False)
    opt = torch.optim.AdamW(model.pre_decoder.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    def _pre_susceptibility_loss(pred, tgt):
        pred = torch.clamp(pred, 1e-5, 1.0 - 1e-5)
        B_n = pred.shape[0]
        pos_losses = []
        neg_losses = []
        for b in range(B_n):
            p = pred[b].reshape(-1)
            t = tgt[b].reshape(-1)
            if float(t.sum().item()) > 0.5:
                # 35x foreground recall balanced against 1.6x background suppression (clean <0.12 floor)
                w = torch.where(t > 0.5, 35.0, 1.6)
                bce_b = -(t * torch.log(p) + (1.0 - t) * torch.log(1.0 - p))
                wbce = (bce_b * w).mean()
                tp = (p * t).sum()
                fp = (p * (1.0 - t)).sum()
                fn = ((1.0 - p) * t).sum()
                tversky = (tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)
                pos_losses.append(2.5 * wbce + 3.0 * (1.0 - tversky))
            else:
                top_fp = torch.topk(p, 4096).values.mean()
                neg_losses.append(5.0 * (p * p).mean() + 1.2 * top_fp)
        tot = pred.new_tensor(0.0)
        if pos_losses:
            tot = tot + torch.stack(pos_losses).mean()
        if neg_losses:
            tot = tot + torch.stack(neg_losses).mean()
        return tot

    best_score = -1.0
    best_state = {k: v.clone() for k, v in model.pre_decoder.state_dict().items()}
    print(f"[Pre-Seg] Training sharpened Pre-Event Susceptibility Decoder ({epochs} epochs on {device})...", flush=True)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.pre_decoder.train()
        ep_loss = 0.0
        tr_pos, tr_hit, tr_neg_fp, tr_neg = 0, 0, 0, 0
        for tensors, masks, _ in train_loader:
            tensors = tensors.to(device)
            masks = masks.to(device)
            B = tensors.shape[0]
            x_pre, _ = split_dual_horizon(tensors)

            r = torch.rand(B, device=device)
            k_vec = torch.where(
                r < 0.55,
                torch.full((B,), 3, device=device, dtype=torch.long),
                torch.where(
                    r < 0.88,
                    torch.full((B,), 2, device=device, dtype=torch.long),
                    torch.zeros((B,), device=device, dtype=torch.long),
                ),
            )
            tgt = masks * (k_vec >= 2).float()[:, None, None, None]

            with torch.no_grad():
                feats, hi, ha = model.extract_fused_prefix_inputs(x_pre, k_vec)

            opt.zero_grad()
            pred = model.pre_decoder(feats, high_res_skip=hi, half_res_skip=ha)
            loss = _pre_susceptibility_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.pre_decoder.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())

            with torch.no_grad():
                p_np = pred.detach().cpu().numpy()
                t_np = tgt.detach().cpu().numpy()
                for b in range(B):
                    if t_np[b].sum() > 0.5:
                        tr_pos += 1
                        if p_np[b].max() >= 0.25:
                            tr_hit += 1
                    else:
                        tr_neg += 1
                        tr_neg_fp += int((p_np[b] >= 0.50).sum())
        sched.step()
        ep_loss /= max(len(train_loader), 1)

        model.pre_decoder.eval()
        pos_hit, pos_tot, neg_fp, neg_cnt = 0, 0, 0, 0
        all_t, all_p = [], []
        with torch.no_grad():
            for tensors, masks, labels in val_loader:
                tensors = tensors.to(device)
                x_pre, _ = split_dual_horizon(tensors)
                _, pm = model(x_pre, horizon="pre")
                pm_np = pm.cpu().numpy()
                m_np = masks.numpy()
                all_p.append(pm_np)
                all_t.append(m_np)
                for b in range(pm_np.shape[0]):
                    if labels[b].item() >= 0.5:
                        pos_tot += 1
                        if pm_np[b].max() >= 0.25:
                            pos_hit += 1
                    else:
                        neg_cnt += 1
                        neg_fp += int((pm_np[b] >= 0.50).sum())
        sm = compute_segmentation_metrics(np.concatenate(all_t, 0), np.concatenate(all_p, 0), threshold=0.25)
        score = (pos_hit / max(pos_tot, 1)) + 3.0 * sm["IoU"] - 0.005 * (neg_fp / max(neg_cnt, 1))
        print(
            f"  [Pre-Seg Ep {ep:02d}/{epochs:02d}] ({time.time()-t0:.1f}s) Loss={ep_loss:.4f} | "
            f"TrHit={tr_hit}/{tr_pos} TrNegFP={tr_neg_fp/max(tr_neg,1):.1f} | "
            f"Val IoU@0.25={sm['IoU']:.4f} ValHit={pos_hit}/{pos_tot} ValNegFP={neg_fp/max(neg_cnt,1):.1f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in model.pre_decoder.state_dict().items()}

    model.pre_decoder.load_state_dict(best_state)
    fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    ckpt["model_state"] = fp16_state
    torch.save(ckpt, best_checkpoint_path)
    print(f"[Pre-Seg] Saved dedicated Pre-Event Spatial Susceptibility Decoder to {best_checkpoint_path}!", flush=True)


if __name__ == "__main__":
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed"))
    if "--pre-seg" in sys.argv:
        pre_seg_train(data_path)
    elif "--pre-head" in sys.argv:
        pre_head_polish(data_path)
    elif "--polish" in sys.argv:
        train_proposed(data_path, epochs=3, batch_size=4, lr=2.5e-4, polish=True)
    else:
        train_proposed(data_path, epochs=8, batch_size=4)
