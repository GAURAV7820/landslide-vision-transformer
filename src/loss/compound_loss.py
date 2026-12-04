"""
Compound Loss Function: Joint Focal Loss + Positive-Sample Dice Loss + Risk Classification BCE
Resolves severe spatial pixel class imbalance (landslides occupy <2% of mountainous catchments)
and enforces tight scar boundary delineation without negative-patch Dice collapse.
"""
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

if TORCH_AVAILABLE:
    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.80, gamma=2.0, eps=1e-6):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.eps = eps

        def forward(self, pred, target):
            pred = torch.clamp(pred, self.eps, 1.0 - self.eps)
            pt = torch.where(target > 0.5, pred, 1.0 - pred)
            alpha_factor = torch.where(target > 0.5, self.alpha, 1.0 - self.alpha)
            loss = -alpha_factor * ((1.0 - pt) ** self.gamma) * torch.log(pt)
            return loss.mean()

    class DiceLoss(nn.Module):
        def __init__(self, smooth=1.0):
            super().__init__()
            self.smooth = smooth

        def forward(self, pred, target):
            # Compute per-sample Dice over batches with positive landslide scars, plus mild L1 penalty on negatives
            B = pred.shape[0]
            losses = []
            for b in range(B):
                p = pred[b].reshape(-1)
                t = target[b].reshape(-1)
                t_sum = t.sum()
                if t_sum > 0.5:
                    inter = (p * t).sum()
                    dice = (2.0 * inter + self.smooth) / (p.sum() + t_sum + self.smooth)
                    losses.append(1.0 - dice)
                else:
                    losses.append(p.mean())
            return torch.stack(losses).mean()

    class CompoundLandslideLoss(nn.Module):
        def __init__(self, focal_weight=15.0, dice_weight=1.5, cls_weight=1.0):
            super().__init__()
            self.focal_weight = focal_weight
            self.dice_weight = dice_weight
            self.cls_weight = cls_weight

            self.focal_loss = FocalLoss(alpha=0.80, gamma=2.0)
            self.dice_loss = DiceLoss(smooth=1.0)
            self.bce_cls = nn.BCELoss()

        def forward(self, pred_prob, pred_mask, true_label, true_mask):
            l_focal = self.focal_loss(pred_mask, true_mask)
            l_dice = self.dice_loss(pred_mask, true_mask)
            l_seg = self.focal_weight * l_focal + self.dice_weight * l_dice
            l_cls = self.bce_cls(pred_prob, true_label)
            l_total = l_seg + self.cls_weight * l_cls

            return l_total, {
                "total_loss": float(l_total.item()),
                "focal_loss": float(l_focal.item()),
                "dice_loss": float(l_dice.item()),
                "cls_loss": float(l_cls.item()),
            }
else:
    class CompoundLandslideLoss:
        pass
