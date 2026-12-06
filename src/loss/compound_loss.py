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
        """Precision-balanced Tversky/Dice loss (suppresses false-positive riverbed/bare-soil washout)."""
        def __init__(self, smooth=1.0, alpha_fp=0.58, beta_fn=0.42):
            super().__init__()
            self.smooth = smooth
            self.alpha_fp = alpha_fp
            self.beta_fn = beta_fn

        def forward(self, pred, target):
            B = pred.shape[0]
            losses = []
            for b in range(B):
                p = pred[b].reshape(-1)
                t = target[b].reshape(-1)
                t_sum = t.sum()
                if t_sum > 0.5:
                    tp = (p * t).sum()
                    fp = (p * (1.0 - t)).sum()
                    fn = ((1.0 - p) * t).sum()
                    tversky = (tp + self.smooth) / (tp + self.alpha_fp * fp + self.beta_fn * fn + self.smooth)
                    bg_hard_fp = torch.topk(p * (1.0 - t), min(2048, p.numel())).values.mean()
                    losses.append((1.0 - tversky) + 0.30 * bg_hard_fp)
                else:
                    # Top-K false-positive suppression so meandering river FPs on negative tiles match positive loss scale
                    top_fp = torch.topk(p, min(4096, p.numel())).values.mean()
                    losses.append(0.60 * top_fp + 0.25 * p.max())
            return torch.stack(losses).mean()

    class CompoundLandslideLoss(nn.Module):
        def __init__(self, focal_weight=6.0, dice_weight=4.0, cls_weight=2.0):
            super().__init__()
            self.focal_weight = focal_weight
            self.dice_weight = dice_weight
            self.cls_weight = cls_weight

            self.focal_loss = FocalLoss(alpha=0.80, gamma=2.0)
            self.dice_loss = DiceLoss(smooth=1.0, alpha_fp=0.58, beta_fn=0.42)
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
