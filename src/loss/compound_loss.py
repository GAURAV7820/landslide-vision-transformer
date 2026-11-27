"""
Compound Loss Function: Joint Focal Loss and Dice Loss
As formulated in Section 5.8 of the project synopsis:
L_seg = 0.5 * L_Focal + 0.5 * L_Dice
Resolves severe spatial pixel class imbalance (landslides occupy <2% of mountainous catchments)
and enforces tight scar boundary delineation.
"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

if TORCH_AVAILABLE:
    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.75, gamma=2.0, eps=1e-7):
            """
            Focal Loss to down-weight easy background non-landslide pixels.
            """
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.eps = eps

        def forward(self, pred, target):
            # pred: [B, 1, H, W] in [0, 1]
            pred = torch.clamp(pred, self.eps, 1.0 - self.eps)
            pt = torch.where(target == 1, pred, 1.0 - pred)
            alpha_factor = torch.where(target == 1, self.alpha, 1.0 - self.alpha)
            loss = -alpha_factor * ((1.0 - pt) ** self.gamma) * torch.log(pt)
            return loss.mean()

    class DiceLoss(nn.Module):
        def __init__(self, smooth=1e-6):
            """
            Dice Loss to optimize overlap of small irregular landslide scar boundaries.
            """
            super().__init__()
            self.smooth = smooth

        def forward(self, pred, target):
            # pred: [B, 1, H, W]
            pred_flat = pred.contiguous().view(-1)
            target_flat = target.contiguous().view(-1)

            intersection = (pred_flat * target_flat).sum()
            dice = (2.0 * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
            return 1.0 - dice

    class CompoundLandslideLoss(nn.Module):
        def __init__(self, focal_weight=0.5, dice_weight=0.5, cls_weight=1.0):
            super().__init__()
            self.focal_weight = focal_weight
            self.dice_weight = dice_weight
            self.cls_weight = cls_weight

            self.focal_loss = FocalLoss()
            self.dice_loss = DiceLoss()
            self.bce_cls = nn.BCELoss()

        def forward(self, pred_prob, pred_mask, true_label, true_mask):
            """
            Computes joint segmentation and risk classification loss.
            """
            # 1. Segmentation Compound Loss
            l_focal = self.focal_loss(pred_mask, true_mask)
            l_dice = self.dice_loss(pred_mask, true_mask)
            l_seg = self.focal_weight * l_focal + self.dice_weight * l_dice

            # 2. Risk Probability Classification Loss
            l_cls = self.bce_cls(pred_prob, true_label)

            # Combined total loss
            l_total = l_seg + self.cls_weight * l_cls

            return l_total, {
                "total_loss": float(l_total.item()),
                "focal_loss": float(l_focal.item()),
                "dice_loss": float(l_dice.item()),
                "cls_loss": float(l_cls.item())
            }
else:
    class CompoundLandslideLoss:
        pass
