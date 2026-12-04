"""
Dual-Head Prediction and Segmentation Decoders
As specified in Section 5.7 of the project synopsis:
1. Risk Classification Head: Global average pooling + Dense layers -> Landslide Risk Probability P in [0, 1]
2. Segmentation Decoder: Feature pyramid decoder with multi-scale skip connections -> Binary hazard mask (256x256)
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
    class RiskClassificationHead(nn.Module):
        """Outputs scalar Landslide Risk Probability P in [0, 1]."""
        def __init__(self, in_features=384):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            # x shape: (B, in_features, H_low, W_low)
            pooled = self.pool(x).view(x.size(0), -1)
            return self.fc(pooled)

    class ConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            num_g = min(8, out_ch)
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_g, out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_g, out_ch),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            return self.block(x)

    class FeaturePyramidSegmentationDecoder(nn.Module):
        """
        U-Net style Feature Pyramid Decoder that takes multi-scale hierarchical feature maps
        and reconstructs high-resolution pixel-level hazard mask (B, 1, 256, 256).
        """
        def __init__(self, feature_dims=[48, 96, 192, 384]):
            super().__init__()
            d1, d2, d3, d4 = feature_dims

            # Upsampling & skip connection combination
            self.up3 = nn.ConvTranspose2d(d4, d3, kernel_size=2, stride=2)   # 8x8 -> 16x16
            self.conv3 = ConvBlock(d3 + d3, d3)

            self.up2 = nn.ConvTranspose2d(d3, d2, kernel_size=2, stride=2)   # 16x16 -> 32x32
            self.conv2 = ConvBlock(d2 + d2, d2)

            self.up1 = nn.ConvTranspose2d(d2, d1, kernel_size=2, stride=2)   # 32x32 -> 64x64
            self.conv1 = ConvBlock(d1 + d1, d1)

            # Final 4x upsampling from 64x64 to 256x256 fused with high-res 256x256 stem
            self.up_final = nn.Sequential(
                nn.ConvTranspose2d(d1, d1 // 2, kernel_size=2, stride=2),  # 64x64 -> 128x128
                nn.GroupNorm(min(8, d1 // 2), d1 // 2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(d1 // 2, 16, kernel_size=2, stride=2),   # 128x128 -> 256x256
                nn.GroupNorm(4, 16),
                nn.ReLU(inplace=True),
            )
            self.refine_out = nn.Sequential(
                nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid(),
            )

        def forward(self, features, high_res_skip=None):
            # features: [s1 (64x64), s2 (32x32), s3 (16x16), s4 (8x8)]
            s1, s2, s3, s4 = features

            x3 = self.up3(s4)
            x3 = self.conv3(torch.cat([x3, s3], dim=1))

            x2 = self.up2(x3)
            x2 = self.conv2(torch.cat([x2, s2], dim=1))

            x1 = self.up1(x2)
            x1 = self.conv1(torch.cat([x1, s1], dim=1))

            up = self.up_final(x1)
            if high_res_skip is None:
                high_res_skip = torch.zeros_like(up)
            mask = self.refine_out(torch.cat([up, high_res_skip], dim=1))
            return mask
else:
    class RiskClassificationHead:
        pass
    class FeaturePyramidSegmentationDecoder:
        pass
