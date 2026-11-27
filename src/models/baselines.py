"""
Baseline Model Architecture: Multi-Temporal 3D-CNN / Multi-Temporal U-Net
Serves as the benchmark for Objective 4 in the project synopsis.
Takes input tensor: (B, C, T, H, W) = (B, 11, 4, 256, 256)
Outputs:
- risk_prob: (B, 1) in [0, 1]
- seg_mask: (B, 1, 256, 256) in [0, 1]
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
    class DoubleConv2D(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            return self.net(x)

    class MultiTemporalUNetBaseline(nn.Module):
        def __init__(self, in_channels=11, num_timesteps=4, base_features=24):
            """
            Multi-Temporal Baseline combining 3D temporal aggregation with 2D U-Net backbone.
            """
            super().__init__()
            self.in_channels = in_channels
            self.num_timesteps = num_timesteps

            # 3D Spatio-Temporal Feature Extractor (collapses T=4 dimension)
            # Input: (B, C, T, H, W)
            self.temporal_conv = nn.Sequential(
                nn.Conv3d(in_channels, base_features, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
                nn.BatchNorm3d(base_features),
                nn.ReLU(inplace=True),
                nn.Conv3d(base_features, base_features, kernel_size=(num_timesteps, 3, 3), padding=(0, 1, 1)),
                nn.BatchNorm3d(base_features),
                nn.ReLU(inplace=True)
            )

            # U-Net Encoder Stages (2D)
            self.enc1 = DoubleConv2D(base_features, base_features)
            self.pool1 = nn.MaxPool2d(2)

            self.enc2 = DoubleConv2D(base_features, base_features * 2)
            self.pool2 = nn.MaxPool2d(2)

            self.enc3 = DoubleConv2D(base_features * 2, base_features * 4)
            self.pool3 = nn.MaxPool2d(2)

            # Bottleneck
            self.bottleneck = DoubleConv2D(base_features * 4, base_features * 8)

            # Classification Head (Risk probability P in [0, 1])
            self.global_pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(
                nn.Linear(base_features * 8, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )

            # Segmentation Decoder Stages (2D with skip connections)
            self.up3 = nn.ConvTranspose2d(base_features * 8, base_features * 4, kernel_size=2, stride=2)
            self.dec3 = DoubleConv2D(base_features * 8, base_features * 4)

            self.up2 = nn.ConvTranspose2d(base_features * 4, base_features * 2, kernel_size=2, stride=2)
            self.dec2 = DoubleConv2D(base_features * 4, base_features * 2)

            self.up1 = nn.ConvTranspose2d(base_features * 2, base_features, kernel_size=2, stride=2)
            self.dec1 = DoubleConv2D(base_features * 2, base_features)

            self.final_seg = nn.Sequential(
                nn.Conv2d(base_features, 1, kernel_size=1),
                nn.Sigmoid()
            )

        def forward(self, x):
            # x shape: (B, C, T, H, W)
            # Collapse temporal axis: (B, C, T, H, W) -> (B, base_features, 1, H, W) -> (B, base_features, H, W)
            t_feat = self.temporal_conv(x)
            t_feat = t_feat.squeeze(2)

            # Encoder
            e1 = self.enc1(t_feat)
            e2 = self.enc2(self.pool1(e1))
            e3 = self.enc3(self.pool2(e2))
            b = self.bottleneck(self.pool3(e3))

            # Classification Head
            pooled = self.global_pool(b).view(b.size(0), -1)
            risk_prob = self.classifier(pooled)

            # Segmentation Decoder
            d3 = self.up3(b)
            d3 = self.dec3(torch.cat([d3, e3], dim=1))

            d2 = self.up2(d3)
            d2 = self.dec2(torch.cat([d2, e2], dim=1))

            d1 = self.up1(d2)
            d1 = self.dec1(torch.cat([d1, e1], dim=1))

            seg_mask = self.final_seg(d1)

            return risk_prob, seg_mask
else:
    class MultiTemporalUNetBaseline:
        pass
