"""
Dual-Head Prediction and Segmentation Decoders
As specified in Section 5.7 of the project synopsis:
1. Risk Classification Head: Global average pooling + Dense layers -> Landslide Risk Probability P in [0, 1]
2. Segmentation Decoder: Feature pyramid decoder with multi-scale skip connections -> Binary hazard mask (256x256)
"""
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

if TORCH_AVAILABLE:
    class _GatedTerrainExpertHead(nn.Module):
        """Single Terrain-Conditioned Multi-Expert Risk Head combining standardized/contrast physics with damped deep features."""

        def __init__(self, in_features=384, phys_features=17, n_experts=4, deep_scale=0.10):
            super().__init__()
            self.phys_features = phys_features
            self.deep_scale = deep_scale
            self.ln_p = nn.LayerNorm(12)
            self.deep_net = nn.Sequential(
                nn.LayerNorm(in_features * 2),
                nn.Dropout(0.5),
                nn.Linear(in_features * 2, 16),
                nn.GELU(),
            )
            self.phys_net = nn.Sequential(
                nn.Linear(phys_features + 12, 32),
                nn.GELU(),
                nn.Dropout(0.2),
            )
            self.gate = nn.Sequential(
                nn.Linear(12, 16),
                nn.GELU(),
                nn.Linear(16, n_experts),
            )
            self.experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(48, 16),
                    nn.GELU(),
                    nn.Linear(16, 1),
                )
                for _ in range(n_experts)
            ])

        def forward(self, deep_cat, phys_raw, phys_norm):
            pf = self.phys_net(torch.cat([phys_norm, self.ln_p(phys_raw[:, :12])], dim=1))
            df = self.deep_net(deep_cat) * self.deep_scale
            z = torch.cat([pf, df], dim=1)
            g = torch.softmax(self.gate(phys_norm[:, :12]), dim=1)
            logits = torch.cat([exp(z) for exp in self.experts], dim=1)
            return torch.sigmoid((g * logits).sum(dim=1, keepdim=True))


    class RiskClassificationHead(nn.Module):
        """Outputs calibrated Landslide Risk Probability P in [0, 1] using terrain-gated multi-expert ensemble."""

        def __init__(self, in_features=384, phys_features=17, n_experts=4, n_ensemble=3, deep_scale=0.10):
            super().__init__()
            self.phys_features = phys_features
            self.n_ensemble = n_ensemble
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.max_pool = nn.AdaptiveMaxPool2d(1)
            self.register_buffer("phys_mu", torch.zeros(1, phys_features))
            self.register_buffer("phys_sd", torch.ones(1, phys_features))
            self.subheads = nn.ModuleList([
                _GatedTerrainExpertHead(
                    in_features=in_features,
                    phys_features=phys_features,
                    n_experts=n_experts,
                    deep_scale=deep_scale,
                )
                for _ in range(n_ensemble)
            ])

        def set_normalization(self, mu, sd):
            self.phys_mu.copy_(mu.view(1, -1))
            self.phys_sd.copy_(sd.view(1, -1).clamp(min=1e-5))

        def forward(self, x, phys_summary=None):
            avg_p = self.avg_pool(x).flatten(1)
            max_p = self.max_pool(x).flatten(1)
            deep_cat = torch.cat([avg_p, max_p], dim=1)
            if phys_summary is None:
                phys_summary = x.new_zeros((x.size(0), self.phys_features))
            elif phys_summary.size(1) < self.phys_features:
                pad = x.new_zeros((phys_summary.size(0), self.phys_features - phys_summary.size(1)))
                phys_summary = torch.cat([phys_summary, pad], dim=1)
            phys_norm = (phys_summary - self.phys_mu) / self.phys_sd.clamp(min=1e-5)
            probs = torch.stack([sub(deep_cat, phys_summary, phys_norm) for sub in self.subheads], dim=0)
            return probs.mean(dim=0)

    class ConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            num_g = min(8, out_ch)
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_g, out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_g, out_ch),
                nn.GELU()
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

            # Sharp 2-stage upsampling from 64x64 -> 128x128 -> 256x256 with multi-temporal physics skips (GELU prevents dead ReLU collapse)
            self.up_128 = nn.Sequential(
                nn.ConvTranspose2d(d1, 32, kernel_size=2, stride=2),
                nn.GroupNorm(8, 32),
                nn.GELU(),
            )
            self.conv_128 = ConvBlock(64, 32)
            self.up_256 = nn.Sequential(
                nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2),
                nn.GroupNorm(8, 32),
                nn.GELU(),
            )
            self.refine_out = nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
                nn.Conv2d(16, 1, kernel_size=1),
                nn.Sigmoid(),
            )
            nn.init.constant_(self.refine_out[-2].bias, -1.5)

        def forward(self, features, high_res_skip=None, half_res_skip=None):
            # features: [s1 (64x64), s2 (32x32), s3 (16x16), s4 (8x8)]
            s1, s2, s3, s4 = features

            x3 = self.up3(s4)
            x3 = self.conv3(torch.cat([x3, s3], dim=1))

            x2 = self.up2(x3)
            x2 = self.conv2(torch.cat([x2, s2], dim=1))

            x1 = self.up1(x2)
            x1 = self.conv1(torch.cat([x1, s1], dim=1))

            x_half = self.up_128(x1)
            if half_res_skip is None:
                half_res_skip = torch.zeros_like(x_half)
            x_half = self.conv_128(torch.cat([x_half, half_res_skip], dim=1))

            up = self.up_256(x_half)
            if high_res_skip is None:
                high_res_skip = torch.zeros_like(up)
            mask = self.refine_out(torch.cat([up, high_res_skip], dim=1))
            return mask
else:
    class RiskClassificationHead:
        pass
    class FeaturePyramidSegmentationDecoder:
        pass
