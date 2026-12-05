"""
Multi-Temporal Swin Transformer Spatial Feature Encoder
Integrates ImageNet-1K Pretrained Swin-Tiny (torchvision `swin_t`) hierarchical shifted-window attention
with a multi-modal SAR/Hydrology/Slope residual adapter and 256x256 boundary preservation stem.
"""
try:
    import torch
    import torch.nn as nn
    import torchvision.models as tv_models
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

if TORCH_AVAILABLE:
    class MultiTemporalSwinEncoder(nn.Module):
        def __init__(self, in_channels=26, embed_dim=48, pretrained=True):
            """
            Args:
                in_channels: Multi-temporal + physics augmented input channels (default: 26)
                embed_dim: Projected stage base dimension [48, 96, 192, 384] for fusion & decoder
                pretrained: Load ImageNet-1K pretrained Swin-Tiny weights when available
            """
            super().__init__()
            self.in_channels = in_channels
            self.embed_dim = embed_dim

            # 256x256 high-resolution stem preserved via residual skip for sharp scar rims
            self.high_res_stem = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
                nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
            )

            # Multi-modal adapters injecting SAR (VV/VH), Slope, DEM, Rainfall & Vegetation/Water indices into Stages 1 & 2
            self.phys_s1 = nn.Sequential(
                nn.Conv2d(in_channels, 96, kernel_size=4, stride=4, bias=False),
                nn.GroupNorm(8, 96),
            )
            self.phys_s2 = nn.Sequential(
                nn.Conv2d(in_channels, 192, kernel_size=8, stride=8, bias=False),
                nn.GroupNorm(8, 192),
            )
            nn.init.constant_(self.phys_s1[1].weight, 0.25)
            nn.init.constant_(self.phys_s2[1].weight, 0.25)

            if pretrained:
                try:
                    swin = tv_models.swin_t(weights=tv_models.Swin_T_Weights.DEFAULT)
                except Exception:
                    swin = tv_models.swin_t(weights=None)
            else:
                swin = tv_models.swin_t(weights=None)

            self.swin_features = swin.features
            # Preserve ImageNet-1K low/mid-level texture filters cleanly and slash MPS activation memory
            for p in self.swin_features[:4].parameters():
                p.requires_grad = False

            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

            # Project Swin-T stages [96, 192, 384, 768] -> [embed_dim, 2*embed_dim, 4*embed_dim, 8*embed_dim]
            self.proj_s1 = nn.Sequential(nn.Conv2d(96, embed_dim, 1, bias=False), nn.GroupNorm(6, embed_dim), nn.GELU())
            self.proj_s2 = nn.Sequential(nn.Conv2d(192, embed_dim * 2, 1, bias=False), nn.GroupNorm(8, embed_dim * 2), nn.GELU())
            self.proj_s3 = nn.Sequential(nn.Conv2d(384, embed_dim * 4, 1, bias=False), nn.GroupNorm(8, embed_dim * 4), nn.GELU())
            self.proj_s4 = nn.Sequential(nn.Conv2d(768, embed_dim * 8, 1, bias=False), nn.GroupNorm(8, embed_dim * 8), nn.GELU())

        def forward(self, x):
            # x shape: (B_T, in_channels, 256, 256)
            s0_out = self.high_res_stem(x)  # (B_T, 16, 256, 256)

            # Extract Sentinel-2 RGB [B04, B03, B02] -> physical [0, 1] -> ImageNet normalization
            rgb = torch.stack([x[:, 4], x[:, 3], x[:, 2]], dim=1) * 0.15 + 0.15
            rgb = (rgb.clamp(0.0, 1.0) - self.img_mean) / self.img_std

            # Frozen Pretrained Swin-T Stages 1-2 (fast low/mid-level vision features)
            with torch.no_grad():
                z1 = self.swin_features[1](self.swin_features[0](rgb))  # (B_T, 64, 64, 96)
                z2_rgb = self.swin_features[3](self.swin_features[2](z1))  # (B_T, 32, 32, 192)

            # Inject multi-modal SAR/Slope/Rain/Indices + fine-tune Swin Stages 3-4 (25M Transformer params)
            z1_fused = z1 + self.phys_s1(x).permute(0, 2, 3, 1)
            z2 = z2_rgb + self.phys_s2(x).permute(0, 2, 3, 1)
            z3 = self.swin_features[5](self.swin_features[4](z2))
            z4 = self.swin_features[7](self.swin_features[6](z3))

            s1_out = self.proj_s1(z1_fused.permute(0, 3, 1, 2).contiguous())
            s2_out = self.proj_s2(z2.permute(0, 3, 1, 2).contiguous())
            s3_out = self.proj_s3(z3.permute(0, 3, 1, 2).contiguous())
            s4_out = self.proj_s4(z4.permute(0, 3, 1, 2).contiguous())

            return [s0_out, s1_out, s2_out, s3_out, s4_out]
else:
    class MultiTemporalSwinEncoder:
        pass
