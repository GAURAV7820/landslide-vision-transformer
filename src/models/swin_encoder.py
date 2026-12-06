"""
Multi-Temporal Swin Transformer Spatial Feature Encoder
Integrates ImageNet-1K Pretrained Swin-Tiny (`swin_t`, Stages 3-4 trainable) with a
hierarchical Residual Physics Stem (256x256 -> 128x128 -> 64x64 -> 32x32 -> 16x16)
so SAR (VV/VH), Slope, DEM, Rain, and dNDVI/dNDWI guide boundary delineation directly.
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
    def _res_down_block(in_ch, out_ch, stride=2):
        groups = min(8, out_ch)
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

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

            # Multi-scale Residual Physics Pyramid (SAR, dVV, dNDVI, Slope, DEM, Rainfall)
            self.high_res_stem = _res_down_block(in_channels, 32, stride=1)  # 256x256
            self.half_res_stem = _res_down_block(32, 32, stride=2)           # 128x128
            self.phys_s1 = _res_down_block(32, 96, stride=2)                 # 64x64
            self.phys_s2 = _res_down_block(96, 192, stride=2)                # 32x32
            self.phys_s3 = _res_down_block(192, 384, stride=2)               # 16x16

            if pretrained:
                try:
                    swin = tv_models.swin_t(weights=tv_models.Swin_T_Weights.DEFAULT)
                except Exception:
                    swin = tv_models.swin_t(weights=None)
            else:
                swin = tv_models.swin_t(weights=None)

            self.swin_features = swin.features
            # Freeze ImageNet-1K Stages 1-3 for general texture priors & 2x MPS speed; fine-tune Stage 4 + Residual Physics Pyramid
            for p in self.swin_features[:6].parameters():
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
            s0_out = self.high_res_stem(x)       # (B_T, 32, 256, 256)
            s_half_out = self.half_res_stem(s0_out)  # (B_T, 32, 128, 128)
            p1 = self.phys_s1(s_half_out)        # (B_T, 96, 64, 64)
            p2 = self.phys_s2(p1)                # (B_T, 192, 32, 32)
            p3 = self.phys_s3(p2)                # (B_T, 384, 16, 16)

            # Extract Sentinel-2 RGB [B04, B03, B02] -> physical [0, 1] -> ImageNet normalization
            rgb = torch.stack([x[:, 4], x[:, 3], x[:, 2]], dim=1) * 0.15 + 0.15
            rgb = (rgb.clamp(0.0, 1.0) - self.img_mean) / self.img_std

            # Frozen Pretrained Swin-T Stages 1-3
            with torch.no_grad():
                z1_rgb = self.swin_features[1](self.swin_features[0](rgb))          # (B_T, 64, 64, 96)
                z2_rgb = self.swin_features[3](self.swin_features[2](z1_rgb))       # (B_T, 32, 32, 192)
                z3_rgb = self.swin_features[5](self.swin_features[4](z2_rgb))       # (B_T, 16, 16, 384)

            # Inject multi-modal SAR/Slope/DEM/dNDVI into Stages 1-3 + fine-tune Swin Stage 4
            z1 = z1_rgb + p1.permute(0, 2, 3, 1)
            z2 = z2_rgb + p2.permute(0, 2, 3, 1)
            z3 = z3_rgb + p3.permute(0, 2, 3, 1)
            z4 = self.swin_features[7](self.swin_features[6](z3))

            s1_out = self.proj_s1(z1.permute(0, 3, 1, 2).contiguous())
            s2_out = self.proj_s2(z2.permute(0, 3, 1, 2).contiguous())
            s3_out = self.proj_s3(z3.permute(0, 3, 1, 2).contiguous())
            s4_out = self.proj_s4(z4.permute(0, 3, 1, 2).contiguous())

            return [s0_out, s_half_out, s1_out, s2_out, s3_out, s4_out]
else:
    class MultiTemporalSwinEncoder:
        pass
