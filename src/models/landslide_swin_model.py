"""
End-to-End Multi-Temporal Swin Transformer Architecture for Landslide Prediction & Segmentation
Unifies:
1. Multi-Temporal Swin Transformer Spatial Encoder (Shifted Windows)
2. Temporal Attention Fusion Module (Q-K-V attention across T=4 windows)
3. Dual-Head Decoders (Scalar Risk Probability + Pixel Hazard Mask)
"""
try:
    import torch
    import torch.nn as nn
    from .swin_encoder import MultiTemporalSwinEncoder
    from .temporal_fusion import TemporalAttentionFusion
    from .dual_head import RiskClassificationHead, FeaturePyramidSegmentationDecoder
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

if TORCH_AVAILABLE:
    class LandslideSwinModel(nn.Module):
        def __init__(self, in_channels=11, num_timesteps=4, embed_dim=48):
            super().__init__()
            self.in_channels = in_channels
            self.num_timesteps = num_timesteps
            self.embed_dim = embed_dim

            # 1. Swin Spatial Feature Encoder (11 raw + 11 delta + NDVI, dNDVI, NDWI, dNDWI, SAR_CR, dSAR_CR = 28 channels)
            self.encoder = MultiTemporalSwinEncoder(in_channels=in_channels * 2 + 6, embed_dim=embed_dim)

            # 2. Multi-Scale Temporal Attention Fusion Modules
            # Fuses temporal observations across each hierarchical stage
            self.fusion_s1 = TemporalAttentionFusion(embed_dim=embed_dim, num_heads=3)
            self.fusion_s2 = TemporalAttentionFusion(embed_dim=embed_dim * 2, num_heads=6)
            self.fusion_s3 = TemporalAttentionFusion(embed_dim=embed_dim * 4, num_heads=6)
            self.fusion_s4 = TemporalAttentionFusion(embed_dim=embed_dim * 8, num_heads=8)

            # 3. Dual-Head Decoders
            self.classifier = RiskClassificationHead(in_features=embed_dim * 8, phys_features=12)
            self.decoder = FeaturePyramidSegmentationDecoder(
                feature_dims=[embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
            )

        @staticmethod
        def _extract_physics_bands(x):
            """Computes zero-leakage NDVI, NDWI, SAR Dual-Pol Cross-Ratio (VH-VV), deltas, and causal summary (B, 12)."""
            b_green = (x[:, 3] * 0.15 + 0.15).clamp(min=0.0)
            b_red = (x[:, 4] * 0.15 + 0.15).clamp(min=0.0)
            b_nir = (x[:, 5] * 0.15 + 0.15).clamp(min=0.0)

            ndvi = (b_nir - b_red) / (b_nir + b_red + 1e-4)
            ndwi = (b_green - b_nir) / (b_green + b_nir + 1e-4)
            d_ndvi = ndvi - ndvi[:, 0:1]
            d_ndwi = ndwi - ndwi[:, 0:1]

            # All-weather Sentinel-1 Dual-Pol depolarization ratio & change (0 cleanly when SAR is zeroed)
            sar_cr = x[:, 1] - x[:, 0]
            d_sar_cr = sar_cr - sar_cr[:, 0:1]

            phys_maps = torch.stack([ndvi, d_ndvi, ndwi, d_ndwi, sar_cr, d_sar_cr], dim=1)  # (B, 6, T, H, W)

            x_delta = x - x[:, :, 0:1]
            phys_summary = torch.stack([
                x[:, 0, -1].mean(dim=(1, 2)),
                x[:, 1, -1].mean(dim=(1, 2)),
                x[:, 8, -1].mean(dim=(1, 2)),
                x[:, 8, -1].amax(dim=(1, 2)),
                x[:, 9, -1].mean(dim=(1, 2)),
                x[:, 9].amax(dim=(1, 2, 3)),
                x[:, 10, -1].mean(dim=(1, 2)),
                ndvi[:, -1].mean(dim=(1, 2)),
                ndwi[:, -1].mean(dim=(1, 2)),
                x_delta[:, 9, -1].mean(dim=(1, 2)),
                d_ndvi[:, -1].mean(dim=(1, 2)),
                x_delta[:, 0, -1].abs().mean(dim=(1, 2)),
            ], dim=1)
            return x_delta, phys_maps, phys_summary

        def forward(self, x, return_attention=False):
            """
            Args:
                x: Multi-temporal tensor of shape (B, C, T, H, W)
                   where C=11, T=4, H=256, W=256
                return_attention: If True, returns real learned temporal attention weights (B, T)
            Returns:
                risk_prob: (B, 1) Landslide risk probability in [0, 1]
                seg_mask:  (B, 1, 256, 256) Pixel-level failure segmentation mask in [0, 1]
                (optional) attn_weights: (B, T) Mean temporal attention across scales
            """
            B, C, T, H, W = x.shape

            # Domain-invariant causal temporal change features + physical vegetation/water/SAR indices
            x_delta, phys_maps, phys_summary = self._extract_physics_bands(x)
            x_aug = torch.cat([x, x_delta, phys_maps], dim=1)  # (B, 2*C + 6, T, H, W)

            # Permute & collapse -> (B * T, 2*C + 6, H, W) for parallel spatial encoding
            x_time = x_aug.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C * 2 + 6, H, W)

            # Pass through hierarchical Swin Encoder
            s0, s1, s2, s3, s4 = self.encoder(x_time)

            # High-res stem from latest available window & mean temporal change
            s0_t = s0.view(B, T, s0.shape[1], H, W)
            high_res_skip = s0_t[:, -1] - s0_t[:, 0] + 0.5 * s0_t[:, -1]

            # Unpack each stage back to (B, T, C_stage, H_stage, W_stage)
            s1_t = s1.view(B, T, s1.shape[1], s1.shape[2], s1.shape[3])
            s2_t = s2.view(B, T, s2.shape[1], s2.shape[2], s2.shape[3])
            s3_t = s3.view(B, T, s3.shape[1], s3.shape[2], s3.shape[3])
            s4_t = s4.view(B, T, s4.shape[1], s4.shape[2], s4.shape[3])

            # Apply Temporal Attention Fusion at each scale
            if return_attention:
                s1_fused, w1 = self.fusion_s1(s1_t, return_weights=True)
                s2_fused, w2 = self.fusion_s2(s2_t, return_weights=True)
                s3_fused, w3 = self.fusion_s3(s3_t, return_weights=True)
                s4_fused, w4 = self.fusion_s4(s4_t, return_weights=True)
                attn_avg = (w1 + w2 + w3 + w4) / 4.0
                attn_avg = attn_avg / (attn_avg.sum(dim=-1, keepdim=True) + 1e-8)
            else:
                s1_fused = self.fusion_s1(s1_t)
                s2_fused = self.fusion_s2(s2_t)
                s3_fused = self.fusion_s3(s3_t)
                s4_fused = self.fusion_s4(s4_t)

            # Dual-Head Outputs
            risk_prob = self.classifier(s4_fused, phys_summary=phys_summary)
            seg_mask = self.decoder([s1_fused, s2_fused, s3_fused, s4_fused], high_res_skip=high_res_skip)

            if return_attention:
                return risk_prob, seg_mask, attn_avg
            return risk_prob, seg_mask
else:
    class LandslideSwinModel:
        pass
