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

            # 1. Swin Spatial Feature Encoder
            self.encoder = MultiTemporalSwinEncoder(in_channels=in_channels, embed_dim=embed_dim)

            # 2. Multi-Scale Temporal Attention Fusion Modules
            # Fuses temporal observations across each hierarchical stage
            self.fusion_s1 = TemporalAttentionFusion(embed_dim=embed_dim, num_heads=3)
            self.fusion_s2 = TemporalAttentionFusion(embed_dim=embed_dim * 2, num_heads=6)
            self.fusion_s3 = TemporalAttentionFusion(embed_dim=embed_dim * 4, num_heads=6)
            self.fusion_s4 = TemporalAttentionFusion(embed_dim=embed_dim * 8, num_heads=8)

            # 3. Dual-Head Decoders
            self.classifier = RiskClassificationHead(in_features=embed_dim * 8)
            self.decoder = FeaturePyramidSegmentationDecoder(
                feature_dims=[embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
            )

        def forward(self, x):
            """
            Args:
                x: Multi-temporal tensor of shape (B, C, T, H, W)
                   where C=11, T=4, H=256, W=256
            Returns:
                risk_prob: (B, 1) Landslide risk probability in [0, 1]
                seg_mask:  (B, 1, 256, 256) Pixel-level failure segmentation mask in [0, 1]
            """
            B, C, T, H, W = x.shape

            # Permute & collapse (B, C, T, H, W) -> (B * T, C, H, W) for parallel spatial encoding
            x_time = x.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C, H, W)

            # Pass through hierarchical Swin Encoder
            s1, s2, s3, s4 = self.encoder(x_time)

            # Unpack each stage back to (B, T, C_stage, H_stage, W_stage)
            s1_t = s1.view(B, T, s1.shape[1], s1.shape[2], s1.shape[3])
            s2_t = s2.view(B, T, s2.shape[1], s2.shape[2], s2.shape[3])
            s3_t = s3.view(B, T, s3.shape[1], s3.shape[2], s3.shape[3])
            s4_t = s4.view(B, T, s4.shape[1], s4.shape[2], s4.shape[3])

            # Apply Temporal Attention Fusion at each scale
            s1_fused = self.fusion_s1(s1_t)
            s2_fused = self.fusion_s2(s2_t)
            s3_fused = self.fusion_s3(s3_t)
            s4_fused = self.fusion_s4(s4_t)

            # Dual-Head Outputs
            risk_prob = self.classifier(s4_fused)
            seg_mask = self.decoder([s1_fused, s2_fused, s3_fused, s4_fused])

            return risk_prob, seg_mask
else:
    class LandslideSwinModel:
        pass
