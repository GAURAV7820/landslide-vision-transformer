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
        def __init__(self, in_channels=11, num_timesteps=4, embed_dim=48, pretrained=True):
            super().__init__()
            self.in_channels = in_channels
            self.num_timesteps = num_timesteps
            self.embed_dim = embed_dim

            # 1. Pretrained Swin-Tiny Spatial Feature Encoder (11 raw + 11 delta + NDVI, dNDVI, NDWI, dNDWI = 26 channels)
            self.encoder = MultiTemporalSwinEncoder(in_channels=in_channels * 2 + 4, embed_dim=embed_dim, pretrained=pretrained)

            # 2. Multi-Scale Temporal Attention Fusion Modules
            # Fuses temporal observations across each hierarchical stage
            self.fusion_s1 = TemporalAttentionFusion(embed_dim=embed_dim, num_heads=3)
            self.fusion_s2 = TemporalAttentionFusion(embed_dim=embed_dim * 2, num_heads=6)
            self.fusion_s3 = TemporalAttentionFusion(embed_dim=embed_dim * 4, num_heads=6)
            self.fusion_s4 = TemporalAttentionFusion(embed_dim=embed_dim * 8, num_heads=8)

            # 3. Dual-Head Decoders (Post-Event Scar Verification + Pre-Event Spatial Susceptibility)
            self.classifier = RiskClassificationHead(in_features=embed_dim * 8, phys_features=17)
            self.decoder = FeaturePyramidSegmentationDecoder(
                feature_dims=[embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
            )
            self.pre_decoder = FeaturePyramidSegmentationDecoder(
                feature_dims=[embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]
            )

        @staticmethod
        def _causal_cloud_fill(x):
            """Causally fills overcast/hazy optical pixels (B02..B12) from latest clear prior pre-event frame."""
            x_clean = x.clone()
            T = x_clean.shape[2]
            for t in range(1, T):
                cld = (x_clean[:, 2, t] > 0.45) & (x_clean[:, 3, t] > 0.35) & (x_clean[:, 4, t] > 0.25)
                if cld.any():
                    mask_c = cld.unsqueeze(1).expand(-1, 6, -1, -1)
                    x_clean[:, 2:8, t] = torch.where(mask_c, x_clean[:, 2:8, t - 1], x_clean[:, 2:8, t])
            return x_clean

        @staticmethod
        def _hotspot_stats(x, x_delta, ndvi, d_ndvi, ndwi, k_indices=None):
            """Extracts 17-d causal domain-invariant terrain, relative rain, spatial hotspot, and local contrast summary."""
            B, _, T, _, _ = x.shape
            if k_indices is None:
                k_1d = torch.full((B,), T - 1, device=x.device, dtype=torch.long)
            else:
                k_1d = k_indices.to(x.device)

            b1 = torch.arange(B, device=x.device)
            xl = x[b1, :, k_1d]        # (B, 11, H, W)
            xdl = x_delta[b1, :, k_1d] # (B, 11, H, W)
            nd_l = ndvi[b1, k_1d]
            dnd_l = d_ndvi[b1, k_1d]
            nw_l = ndwi[b1, k_1d]

            # Suppress flat valleys (<12 deg slope) while highlighting steep hillslope failures
            steep_w = torch.sigmoid((xl[:, 8] + 0.1) * 3.0)
            dvv_abs = xdl[:, 0].abs()
            dvh_abs = xdl[:, 1].abs()
            dvv_hot = (dvv_abs * steep_w).flatten(1).topk(1024, dim=1).values.mean(dim=1)
            dvh_hot = (dvh_abs * steep_w).flatten(1).topk(1024, dim=1).values.mean(dim=1)
            dnd_hot = ((-dnd_l) * steep_w).flatten(1).topk(1024, dim=1).values.mean(dim=1)
            steep_frac = (xl[:, 8] > -0.2).float().mean(dim=(1, 2))
            relief_std = (xl[:, 10] - xl[:, 10].mean(dim=(1, 2), keepdim=True)).std(dim=(1, 2))
            rain_delta = (xl[:, 9] - x[:, 9, 0]).mean(dim=(1, 2))

            # Within-patch spatial contrast ratios invariant to regional elevation/monsoon backscatter baselines
            dvv_ratio = dvv_hot / (dvv_abs.mean(dim=(1, 2)) + 1e-4)
            dvh_ratio = dvh_hot / (dvh_abs.mean(dim=(1, 2)) + 1e-4)
            dnd_ratio = dnd_hot / ((-dnd_l).abs().mean(dim=(1, 2)) + 1e-4)
            slp_flat = xl[:, 8].flatten(1)
            slp_p95_m_p50 = torch.quantile(slp_flat, 0.95, dim=1) - torch.quantile(slp_flat, 0.50, dim=1)
            slp_std = slp_flat.std(dim=1)

            return torch.stack([
                xl[:, 0].mean(dim=(1, 2)),
                xl[:, 1].mean(dim=(1, 2)),
                xl[:, 8].mean(dim=(1, 2)),
                steep_frac,
                rain_delta,
                xdl[:, 0].mean(dim=(1, 2)),
                relief_std,
                nd_l.mean(dim=(1, 2)),
                nw_l.mean(dim=(1, 2)),
                dvv_hot,
                dvh_hot,
                dnd_hot,
                dvv_ratio,
                dvh_ratio,
                dnd_ratio,
                slp_p95_m_p50,
                slp_std,
            ], dim=1)

        @staticmethod
        def _extract_physics_bands(x):
            """Computes zero-leakage NDVI, dNDVI, NDWI, dNDWI bands and causal summary vector (B, 12)."""
            b_green = (x[:, 3] * 0.15 + 0.15).clamp(min=0.0)
            b_red = (x[:, 4] * 0.15 + 0.15).clamp(min=0.0)
            b_nir = (x[:, 5] * 0.15 + 0.15).clamp(min=0.0)

            ndvi = (b_nir - b_red) / (b_nir + b_red + 1e-4)
            ndwi = (b_green - b_nir) / (b_green + b_nir + 1e-4)
            d_ndvi = ndvi - ndvi[:, 0:1]
            d_ndwi = ndwi - ndwi[:, 0:1]

            phys_maps = torch.stack([ndvi, d_ndvi, ndwi, d_ndwi], dim=1)  # (B, 4, T, H, W)
            x_delta = x - x[:, :, 0:1]
            phys_summary = LandslideSwinModel._hotspot_stats(x, x_delta, ndvi, d_ndvi, ndwi, k_indices=None)
            return x_delta, phys_maps, phys_summary

        def _encode_causal(self, x, cloud_fill=True):
            """Separates uniform rain scalar from pixel encoder and causally fills overcast optical pixels."""
            B, C, T, H, W = x.shape
            x_clean = self._causal_cloud_fill(x) if cloud_fill else x
            x_delta, phys_maps, phys_summary = self._extract_physics_bands(x_clean)
            x_spatial = x_clean.clone()
            x_spatial[:, 9] = 0.0
            xd_spatial = x_delta.clone()
            xd_spatial[:, 9] = 0.0
            x_aug = torch.cat([x_spatial, xd_spatial, phys_maps], dim=1)
            x_time = x_aug.permute(0, 2, 1, 3, 4).contiguous().view(B * T, C * 2 + 4, H, W)
            feats = self.encoder(x_time)
            return feats, x_clean, x_delta, phys_maps, phys_summary

        def forward(self, x, return_attention=False, horizon="post"):
            """
            Args:
                x: Multi-temporal tensor of shape (B, C, T, H, W)
                   where C=11, T=4, H=256, W=256
                return_attention: If True, returns real learned temporal attention weights (B, T)
                horizon: 'post' uses scar verification decoder (T5); 'pre' uses Pre-Event spatial susceptibility decoder (T1..T4)
            Returns:
                risk_prob: (B, 1) Landslide risk probability in [0, 1]
                seg_mask:  (B, 1, 256, 256) Pixel-level hazard/susceptibility mask in [0, 1]
                (optional) attn_weights: (B, T) Mean temporal attention across scales
            """
            B, _, T, H, W = x.shape
            (s0, s_half, s1, s2, s3, s4), _, _, _, phys_summary = self._encode_causal(x, cloud_fill=(horizon == "pre"))

            # High-res (256x256) and half-res (128x128) skips preserving static Slope/DEM + temporal change
            s0_t = s0.view(B, T, s0.shape[1], H, W)
            sh_t = s_half.view(B, T, s_half.shape[1], s_half.shape[2], s_half.shape[3])
            high_res_skip = s0_t[:, -1] + 0.5 * (s0_t[:, -1] - s0_t[:, 0])
            half_res_skip = sh_t[:, -1] + 0.5 * (sh_t[:, -1] - sh_t[:, 0])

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
            active_decoder = self.pre_decoder if horizon == "pre" else self.decoder
            seg_mask = active_decoder(
                [s1_fused, s2_fused, s3_fused, s4_fused],
                high_res_skip=high_res_skip,
                half_res_skip=half_res_skip,
            )

            if return_attention:
                return risk_prob, seg_mask, attn_avg
            return risk_prob, seg_mask

        def extract_fused_prefix_inputs(self, x, k):
            """Extracts frozen Swin + TemporalAttention inputs up to causal step k for Pre-Event decoder training."""
            B, _, T, H, W = x.shape
            (s0, s_half, s1, s2, s3, s4), _, _, _, _ = self._encode_causal(x)
            s0_t = s0.view(B, T, s0.shape[1], H, W)
            sh_t = s_half.view(B, T, s_half.shape[1], s_half.shape[2], s_half.shape[3])
            s1_t = s1.view(B, T, s1.shape[1], s1.shape[2], s1.shape[3])
            s2_t = s2.view(B, T, s2.shape[1], s2.shape[2], s2.shape[3])
            s3_t = s3.view(B, T, s3.shape[1], s3.shape[2], s3.shape[3])
            s4_t = s4.view(B, T, s4.shape[1], s4.shape[2], s4.shape[3])

            idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            k_dev = k.to(x.device)
            pref_idx = torch.minimum(idx, k_dev.unsqueeze(1).expand(B, T))
            b_idx = torch.arange(B, device=x.device).unsqueeze(1)
            b1 = torch.arange(B, device=x.device)

            fused_feats = [
                self.fusion_s1(s1_t[b_idx, pref_idx]),
                self.fusion_s2(s2_t[b_idx, pref_idx]),
                self.fusion_s3(s3_t[b_idx, pref_idx]),
                self.fusion_s4(s4_t[b_idx, pref_idx]),
            ]
            high_res_p = s0_t[b1, k_dev] + 0.5 * (s0_t[b1, k_dev] - s0_t[:, 0])
            half_res_p = sh_t[b1, k_dev] + 0.5 * (sh_t[b1, k_dev] - sh_t[:, 0])
            return fused_feats, high_res_p, half_res_p

        def forward_train_with_prefix(self, x, prefix_indices, return_prefix_mask=False):
            """
            Single-pass training helper: encodes all T=4 frames once, then evaluates both full sequence
            and per-sample causal prefixes (reusing exact identical frame features up to k).
            """
            B, _, T, H, W = x.shape
            (s0, s_half, s1, s2, s3, s4), x_causal, x_delta, phys_maps, phys_summary = self._encode_causal(x)
            s0_t = s0.view(B, T, s0.shape[1], H, W)
            sh_t = s_half.view(B, T, s_half.shape[1], s_half.shape[2], s_half.shape[3])
            s1_t = s1.view(B, T, s1.shape[1], s1.shape[2], s1.shape[3])
            s2_t = s2.view(B, T, s2.shape[1], s2.shape[2], s2.shape[3])
            s3_t = s3.view(B, T, s3.shape[1], s3.shape[2], s3.shape[3])
            s4_t = s4.view(B, T, s4.shape[1], s4.shape[2], s4.shape[3])

            # Full sequence outputs
            high_res_full = s0_t[:, -1] + 0.5 * (s0_t[:, -1] - s0_t[:, 0])
            half_res_full = sh_t[:, -1] + 0.5 * (sh_t[:, -1] - sh_t[:, 0])
            risk_full = self.classifier(self.fusion_s4(s4_t), phys_summary=phys_summary)
            mask_full = self.decoder(
                [self.fusion_s1(s1_t), self.fusion_s2(s2_t), self.fusion_s3(s3_t), self.fusion_s4(s4_t)],
                high_res_skip=high_res_full,
                half_res_skip=half_res_full,
            )

            # Build prefix index tensor [B, T] clamping t > k to k (evaluate causal prefix cleanly in feature space)
            idx = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
            k_dev = prefix_indices.to(x.device)
            k_col = k_dev.unsqueeze(1).expand(B, T)
            pref_idx = torch.minimum(idx, k_col)

            b_idx = torch.arange(B, device=x.device).unsqueeze(1)
            s4_p = s4_t[b_idx, pref_idx]

            # Build causal physical summary up to prefix k cleanly
            phys_pref = self._hotspot_stats(
                x_causal, x_delta, phys_maps[:, 0], phys_maps[:, 1], phys_maps[:, 2], k_indices=k_dev
            )

            s4_p_fused = self.fusion_s4(s4_p)
            risk_pref = self.classifier(s4_p_fused, phys_summary=phys_pref)
            if not return_prefix_mask:
                return risk_full, mask_full, risk_pref

            b1 = torch.arange(B, device=x.device)
            high_res_p = s0_t[b1, k_dev] + 0.5 * (s0_t[b1, k_dev] - s0_t[:, 0])
            half_res_p = sh_t[b1, k_dev] + 0.5 * (sh_t[b1, k_dev] - sh_t[:, 0])
            mask_pref = self.decoder(
                [
                    self.fusion_s1(s1_t[b_idx, pref_idx]),
                    self.fusion_s2(s2_t[b_idx, pref_idx]),
                    self.fusion_s3(s3_t[b_idx, pref_idx]),
                    s4_p_fused,
                ],
                high_res_skip=high_res_p,
                half_res_skip=half_res_p,
            )
            return risk_full, mask_full, risk_pref, mask_pref
else:
    class LandslideSwinModel:
        pass
