"""
Temporal Attention Fusion Module
As defined in Section 5.6 of the synopsis:
Computes Query-Key-Value attention across the 4 temporal observations:
{T-6M, T-3M, T-1M, T-1W} to dynamically attend to precursor trigger signals.
"""
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    nn = object

if TORCH_AVAILABLE:
    class TemporalAttentionFusion(nn.Module):
        def __init__(self, embed_dim, num_heads=4, dropout=0.1, max_timesteps=8):
            """
            Args:
                embed_dim: Feature channel dimension
                num_heads: Number of temporal attention heads
                max_timesteps: Maximum sequence length for learnable temporal positional embeddings
            """
            super().__init__()
            self.embed_dim = embed_dim
            self.num_heads = num_heads

            self.temporal_pos = nn.Parameter(torch.zeros(1, max_timesteps, embed_dim))
            nn.init.trunc_normal_(self.temporal_pos, std=0.02)

            self.q_proj = nn.Linear(embed_dim, embed_dim)
            self.k_proj = nn.Linear(embed_dim, embed_dim)
            self.v_proj = nn.Linear(embed_dim, embed_dim)

            self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(embed_dim)
            self.norm2 = nn.LayerNorm(embed_dim)

            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim * 2, embed_dim)
            )

        def forward(self, x, return_weights=False):
            """
            Args:
                x: Spatio-temporal tensor of shape (B, T, C, H, W)
                return_weights: If True, also returns mean temporal attention importances (B, T)
            Returns:
                fused_spatial: (B, C, H, W) spatially aligned representation weighted by temporal attention
                (optional) temporal_importance: (B, T) normalized temporal weights across T windows
            """
            B, T, C, H, W = x.shape

            # Permute and reshape to (B * H * W, T, C) with explicit chronological positional encoding
            x_seq = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
            x_seq = x_seq + self.temporal_pos[:, :T, :]

            q = self.q_proj(x_seq)
            k = self.k_proj(x_seq)
            v = self.v_proj(x_seq)

            # Self-attention over temporal dimension T (Vaswani et al., 2017)
            attn_out, weights = self.attn(q, k, v, need_weights=True, average_attn_weights=True)
            # weights shape: (B * H * W, T_q, T_k) -> average over query axis & spatial pixels -> (B, T)
            x_seq = self.norm1(x_seq + attn_out)

            # Feed-forward block
            ffn_out = self.ffn(x_seq)
            x_seq = self.norm2(x_seq + ffn_out)

            # Reshape back: (B, C, T, H, W)
            x_fused = x_seq.reshape(B, H, W, T, C).permute(0, 4, 3, 1, 2)

            # Combine full sequence summary with latest causal timestep representation
            fused_spatial = 0.5 * torch.mean(x_fused, dim=2) + 0.5 * x_fused[:, :, -1]

            if return_weights:
                # Incoming key importance averaged across spatial locations and queries
                w_spatial = weights.mean(dim=1).reshape(B, H, W, T).mean(dim=(1, 2))  # (B, T)
                w_spatial = w_spatial / (w_spatial.sum(dim=-1, keepdim=True) + 1e-8)
                return fused_spatial, w_spatial

            return fused_spatial
else:
    class TemporalAttentionFusion:
        pass
