"""
Multi-Temporal Swin Transformer Spatial Feature Encoder
Implements Hierarchical Swin Transformer with Shifted Window Attention (W-MSA / SW-MSA)
Adapted for 11 multi-modal satellite channels and spatial boundary preservation.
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
    class WindowAttention(nn.Module):
        """Window-based multi-head self attention (W-MSA) block."""
        def __init__(self, dim, window_size=8, num_heads=4):
            super().__init__()
            self.dim = dim
            self.window_size = window_size
            self.num_heads = num_heads
            head_dim = dim // num_heads
            self.scale = head_dim ** -0.5

            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            # x shape: (num_windows * B, window_size * window_size, dim)
            B_, N, C = x.shape
            qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

            q = q * self.scale
            attn = (q @ k.transpose(-2, -1))
            attn = attn.softmax(dim=-1)

            out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
            out = self.proj(out)
            return out

    class SwinBlock(nn.Module):
        """Single Swin Transformer block with local window attention and MLP."""
        def __init__(self, dim, num_heads=4, window_size=8, shift_size=0):
            super().__init__()
            self.dim = dim
            self.window_size = window_size
            self.shift_size = shift_size

            self.norm1 = nn.LayerNorm(dim)
            self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * 4),
                nn.GELU(),
                nn.Linear(dim * 4, dim)
            )

        def forward(self, x):
            # x shape: (B, H, W, C)
            B, H, W, C = x.shape
            shortcut = x
            x = self.norm1(x)

            # Partition into windows
            ws = self.window_size
            pad_h = (ws - H % ws) % ws
            pad_w = (ws - W % ws) % ws
            if pad_h > 0 or pad_w > 0:
                x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
            
            Hp, Wp = x.shape[1], x.shape[2]

            # Shift windows if shift_size > 0 (Shifted Window Self-Attention)
            if self.shift_size > 0:
                shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            else:
                shifted_x = x

            # Reshape into windows
            x_windows = shifted_x.view(B, Hp // ws, ws, Wp // ws, ws, C)
            x_windows = x_windows.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws * ws, C)

            # W-MSA / SW-MSA
            attn_windows = self.attn(x_windows)

            # Merge windows back
            attn_windows = attn_windows.view(B, Hp // ws, Wp // ws, ws, ws, C)
            shifted_x = attn_windows.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, C)

            # Reverse cyclic shift
            if self.shift_size > 0:
                x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
            else:
                x = shifted_x

            if pad_h > 0 or pad_w > 0:
                x = x[:, :H, :W, :].contiguous()

            x = shortcut + x
            x = x + self.mlp(self.norm2(x))
            return x

    class PatchMerging(nn.Module):
        """Hierarchical patch merging downsampling layer (downscales H, W by 2x, expands dim)."""
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.reduction = nn.Linear(4 * in_dim, out_dim, bias=False)
            self.norm = nn.LayerNorm(4 * in_dim)

        def forward(self, x):
            # x shape: (B, H, W, C)
            B, H, W, C = x.shape
            x0 = x[:, 0::2, 0::2, :]
            x1 = x[:, 1::2, 0::2, :]
            x2 = x[:, 0::2, 1::2, :]
            x3 = x[:, 1::2, 1::2, :]
            x = torch.cat([x0, x1, x2, x3], -1)  # (B, H/2, W/2, 4*C)
            x = self.norm(x)
            x = self.reduction(x)
            return x

    class MultiTemporalSwinEncoder(nn.Module):
        def __init__(self, in_channels=11, embed_dim=48):
            """
            Multi-Temporal Swin Transformer Spatial Encoder.
            Takes input tensor: (B * T, C=11, H=256, W=256)
            Outputs hierarchical multi-scale feature maps: [Stage 1, Stage 2, Stage 3, Stage 4].
            """
            super().__init__()
            # Optional high-resolution stem preserved via residual skip for sharp 256x256 scar rims
            self.high_res_stem = nn.Sequential(
                nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
            )
            self.patch_embed = nn.Sequential(
                nn.Conv2d(in_channels, embed_dim, kernel_size=4, stride=4),  # H/4, W/4 (64x64)
                nn.GroupNorm(6, embed_dim),
                nn.GELU()
            )

            # Stage 1: (64x64), dim=embed_dim (48)
            self.stage1_block = SwinBlock(dim=embed_dim, num_heads=3, window_size=8, shift_size=0)

            # Stage 2: (32x32), dim=embed_dim*2 (96)
            self.down2 = PatchMerging(embed_dim, embed_dim * 2)
            self.stage2_block = SwinBlock(dim=embed_dim * 2, num_heads=6, window_size=8, shift_size=4)

            # Stage 3: (16x16), dim=embed_dim*4 (192)
            self.down3 = PatchMerging(embed_dim * 2, embed_dim * 4)
            self.stage3_block = SwinBlock(dim=embed_dim * 4, num_heads=12, window_size=8, shift_size=0)

            # Stage 4: (8x8), dim=embed_dim*8 (384)
            self.down4 = PatchMerging(embed_dim * 4, embed_dim * 8)
            self.stage4_block = SwinBlock(dim=embed_dim * 8, num_heads=24, window_size=4, shift_size=2)

        def forward(self, x):
            # x shape: (B_T, in_channels, 256, 256)
            s0_out = self.high_res_stem(x)            # (B_T, 16, 256, 256)
            x0 = self.patch_embed(x)                  # (B_T, 48, 64, 64)
            x0_perm = x0.permute(0, 2, 3, 1)          # (B_T, 64, 64, 48)

            s1 = self.stage1_block(x0_perm)           # (B_T, 64, 64, 48)
            s2 = self.stage2_block(self.down2(s1))    # (B_T, 32, 32, 96)
            s3 = self.stage3_block(self.down3(s2))    # (B_T, 16, 16, 192)
            s4 = self.stage4_block(self.down4(s3))    # (B_T, 8, 8, 384)

            # Permute back to standard PyTorch NCHW format
            s1_out = s1.permute(0, 3, 1, 2)
            s2_out = s2.permute(0, 3, 1, 2)
            s3_out = s3.permute(0, 3, 1, 2)
            s4_out = s4.permute(0, 3, 1, 2)

            return [s0_out, s1_out, s2_out, s3_out, s4_out]
else:
    class MultiTemporalSwinEncoder:
        pass
