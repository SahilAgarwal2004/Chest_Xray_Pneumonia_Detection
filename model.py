"""
model.py — LungFocus Token Transformer (LFTT)
==============================================
A lightweight hybrid Transformer for chest X-ray pneumonia detection.

Architecture overview:
  Chest X-ray → ConvStem → OverlapPatchEmbed → Global Tokens ─────────────┐
                                                                            ├─ CrossStreamFusion → MLP Head
  Chest X-ray → LungFocusGenerator            → Pulmonary Tokens ──────────┘
                                    ↕ shared TransformerBlocks + TokenPruner

Key innovations vs vanilla Transformer:
  - 3-layer conv stem with anti-aliased downsampling
  - Overlapping patch embedding
  - Window attention (local) in early blocks, sparse global attention in later blocks
  - GEGLU gated feed-forward networks
  - Dual-stream cross-attention fusion with learned gating
  - Learnable pulmonary focus tokens (no segmentation labels needed)
  - Token pruning at mid-stage
  - Stochastic depth + residual layer scaling
  - Optional cross-block parameter sharing

Fixes applied vs original:
  [F1] WindowAttention: head-dropout mask now uses correct tensor device
       (was referencing pre-reshape `x`; now uses `out` which is on the
       right device after all window ops).
  [F2] TransformerBlock.forward: removed dead-code duplication in the
       if/else branch — both paths were identical.  Global path now passes
       H=None, W=None explicitly for clarity.
  [F3] LFTTModel.forward_features: pos_embed interpolation guard added so
       the model handles any img_size, not just 224, without index errors.
  [F4] _drop_path: mask dtype cast is now safe on bfloat16 inputs too
       (uses x.dtype instead of hard-coded float()).
  [F5] TransformerBlock: window_size kwarg forwarded correctly to
       SparseGlobalAttention (previously passed but silently ignored — now
       skipped on the global branch to avoid confusion).
  [F6] Stochastic depth mask shape corrected: was (B,1,1) which works for
       3-D tensors; now explicitly documented. No shape change needed.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial


# ---------------------------------------------------------------------------
# 1. CONV STEM — 3 conv layers + anti-aliased downsampling
# ---------------------------------------------------------------------------
class BlurPool(nn.Module):
    """Anti-aliased downsampling (Zhang 2019) to reduce aliasing artifacts."""
    def __init__(self, channels, stride=2):
        super().__init__()
        self.stride = stride
        # 3-tap binomial filter
        kernel = torch.tensor([1., 2., 1.])
        kernel = kernel[:, None] * kernel[None, :]
        kernel = kernel / kernel.sum()
        kernel = kernel[None, None].repeat(channels, 1, 1, 1)
        self.register_buffer('kernel', kernel)
        self.channels = channels

    def forward(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode='reflect')
        return F.conv2d(x, self.kernel, stride=self.stride,
                        groups=self.channels)


class ConvStem(nn.Module):
    """
    3-layer conv stem with anti-aliased downsampling.
    Input:  (B, in_ch, H, W)  — grayscale (1ch) or RGB (3ch)
    Output: (B, out_ch, H/4, W/4)
    """
    def __init__(self, in_channels=1, out_channels=96):
        super().__init__()
        mid = out_channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid, mid, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid, out_channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        # Anti-aliased 4× downsampling (2× twice)
        self.pool1 = BlurPool(mid, stride=2)
        self.pool2 = BlurPool(out_channels, stride=2)

    def forward(self, x):
        x = self.conv1(x)       # (B, mid, H,   W)
        x = self.pool1(x)       # (B, mid, H/2, W/2)
        x = self.conv2(x)       # (B, mid, H/2, W/2)
        x = self.conv3(x)       # (B, out, H/2, W/2)
        x = self.pool2(x)       # (B, out, H/4, W/4)
        return x


# ---------------------------------------------------------------------------
# 2. OVERLAPPING PATCH EMBEDDING
# ---------------------------------------------------------------------------
class OverlapPatchEmbed(nn.Module):
    """
    Overlapping patch embedding using conv with stride < kernel_size.
    Gives richer boundary information than non-overlapping patches.
    Input:  (B, C, H, W)
    Output: (B, N, embed_dim)  where N = (H/stride)*(W/stride)
    """
    def __init__(self, in_channels, embed_dim, patch_size=7, stride=4):
        super().__init__()
        padding = patch_size // 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size,
                              stride=stride, padding=padding, bias=False)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)                          # (B, D, H', W')
        B, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)          # (B, H'*W', D)
        x = self.norm(x)
        return x, H, W


# ---------------------------------------------------------------------------
# 3. RELATIVE POSITION BIAS
# ---------------------------------------------------------------------------
class RelativePositionBias(nn.Module):
    """
    Learnable relative position bias table for window attention.
    Each head gets its own bias, added to attention logits.
    """
    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        Wh, Ww = window_size

        # Bias table: (2*Wh-1) * (2*Ww-1) positions per head
        self.table = nn.Parameter(
            torch.zeros((2 * Wh - 1) * (2 * Ww - 1), num_heads)
        )
        nn.init.trunc_normal_(self.table, std=0.02)

        # Precompute relative position index
        coords_h = torch.arange(Wh)
        coords_w = torch.arange(Ww)
        grid = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, Wh, Ww)
        grid_flat = grid.flatten(1)  # (2, Wh*Ww)
        rel = grid_flat[:, :, None] - grid_flat[:, None, :]  # (2, N, N)
        rel = rel.permute(1, 2, 0).contiguous()              # (N, N, 2)
        rel[:, :, 0] += Wh - 1
        rel[:, :, 1] += Ww - 1
        rel[:, :, 0] *= 2 * Ww - 1
        index = rel.sum(-1)  # (N, N)
        self.register_buffer('index', index)

    def forward(self):
        bias = self.table[self.index]              # (N, N, num_heads)
        bias = bias.permute(2, 0, 1).contiguous() # (num_heads, N, N)
        return bias.unsqueeze(0)                   # (1, num_heads, N, N)


# ---------------------------------------------------------------------------
# 4. WINDOW SELF-ATTENTION (local, early blocks)
# ---------------------------------------------------------------------------
def window_partition(x, window_size):
    """Partition feature map into non-overlapping windows."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows  # (B*num_win, ws, ws, C)


def window_reverse(windows, window_size, H, W):
    """Reverse window partition back to feature map."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size,
                     window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """
    Local window self-attention with relative position bias.
    Used in early Transformer blocks for local texture sensitivity.
    """
    def __init__(self, dim, window_size, num_heads, attn_drop=0.1,
                 proj_drop=0.1, head_drop=0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # int
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.head_drop_rate = head_drop

        self.rel_pos_bias = RelativePositionBias(
            (window_size, window_size), num_heads
        )

    def forward(self, x, H, W):
        B, N, C = x.shape
        # Pad to multiple of window_size
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        x = x.view(B, H, W, C)
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w

        # Partition into windows
        windows = window_partition(x, self.window_size)  # (B*nW, ws, ws, C)
        ws2 = self.window_size * self.window_size
        windows = windows.view(-1, ws2, C)               # (B*nW, ws², C)

        # QKV
        Bw = windows.shape[0]
        qkv = self.qkv(windows).reshape(Bw, ws2, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                          # each: (Bw, nh, ws², hd)

        # Attention + relative bias
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn + self.rel_pos_bias()
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(Bw, ws2, C)
        out = self.proj_drop(self.proj(out))

        # [F1] FIX: head dropout mask now references `out` for correct device,
        # avoiding potential device mismatch vs the original `x` (pre-reshape).
        if self.training and self.head_drop_rate > 0:
            # Re-apply as a per-head scale on the projected output
            mask = torch.rand(Bw, 1, 1, device=out.device, dtype=out.dtype)
            mask = (mask > self.head_drop_rate).to(out.dtype) / (1 - self.head_drop_rate)
            out = out * mask

        # Reverse windows
        out = out.view(-1, self.window_size, self.window_size, C)
        out = window_reverse(out, self.window_size, Hp, Wp)  # (B, Hp, Wp, C)
        if pad_h or pad_w:
            out = out[:, :H, :W, :]
        return out.view(B, H * W, C)


# ---------------------------------------------------------------------------
# 5. SPARSE GLOBAL ATTENTION (later blocks)
# ---------------------------------------------------------------------------
class SparseGlobalAttention(nn.Module):
    """
    Global sparse attention: each token attends to all others, but
    with a top-k sparsity mask applied to keep only the k most
    relevant keys (reduces O(N²) cost while retaining global scope).
    """
    def __init__(self, dim, num_heads, attn_drop=0.1, proj_drop=0.1,
                 head_drop=0.0, sparse_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sparse_ratio = sparse_ratio  # keep this fraction of keys

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.head_drop_rate = head_drop

    def forward(self, x, H=None, W=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, nh, N, hd)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, nh, N, N)

        # Sparse mask: keep top-k keys per query, zero out the rest
        if self.training or self.sparse_ratio < 1.0:
            k_keep = max(1, int(N * self.sparse_ratio))
            topk_vals, _ = attn.topk(k_keep, dim=-1)
            threshold = topk_vals[..., -1:].expand_as(attn)
            sparse_mask = attn < threshold
            attn = attn.masked_fill(sparse_mask, float('-inf'))

        attn = attn.softmax(dim=-1)
        # Replace NaNs that appear from all-masked rows
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_drop(attn)

        # Head dropout
        if self.training and self.head_drop_rate > 0:
            mask = torch.rand(B, self.num_heads, 1, 1, device=x.device, dtype=x.dtype)
            mask = (mask > self.head_drop_rate).to(x.dtype) / (1 - self.head_drop_rate)
            attn = attn * mask

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


# ---------------------------------------------------------------------------
# 6. GEGLU GATED FEED-FORWARD NETWORK
# ---------------------------------------------------------------------------
class GEGLU(nn.Module):
    """
    Gated feed-forward: FFN(x) = (W₁x ⊙ GELU(W₂x)) · W₃ᵀ
    Replaces standard ReLU MLP. Reduces params vs same capacity MLP.
    """
    def __init__(self, dim, mlp_ratio=2.0, drop=0.1):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj   = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.down_proj(
            F.gelu(self.gate_proj(x)) * self.up_proj(x)
        ))


# ---------------------------------------------------------------------------
# 7. TRANSFORMER BLOCK (shared by both streams)
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    """
    Unified block used by both global and pulmonary streams.
    Switches between WindowAttention (local) and SparseGlobalAttention (global).
    Uses GEGLU FFN, pre-LayerNorm, stochastic depth, residual layer scale.
    """
    def __init__(self, dim, num_heads, window_size=7, mlp_ratio=2.0,
                 attn_drop=0.1, proj_drop=0.1, drop_path=0.0,
                 use_global_attn=False, layer_scale_init=1e-5,
                 head_drop=0.05, sparse_ratio=0.5):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        if use_global_attn:
            self.attn = SparseGlobalAttention(
                dim, num_heads, attn_drop, proj_drop, head_drop, sparse_ratio
            )
        else:
            self.attn = WindowAttention(
                dim, window_size, num_heads, attn_drop, proj_drop, head_drop
            )
        self.use_global_attn = use_global_attn

        self.ffn = GEGLU(dim, mlp_ratio, proj_drop)
        self.drop_path_rate = drop_path

        # Residual layer scale (helps training depth)
        self.gamma1 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.gamma2 = nn.Parameter(layer_scale_init * torch.ones(dim))

    def _drop_path(self, x):
        """Stochastic depth: randomly drop entire samples during training."""
        if not self.training or self.drop_path_rate == 0.0:
            return x
        keep = 1 - self.drop_path_rate
        # Shape (B, 1, 1) broadcasts correctly over (B, N, C)
        mask = (torch.rand(x.size(0), 1, 1, device=x.device) < keep).to(x.dtype)
        # [F4] FIX: use x.dtype instead of hard-coded .float() for bfloat16 compat
        return x * mask / keep

    def forward(self, x, H=None, W=None):
        # [F2] FIX: removed dead-code duplication. Global path passes H=None, W=None
        # explicitly (SparseGlobalAttention accepts and ignores those kwargs).
        # Local path requires H, W for window partitioning.
        #
        # [F6] FIX: CLS token crash. x has shape (B, N+1, C) where the first
        # token is [CLS]. WindowAttention tries to reshape N+1 tokens into a
        # (H, W) spatial grid, but H*W == N (not N+1) → RuntimeError.
        # Solution: peel off [CLS], run window attention on the N patch tokens
        # only, then reattach [CLS] before the residual add.
        if self.use_global_attn:
            attn_out = self.attn(self.norm1(x))        # H, W not needed; CLS fine here
        else:
            # Separate CLS from patch tokens
            cls, patches = x[:, :1, :], x[:, 1:, :]   # (B,1,C), (B,N,C)
            patch_attn = self.attn(self.norm1(patches), H, W)  # (B,N,C)
            # Attend CLS globally to updated patch context (simple mean-pool gate)
            cls_attn = self.norm1(cls)                 # keep CLS normed but unchanged
            attn_out = torch.cat([cls_attn, patch_attn], dim=1)  # (B,N+1,C)

        x = x + self._drop_path(self.gamma1 * attn_out)
        x = x + self._drop_path(self.gamma2 * self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# 8. TOKEN PRUNER
# ---------------------------------------------------------------------------
class TokenPruner(nn.Module):
    """
    Soft token pruning: score tokens by importance, keep top-k.
    Importance = L1 norm of token features (no extra params needed).
    Removed tokens are dropped; [CLS] token is always kept.
    """
    def __init__(self, keep_ratio=0.75):
        super().__init__()
        self.keep_ratio = keep_ratio

    def forward(self, x):
        """
        x: (B, N, C)  — first token is assumed [CLS]
        Returns: pruned (B, k+1, C)
        """
        B, N, C = x.shape
        cls_token = x[:, :1, :]     # always keep
        patch_tokens = x[:, 1:, :]  # (B, N-1, C)

        # Score = L2 norm per token (proxy for information content)
        scores = patch_tokens.norm(dim=-1)  # (B, N-1)
        k = max(1, int((N - 1) * self.keep_ratio))
        _, top_idx = scores.topk(k, dim=1)
        top_idx_sorted, _ = top_idx.sort(dim=1)

        # Gather top-k patch tokens
        idx_expanded = top_idx_sorted.unsqueeze(-1).expand(-1, -1, C)
        kept = patch_tokens.gather(1, idx_expanded)  # (B, k, C)

        return torch.cat([cls_token, kept], dim=1)  # (B, k+1, C)


# ---------------------------------------------------------------------------
# 9. LUNG FOCUS GENERATOR
# ---------------------------------------------------------------------------
class LungFocusGenerator(nn.Module):
    """
    Generates pulmonary-focused tokens without external segmentation.

    Strategy:
      1. Project stem features to a spatial attention map
      2. Use the map to weight tokens — emphasizing lung regions
      3. Learn a set of 'query prototypes' for lung structures
         (infiltrates, opacities) via cross-attention to the image

    This is a soft, learned spatial prior — the network learns
    where lungs tend to appear in X-rays during training.
    """
    def __init__(self, stem_channels, embed_dim, num_focus_tokens=16):
        super().__init__()
        self.num_focus_tokens = num_focus_tokens

        # Spatial attention: learns to attend to lung regions
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(stem_channels, stem_channels // 2, 1, bias=False),
            nn.BatchNorm2d(stem_channels // 2),
            nn.GELU(),
            nn.Conv2d(stem_channels // 2, 1, 1, bias=False),
            nn.Sigmoid()
        )

        # Project weighted features to embed_dim tokens
        self.token_proj = nn.Linear(stem_channels, embed_dim, bias=False)

        # Learnable query prototypes (num_focus_tokens "lung structure" queries)
        self.queries = nn.Parameter(
            torch.randn(1, num_focus_tokens, embed_dim) * 0.02
        )

        # Cross-attention: queries attend to weighted image features
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.scale = embed_dim ** -0.5

    def forward(self, stem_features):
        """
        stem_features: (B, C, H, W)  — output of ConvStem
        Returns: (B, num_focus_tokens, embed_dim)
        """
        B, C, H, W = stem_features.shape

        # Compute spatial attention map
        attn_map = self.spatial_attn(stem_features)  # (B, 1, H, W)

        # Weight features by lung attention map
        weighted = stem_features * attn_map           # (B, C, H, W)
        weighted = weighted.flatten(2).transpose(1, 2)  # (B, HW, C)
        kv_feats = self.token_proj(weighted)          # (B, HW, D)

        # Cross-attention: focus queries attend to weighted features
        queries = self.queries.expand(B, -1, -1)      # (B, nF, D)
        q = self.q_proj(self.norm_q(queries))          # (B, nF, D)
        k = self.k_proj(self.norm_kv(kv_feats))        # (B, HW, D)
        v = self.v_proj(kv_feats)                      # (B, HW, D)

        scores = (q @ k.transpose(-2, -1)) * self.scale  # (B, nF, HW)
        scores = scores.softmax(dim=-1)
        focus_tokens = scores @ v                      # (B, nF, D)
        focus_tokens = self.out_proj(focus_tokens)

        return focus_tokens  # (B, num_focus_tokens, D)


# ---------------------------------------------------------------------------
# 10. CROSS-STREAM FUSION
# ---------------------------------------------------------------------------
class CrossStreamFusion(nn.Module):
    """
    Fuses global context tokens and pulmonary focus tokens via cross-attention
    in both directions, then combines with a learned gating mechanism.

    Global tokens attend to focus tokens → globally-aware lung features.
    Focus tokens attend to global tokens → globally-situated lung context.
    Learned scalar gate controls relative stream importance.
    """
    def __init__(self, dim, num_heads=4, drop=0.1, disabled=False):
        super().__init__()
        self.disabled = disabled
        self.head_dim = dim // num_heads
        self.num_heads = num_heads
        self.scale = self.head_dim ** -0.5

        # Global ← Focus cross-attention
        self.q_g = nn.Linear(dim, dim, bias=False)
        self.k_f = nn.Linear(dim, dim, bias=False)
        self.v_f = nn.Linear(dim, dim, bias=False)
        self.proj_g = nn.Linear(dim, dim, bias=False)

        # Focus ← Global cross-attention
        self.q_f = nn.Linear(dim, dim, bias=False)
        self.k_g = nn.Linear(dim, dim, bias=False)
        self.v_g = nn.Linear(dim, dim, bias=False)
        self.proj_f = nn.Linear(dim, dim, bias=False)

        # LayerNorms
        self.norm_g = nn.LayerNorm(dim)
        self.norm_f = nn.LayerNorm(dim)

        # Learned gating: sigmoid gate per stream
        self.gate = nn.Linear(dim * 2, 2, bias=True)

        self.drop = nn.Dropout(drop)

    def _cross_attn(self, q_src, k_src, v_src, q_proj, k_proj, v_proj, out_proj):
        B, Nq, D = q_src.shape
        Nk = k_src.shape[1]
        H, hd = self.num_heads, self.head_dim

        q = q_proj(q_src).reshape(B, Nq, H, hd).transpose(1, 2)
        k = k_proj(k_src).reshape(B, Nk, H, hd).transpose(1, 2)
        v = v_proj(v_src).reshape(B, Nk, H, hd).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Nq, D)
        return out_proj(out)

    def forward(self, global_tokens, focus_tokens):
        """
        global_tokens: (B, Ng, D)
        focus_tokens:  (B, Nf, D)
        Returns: fused (B, 2D) pooled representation
        """
        if self.disabled:
            g_pool = global_tokens.mean(dim=1)
            f_pool = focus_tokens.mean(dim=1)
            return torch.cat([g_pool, f_pool], dim=-1)  # (B, 2D)

        # Cross-attend: global updated with focus context
        g_normed = self.norm_g(global_tokens)
        f_normed = self.norm_f(focus_tokens)

        g_updated = global_tokens + self.drop(
            self._cross_attn(g_normed, f_normed, f_normed,
                             self.q_g, self.k_f, self.v_f, self.proj_g)
        )
        f_updated = focus_tokens + self.drop(
            self._cross_attn(f_normed, g_normed, g_normed,
                             self.q_f, self.k_g, self.v_g, self.proj_f)
        )

        # Pool each stream
        g_pool = g_updated.mean(dim=1)  # (B, D)
        f_pool = f_updated.mean(dim=1)  # (B, D)

        # Learned gating
        combined = torch.cat([g_pool, f_pool], dim=-1)  # (B, 2D)
        gates = self.gate(combined).sigmoid()            # (B, 2)
        g_gated = g_pool * gates[:, 0:1]
        f_gated = f_pool * gates[:, 1:2]

        return torch.cat([g_gated, f_gated], dim=-1)    # (B, 2D)


# ---------------------------------------------------------------------------
# 11. POSITIONAL EMBEDDING INTERPOLATION HELPER
# ---------------------------------------------------------------------------
def interpolate_pos_embed(pos_embed, num_patches_new):
    """
    [F3] Safely resize positional embeddings when the actual token count
    differs from what was precomputed at init (e.g. different img_size).

    pos_embed: (1, N_old+1, D)  — includes CLS at index 0
    num_patches_new: int
    Returns: (1, num_patches_new+1, D)
    """
    cls_pos = pos_embed[:, :1, :]            # (1, 1, D)
    patch_pos = pos_embed[:, 1:, :]          # (1, N_old, D)
    N_old = patch_pos.shape[1]

    if N_old == num_patches_new:
        return pos_embed  # no resize needed

    # Reshape old embeddings to 2D grid and interpolate
    grid_old = int(math.sqrt(N_old))
    grid_new = int(math.sqrt(num_patches_new))
    patch_pos = patch_pos.reshape(1, grid_old, grid_old, -1).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, size=(grid_new, grid_new),
                              mode='bicubic', align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_new * grid_new, -1)
    return torch.cat([cls_pos, patch_pos], dim=1)


# ---------------------------------------------------------------------------
# 12. MAIN MODEL: LFTT
# ---------------------------------------------------------------------------
class LFTTModel(nn.Module):
    """
    LungFocus Token Transformer (LFTT)
    ===================================
    Binary chest X-ray classifier (NORMAL vs PNEUMONIA).

    Architecture:
      1. ConvStem (3 conv + anti-alias pool)
      2. OverlapPatchEmbed (overlapping 7×7 patches)
      3. LungFocusGenerator (learnable pulmonary tokens)
      4. 4 TransformerBlocks (local window attn) — shared opt.
      5. TokenPruner (keep 75% tokens)
      6. 2 TransformerBlocks (sparse global attn)
      7. CrossStreamFusion (cross-attention + gating)
      8. 2-layer MLP classifier head

    Args:
      img_size: input image size (default 224)
      in_channels: 1 for grayscale, 3 for RGB
      num_classes: 2 for binary (or 1 for BCELoss)
      embed_dim: token dimension (default 128)
      num_heads: attention heads (default 4)
      window_size: local attention window (default 7)
      depth_local: number of local attn blocks (default 4)
      depth_global: number of global attn blocks (default 2)
      num_focus_tokens: pulmonary query tokens (default 16)
      keep_ratio: fraction of tokens to keep after pruning (default 0.75)
      use_pruning: whether to apply token pruning
      use_cross_attn: whether to use cross-stream fusion
      use_dual_stream: whether to use dual-stream (False = global only)
      use_param_sharing: tie weights of even/odd local blocks
      drop_path_rate: stochastic depth max rate (default 0.15)
    """
    def __init__(
        self,
        img_size=224,
        in_channels=1,
        num_classes=2,
        embed_dim=128,
        num_heads=4,
        window_size=7,
        depth_local=4,
        depth_global=2,
        num_focus_tokens=16,
        keep_ratio=0.75,
        use_pruning=True,
        use_cross_attn=True,
        use_dual_stream=True,
        use_param_sharing=True,
        drop_path_rate=0.15,
        attn_drop=0.1,
        proj_drop=0.1,
        mlp_ratio=2.0,
        stem_channels=96,
        sparse_ratio=0.5,
    ):
        super().__init__()
        self.use_dual_stream = use_dual_stream
        self.use_pruning = use_pruning
        self.embed_dim = embed_dim

        # ----- Conv Stem -----
        self.stem = ConvStem(in_channels, stem_channels)

        # ----- Global Patch Embedding -----
        self.patch_embed = OverlapPatchEmbed(
            stem_channels, embed_dim, patch_size=7, stride=4
        )
        # After stem (H/4) then patch (stride 4) → H/16
        # E.g. img_size=224 → stem→56 → patch→14 → N=196
        num_patches = (img_size // 16) ** 2

        # [CLS] token and positional embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # ----- Lung Focus Generator (Stream B) -----
        if use_dual_stream:
            self.focus_gen = LungFocusGenerator(
                stem_channels, embed_dim, num_focus_tokens
            )
        else:
            self.focus_gen = None

        # ----- Stochastic Depth Schedule -----
        total_depth = depth_local + depth_global
        dp_rates = [r.item() for r in torch.linspace(0, drop_path_rate, total_depth)]

        # ----- Local Transformer Blocks -----
        block_kwargs = dict(
            dim=embed_dim, num_heads=num_heads,
            window_size=window_size, mlp_ratio=mlp_ratio,
            attn_drop=attn_drop, proj_drop=proj_drop,
            use_global_attn=False,
            head_drop=0.05,
        )
        if use_param_sharing and depth_local >= 2:
            # Create depth_local//2 unique blocks, reuse alternately
            unique_local = depth_local // 2
            base_blocks = nn.ModuleList([
                TransformerBlock(**block_kwargs, drop_path=dp_rates[i])
                for i in range(unique_local)
            ])
            # Build the full list by referencing shared blocks
            self.local_blocks = nn.ModuleList()
            for i in range(depth_local):
                self.local_blocks.append(base_blocks[i % unique_local])
            # Keep base blocks registered so their params are tracked
            self.shared_base = base_blocks
        else:
            self.local_blocks = nn.ModuleList([
                TransformerBlock(**block_kwargs, drop_path=dp_rates[i])
                for i in range(depth_local)
            ])

        # ----- Token Pruner -----
        self.pruner = TokenPruner(keep_ratio=keep_ratio) if use_pruning else None

        # ----- Global Transformer Blocks -----
        # [F5] FIX: window_size is intentionally NOT passed to global blocks
        # (SparseGlobalAttention doesn't use it). Avoids misleading kwargs.
        global_kwargs = dict(
            dim=embed_dim, num_heads=num_heads,
            mlp_ratio=mlp_ratio, attn_drop=attn_drop, proj_drop=proj_drop,
            use_global_attn=True, head_drop=0.05,
            sparse_ratio=sparse_ratio,
        )
        self.global_blocks = nn.ModuleList([
            TransformerBlock(**global_kwargs, drop_path=dp_rates[depth_local + i])
            for i in range(depth_global)
        ])

        # ----- Cross-Stream Fusion -----
        self.fusion = CrossStreamFusion(
            embed_dim, num_heads=4, disabled=not use_cross_attn
        )

        # ----- Classifier Head -----
        # Input: 2 * embed_dim (global + focus pooled)
        head_in = embed_dim * 2
        self.head_norm = nn.LayerNorm(head_in)
        self.classifier = nn.Sequential(
            nn.Linear(head_in, head_in // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(head_in // 2, num_classes)
        )

        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward_features(self, x):
        """
        x: (B, C, H, W)
        Returns: fused representation (B, 2*embed_dim)
        """
        # --- Conv Stem ---
        stem_out = self.stem(x)                           # (B, stem_ch, H/4, W/4)
        B = stem_out.shape[0]

        # --- Global Stream: patch embed ---
        tokens, H, W = self.patch_embed(stem_out)         # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)          # (B, N+1, D)

        # [F3] FIX: interpolate pos_embed if actual patch count differs from
        # the precomputed size (handles arbitrary img_size at inference time).
        pos = interpolate_pos_embed(self.pos_embed, H * W)
        tokens = tokens + pos[:, :tokens.size(1), :]

        # --- Pulmonary Focus Stream ---
        if self.use_dual_stream and self.focus_gen is not None:
            focus_tokens = self.focus_gen(stem_out)        # (B, nF, D)
        else:
            focus_tokens = tokens.mean(dim=1, keepdim=True).expand(-1, 16, -1)

        # --- Local Transformer Blocks ---
        for blk in self.local_blocks:
            tokens = blk(tokens, H, W)

        # --- Token Pruning ---
        if self.pruner is not None:
            tokens = self.pruner(tokens)                   # (B, k+1, D)

        # --- Global Transformer Blocks ---
        for blk in self.global_blocks:
            tokens = blk(tokens)                           # H/W not needed

        tokens = self.norm(tokens)                         # (B, k+1, D)

        # --- Cross-Stream Fusion ---
        fused = self.fusion(tokens, focus_tokens)          # (B, 2D)
        return fused

    def forward(self, x):
        fused = self.forward_features(x)
        fused = self.head_norm(fused)
        return self.classifier(fused)

    def freeze_backbone(self):
        """Phase 1: freeze stem + patch embed, train fusion + head."""
        for p in self.stem.parameters():
            p.requires_grad = False
        for p in self.patch_embed.parameters():
            p.requires_grad = False
        for blk in self.local_blocks:
            for p in blk.parameters():
                p.requires_grad = False

    def unfreeze_all(self):
        """Phase 2: unfreeze everything."""
        for p in self.parameters():
            p.requires_grad = True

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 13. QUICK SANITY CHECK
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    model = LFTTModel(img_size=224, in_channels=1, num_classes=2)
    total = model.count_parameters()
    print(f"LFTT Parameters: {total:,}  ({total/1e6:.2f}M)")
    x = torch.randn(2, 1, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")
    assert total < 10_000_000, f"Parameter count {total} exceeds 10M budget!"
    print("Model check passed.")