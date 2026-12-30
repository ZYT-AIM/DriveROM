import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from .wan_video_camera_controller import EgoMotionEmbedder
from ..core.gradient import gradient_checkpoint_forward

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    
    
def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        if isinstance(x,tuple):
            x = x[0]
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", n=num_heads)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def get_compressed_freqs_cis_3d(dim: int, f: int, h: int, w: int, theta: float = 10000.0):
    """RoPE for HyDRA memory tokens, with a 2x stride on F, H, and W."""
    t_pos = torch.arange(f, dtype=torch.float32) * 2 + 0.5
    h_pos = torch.arange(h, dtype=torch.float32) * 2
    w_pos = torch.arange(w, dtype=torch.float32) * 2

    def precompute_1d(d, pos):
        freqs = 1.0 / (theta ** (torch.arange(0, d, 2)[: (d // 2)].float() / d))
        freqs = torch.outer(pos, freqs)
        return torch.polar(torch.ones_like(freqs), freqs)

    f_dim = dim - 2 * (dim // 3)
    h_dim = dim // 3
    w_dim = dim // 3
    f_freqs = precompute_1d(f_dim, t_pos).view(f, 1, 1, -1).expand(f, h, w, -1)
    h_freqs = precompute_1d(h_dim, h_pos).view(1, h, 1, -1).expand(f, h, w, -1)
    w_freqs = precompute_1d(w_dim, w_pos).view(1, 1, w, -1).expand(f, h, w, -1)
    return torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).reshape(f * h * w, 1, -1)


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_torch_norm = False
        self.normalized_shape = (dim,)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        if self.use_torch_norm:
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        else:        
            return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class RetrievalAttention(nn.Module):
    def __init__(self, num_heads, top_k=5, window_size=3):
        super().__init__()
        self.num_heads = num_heads
        self.top_k = top_k
        self.window_size = window_size
    
    def forward(self, q_tgt, k_tgt, v_tgt, k_ctx, v_ctx, similarity, num_tgt, num_ctx, frame_hw):
        B, seq_len, dim = q_tgt.shape
        F_tgt, F_ctx, HW, H = num_tgt, num_ctx, frame_hw, self.num_heads

        q_tgt = rearrange(q_tgt, 'b (f hw) d -> b f hw d', f=F_tgt, hw=HW)
        k_tgt = rearrange(k_tgt, 'b (f hw) d -> b f hw d', f=F_tgt, hw=HW)
        v_tgt = rearrange(v_tgt, 'b (f hw) d -> b f hw d', f=F_tgt, hw=HW)

        k_ctx = rearrange(k_ctx, 'b (f hw) d -> b f hw d', f=F_ctx, hw=HW)
        v_ctx = rearrange(v_ctx, 'b (f hw) d -> b f hw d', f=F_ctx, hw=HW)
        k_full = torch.cat([k_ctx, k_tgt], dim=1)
        v_full = torch.cat([v_ctx, v_tgt], dim=1)

        window_size = min(self.window_size, F_tgt)
        radius = window_size // 2
        indices = torch.arange(F_tgt, device=q_tgt.device)
        start_indices = (indices - radius).clamp(min=0, max=max(0, F_tgt - window_size))
        window_range = torch.arange(window_size, device=q_tgt.device)
        local_indices = start_indices.unsqueeze(1) + window_range.unsqueeze(0)
        local_indices_expanded = local_indices.unsqueeze(0).expand(B, F_tgt, -1)
        win_start = start_indices.unsqueeze(1)
        win_end = win_start + window_size - 1

        # Only the TARGET tokens share frames with the local window and must be masked out of topk 
        # to avoid double-counting. CONTEXT tokens are never masked.
        tgt_token_idx = torch.arange(F_tgt, device=q_tgt.device).unsqueeze(0)
        is_inside_tgt = (tgt_token_idx >= win_start) & (tgt_token_idx <= win_end)  # [F_tgt, F_tgt]
        is_inside_ctx = torch.zeros(F_tgt, F_ctx, device=q_tgt.device, dtype=torch.bool)
        is_inside = torch.cat([is_inside_ctx, is_inside_tgt], dim=1)  # [F_tgt, F_ctx + F_tgt]
        mask = is_inside.unsqueeze(0).expand(B, F_tgt, F_ctx + F_tgt)
        similarity_masked = similarity.masked_fill(mask, -1e9)
        topk_values, topk_indices = torch.topk(similarity_masked, k=self.top_k, dim=-1)

        # Gather local: [B, F_tgt, W, HW, d]
        b_idx = torch.arange(B, device=q_tgt.device)[:, None, None]
        k_local = k_tgt[b_idx, local_indices_expanded]
        v_local = v_tgt[b_idx, local_indices_expanded]
        # Gather topk: [B, F_tgt, K, HW, d]
        k_selected = k_full[b_idx, topk_indices]
        v_selected = v_full[b_idx, topk_indices]

        k_all = torch.cat([k_local, k_selected], dim=2)          # [B, F_tgt, W+K, HW, d]
        v_all = torch.cat([v_local, v_selected], dim=2)
        k_all = rearrange(k_all, 'b f n hw d -> (b f) (n hw) d')
        v_all = rearrange(v_all, 'b f n hw d -> (b f) (n hw) d')
        q_flat = rearrange(q_tgt, 'b f hw d -> (b f) hw d')
        out = flash_attention(q=q_flat, k=k_all, v=v_all, num_heads=self.num_heads)
        output = rearrange(out, '(b f) hw d -> b (f hw) d', b=B)
        return output


class MemoryTokenizer(nn.Module):
    """2x3D convolution that compresses DiT tokens along F, H, and W."""

    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv3d(dim, dim, kernel_size=(2, 2, 2), stride=(2, 2, 2))

    def forward(self, x):
        return self.conv(x)


class DynamicRetrievalAttention(nn.Module):
    """Local full-resolution window plus top-k compressed memory tokens."""

    def __init__(self, num_heads, top_k=10, window_size=5):
        super().__init__()
        self.num_heads = num_heads
        self.top_k = top_k
        self.window_size = window_size

    def forward(self, q, k, v, similarity, k_comp, v_comp, num_frames, frame_hw):
        B, _, dim = q.shape
        F, HW = num_frames, frame_hw
        window_size = min(self.window_size, F)

        q_frames = rearrange(q, 'b (f hw) d -> b f hw d', f=F, hw=HW)
        k_frames = rearrange(k, 'b (f hw) d -> b f hw d', f=F, hw=HW)
        v_frames = rearrange(v, 'b (f hw) d -> b f hw d', f=F, hw=HW)

        F_comp = int(similarity.shape[-1])
        HW_comp = k_comp.shape[1] // F_comp
        k_comp_frames = rearrange(k_comp, 'b (f hw) d -> b f hw d', f=F_comp, hw=HW_comp)
        v_comp_frames = rearrange(v_comp, 'b (f hw) d -> b f hw d', f=F_comp, hw=HW_comp)

        radius = window_size // 2
        indices = torch.arange(F, device=q.device)
        start_indices = (indices - radius).clamp(min=0, max=max(0, F - window_size))
        window_range = torch.arange(window_size, device=q.device)
        local_indices = start_indices.unsqueeze(1) + window_range.unsqueeze(0)
        local_indices_expanded = local_indices.unsqueeze(0).expand(B, F, -1)
        win_start = start_indices.unsqueeze(1)
        win_end = win_start + window_size - 1

        token_indices = torch.arange(F_comp, device=q.device)
        stride_f = max(1, int(round((F - 2) / (F_comp - 1)))) if F_comp > 1 else 1
        token_start = token_indices * stride_f
        token_end = token_start + 1
        is_inside = (token_start.unsqueeze(0) >= win_start) & (token_end.unsqueeze(0) <= win_end)
        similarity_masked = similarity.masked_fill(is_inside.unsqueeze(0).expand(B, F, F_comp), -1e9)
        top_k = min(self.top_k, F_comp)
        _, topk_indices = torch.topk(similarity_masked, k=top_k, dim=-1)

        b_idx = torch.arange(B, device=q.device)[:, None, None]
        k_local = rearrange(k_frames[b_idx, local_indices_expanded], 'b f w hw d -> (b f) (w hw) d')
        v_local = rearrange(v_frames[b_idx, local_indices_expanded], 'b f w hw d -> (b f) (w hw) d')
        k_selected = rearrange(k_comp_frames[b_idx, topk_indices], 'b f k hwc d -> (b f) (k hwc) d')
        v_selected = rearrange(v_comp_frames[b_idx, topk_indices], 'b f k hwc d -> (b f) (k hwc) d')
        k_all = torch.cat([k_local, k_selected], dim=1)
        v_all = torch.cat([v_local, v_selected], dim=1)
        q_flat = rearrange(q_frames, 'b f hw d -> (b f) hw d')
        out = flash_attention(q=q_flat, k=k_all, v=v_all, num_heads=self.num_heads)
        return rearrange(out, '(b f) hw d -> b (f hw) d', b=B)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

    def forward(self, x, freqs, grid_size=None, f_ctx=None):
        f, h, w = grid_size

        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)

        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None:
            x_3d = rearrange(x, 'b (nf nh nw) c -> b c nf nh nw', nf=f, nh=h, nw=w)
            x_token = tokenizer(x_3d)
            f_comp, h_comp, w_comp = x_token.shape[2:]
            x_token_flat = rearrange(x_token, 'b c nf nh nw -> b (nf nh nw) c')
            k_comp = self.norm_k(self.k(x_token_flat))
            v_comp = self.v(x_token_flat)
            freqs_comp = get_compressed_freqs_cis_3d(self.head_dim, f_comp, h_comp, w_comp).to(x.device)

            q_repr = rearrange(q, 'b (nf nh nw) d -> b nf nh nw d', nf=f, nh=h, nw=w).mean(dim=(2, 3))
            k_comp_repr = rearrange(k_comp, 'b (nf nh nw) d -> b nf nh nw d', nf=f_comp, nh=h_comp, nw=w_comp).mean(dim=(2, 3))
            similarity = torch.matmul(q_repr, k_comp_repr.transpose(-2, -1))

            q = rope_apply(q, freqs, self.num_heads)
            k = rope_apply(k, freqs, self.num_heads)
            k_comp = rope_apply(k_comp, freqs_comp, self.num_heads)
            x = self.attn(q, k, v, similarity, k_comp, v_comp, num_frames=f, frame_hw=h * w)
            return self.o(x)

        # No context: standard full self-attention over target.
        if not f_ctx:
            q = rope_apply(q, freqs, self.num_heads)
            k = rope_apply(k, freqs, self.num_heads)
            return self.o(flash_attention(q=q, k=k, v=v, num_heads=self.num_heads))

        hw = h * w
        ctx_seq = f_ctx * hw
        f_tgt = f - f_ctx

        # --- Context: standard full flash attention, sees only itself --- #
        q_ctx = rope_apply(q[:, :ctx_seq], freqs[:ctx_seq], self.num_heads)
        k_ctx = rope_apply(k[:, :ctx_seq], freqs[:ctx_seq], self.num_heads)
        v_ctx = v[:, :ctx_seq]
        context_updated = flash_attention(q=q_ctx, k=k_ctx, v=v_ctx, num_heads=self.num_heads)

        # --- Target: retrieval over all tokens --- #
        q_repr = rearrange(q[:, ctx_seq:], 'b (f h w) d -> b f h w d', f=f_tgt, h=h, w=w).mean(dim=(2, 3))
        k_repr = rearrange(k, 'b (f h w) d -> b f h w d', f=f, h=h, w=w).mean(dim=(2, 3))
        similarity = torch.matmul(q_repr, k_repr.transpose(-2, -1))  # [B, f_tgt, f]

        q_tgt = rope_apply(q[:, ctx_seq:], freqs[ctx_seq:], self.num_heads)
        k_tgt = rope_apply(k[:, ctx_seq:], freqs[ctx_seq:], self.num_heads)
        v_tgt = v[:, ctx_seq:]
        target_updated = self.attn(
            q_tgt, k_tgt, v_tgt, k_ctx, v_ctx, similarity, num_tgt=f_tgt, num_ctx=f_ctx, frame_hw=hw
        )

        x_updated = torch.cat([context_updated, target_updated], dim=1)

        return self.o(x_updated)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual


class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(self, x, context, t_mod, freqs, grid_size=None, f_ctx=None, abs_rt_input=None):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
            )

        input_x = modulate(self.norm1(x), shift_msa, scale_msa)

        f, h, w = grid_size
        if abs_rt_input is not None:
            input_x = rearrange(input_x, 'b (f h w) c -> b c f h w', f=f, h=h, w=w)
            if f_ctx:
                emb_ctx = self.cam_encoder_ctx(abs_rt_input[:, :f_ctx])  # [B, F_ctx, dim]
                emb_ctx = emb_ctx.permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x[:, :, :f_ctx] = input_x[:, :, :f_ctx] + emb_ctx
                emb_tgt = self.cam_encoder_tgt(abs_rt_input[:, f_ctx:])  # [B, F_tgt, dim]
                emb_tgt = emb_tgt.permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x[:, :, f_ctx:] = input_x[:, :, f_ctx:] + emb_tgt
            else:
                emb_tgt = self.cam_encoder_tgt(abs_rt_input)
                emb_tgt = emb_tgt.permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x = input_x + emb_tgt
            input_x = rearrange(input_x, 'b c f h w -> b (f h w) c')

        attn_out = self.self_attn(input_x, freqs, grid_size=grid_size, f_ctx=f_ctx)
        if getattr(self, "hydra", False):
            attn_out = self.projector(attn_out)

        x = self.gate(x, gate_msa, attn_out)

        # Text cross-attention covers the whole clip when HyDRA is enabled.
        if f_ctx and not getattr(self, "hydra", False):
            ctx_seq = f_ctx * h * w
            x_tgt = x[:, ctx_seq:] + self.cross_attn(self.norm3(x[:, ctx_seq:]), context)
            x = torch.cat([x[:, :ctx_seq], x_tgt], dim=1)
        else:
            x = x + self.cross_attn(self.norm3(x), context)

        # FFN: applied to the whole sequence with the same time-step modulation
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        return x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod, grid_size=None):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)  # [B, F, dim]
            scale = scale.squeeze(2)  # [B, F, dim]
            if grid_size is not None and shift.shape[1] != x.shape[1]:
                _f, _h, _w = grid_size
                _hw = _h * _w
                x_r = rearrange(self.norm(x), 'b (f hw) c -> b f hw c', hw=_hw)
                x_r = x_r * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2)
                x = self.head(rearrange(x_r, 'b f hw c -> b (f hw) c'))
            else:
                x = self.head(self.norm(x) * (1 + scale) + shift)
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


def init_extra_modules(dit, top_k=5, window_size=3, hydra=False):
    dim = dit.blocks[0].self_attn.q.weight.shape[0]
    num_heads = dit.blocks[0].self_attn.num_heads
    dtype = dit.blocks[0].self_attn.q.weight.dtype
    device = dit.blocks[0].self_attn.q.weight.device

    dit.hydra = bool(hydra)
    for block in dit.blocks:
        block.hydra = bool(hydra)
        if hydra:
            block.self_attn.tokenizer = MemoryTokenizer(dim).to(device=device, dtype=dtype)
            block.self_attn.attn = DynamicRetrievalAttention(
                num_heads=num_heads,
                top_k=top_k,
                window_size=window_size,
            )
            block.projector = nn.Linear(dim, dim, device=device, dtype=dtype)
            block.projector.weight.data.copy_(torch.eye(dim, device=device, dtype=dtype))
            block.projector.bias.data.zero_()
        else:
            block.self_attn.attn = RetrievalAttention(
                num_heads=num_heads,
                top_k=top_k,
                window_size=window_size,
            )

        block.cam_encoder_ctx = nn.Linear(12, dim, device=device, dtype=dtype)
        block.cam_encoder_ctx.weight.data.zero_()
        block.cam_encoder_ctx.bias.data.zero_()

        block.cam_encoder_tgt = nn.Linear(12, dim, device=device, dtype=dtype)
        block.cam_encoder_tgt.weight.data.zero_()
        block.cam_encoder_tgt.bias.data.zero_()

    if hydra:
        dit.seperated_timestep = False
    else:
        dit.ego_motion_embedder = EgoMotionEmbedder(
            input_dim=12, out_dim=dim, num_freqs=4,
        ).to(device=device, dtype=dtype)

    return dit


class WanModel(torch.nn.Module):

    _repeated_blocks = ["DiTBlock"]

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        seperated_timestep: bool = True,
        require_vae_embedding: bool = False,
        require_clip_embedding: bool = False,
        fuse_vae_embedding_in_latents: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads

        self.freqs = precompute_freqs_cis_3d(head_dim)

    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                **kwargs,
                ):
        if self.seperated_timestep and self.fuse_vae_embedding_in_latents:
            # Clean-conditioning frames get timestep 0: all context frames plus the
            # target's first frame.
            f_ctx = kwargs.get("context_latent_length", None)
            num_clean = 1 if not f_ctx else f_ctx + 1
            tokens_per_frame = x.shape[3] * x.shape[4] // 4
            timestep = torch.concat([
                torch.zeros((num_clean, tokens_per_frame), dtype=x.dtype, device=x.device),
                torch.ones((x.shape[2] - num_clean, tokens_per_frame), dtype=x.dtype, device=x.device) * timestep
            ]).flatten()
            t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).unsqueeze(0))
            ego_motion = kwargs.get("ego_motion", None)
            if ego_motion is not None:
                # Ego-motion AdaLN: per-latent-frame embedding added to the
                # per-token time embedding (flows into t_mod and the head).
                ego_emb = self.ego_motion_embedder(ego_motion)  # [B, F_lat, dim]
                t = t + torch.repeat_interleave(ego_emb, tokens_per_frame, dim=1)
            t_mod = self.time_projection(t).unflatten(2, (6, self.dim))
        else:
            t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
            t_mod = self.time_projection(t).unflatten(1, (6, self.dim))

        context = self.text_embedding(context)
        
        x = self.patchify(x)
        f, h, w = x.shape[2:]
        grid_size = (f, h, w)

        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()

        f_ctx = kwargs.get("context_latent_length", None)
        abs_rt_input = kwargs.get("abs_rt_input", None)
        
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        for block in self.blocks:
            if self.training:
                x = gradient_checkpoint_forward(
                    block,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    x, context, t_mod, freqs, grid_size, f_ctx, abs_rt_input
                )
            else:
                x = block(x, context, t_mod, freqs, grid_size, f_ctx, abs_rt_input)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
