"""Teacher-forcing AR Wan DiT for DriveROM.

Training sequence layout: ``[ctx | noisy_tgt | clean_tgt]``.

Attention rules:
  - ctx:        full self-attention within ctx only
  - clean_tgt:  block-wise causal self-attention within the clean stream
  - noisy_tgt:  own chunk (C1) + past-clean local window (C2)
                + top-k retrieval over [ctx | strictly-past clean]

Cache:
  - "context"/"anchor" prefill once per video; "denoise" is read-only;
    each chunk ends with exactly one "commit" at t=0 (or aug t).
  - ``cache`` provided -> chunk-by-chunk cached inference, ``mode`` selects
    "context" | "anchor" | "denoise" | "commit"
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from einops import rearrange

from .wan_video_dit import (
    CrossAttention,
    GateModule,
    Head,
    RMSNorm,
    flash_attention,
    precompute_freqs_cis_3d,
    rope_apply,
    sinusoidal_embedding_1d,
)
from .wan_video_camera_controller import EgoMotionEmbedder
from ..core.gradient import gradient_checkpoint_forward


CACHE_MODES = ("context", "anchor", "denoise", "commit")

# Wan2.2-TI2V-5B kwargs for direct AR construction.
TI2V_5B_AR_KWARGS = dict(
    has_image_input=False, patch_size=(1, 2, 2), in_dim=48, dim=3072,
    ffn_dim=14336, freq_dim=256, text_dim=4096, out_dim=48, num_heads=24,
    num_layers=30, eps=1e-6, seperated_timestep=True,
    fuse_vae_embedding_in_latents=True,
)


def _attn(q, k, v, num_heads):
    return flash_attention(
        q=q, k=k, v=v, num_heads=num_heads,
        compatibility_mode=(q.device.type != "cuda"),
    )


def _modulate_per_frame(x, shift, scale, hw):
    """AdaLN with per-frame ``shift/scale`` of shape ``[B, F, dim]``."""
    x_r = rearrange(x, "b (f hw) c -> b f hw c", hw=hw)
    return rearrange(
        x_r * (1 + scale.unsqueeze(2)) + shift.unsqueeze(2),
        "b f hw c -> b (f hw) c",
    )


def _gate_per_frame(x, gate, residual, hw):
    x_r = rearrange(x, "b (f hw) c -> b f hw c", hw=hw)
    r_r = rearrange(residual, "b (f hw) c -> b f hw c", hw=hw)
    return rearrange(x_r + gate.unsqueeze(2) * r_r, "b f hw c -> b (f hw) c")


class CrossAttentionAR(CrossAttention):
    """CrossAttention with CPU-safe attention and optional per-video K/V cache.

    Parameter names match ``CrossAttention`` so checkpoints stay compatible.
    """

    def forward(self, x: torch.Tensor, y: torch.Tensor, kv_cache: Optional[dict] = None):
        if torch.is_grad_enabled():
            kv_cache = None
        q = self.norm_q(self.q(x))
        if kv_cache is not None and kv_cache.get("text_k") is not None:
            k, v = kv_cache["text_k"], kv_cache["text_v"]
        else:
            k = self.norm_k(self.k(y))
            v = self.v(y)
            if kv_cache is not None:
                kv_cache["text_k"], kv_cache["text_v"] = k, v
        return self.o(_attn(q, k, v, self.num_heads))


class CausalRetrievalAttention(nn.Module):
    """Full-res retrieval for AR noisy queries (training TF + cached inference)."""

    def __init__(self, num_heads, top_k=5, window_size=3, chunk_size=1, attn_sink_first_target=True):
        super().__init__()
        self.num_heads = num_heads
        self.top_k = top_k
        self.window_size = window_size
        self.chunk_size = chunk_size
        self.attn_sink_first_target = attn_sink_first_target

    def _past_clean_window(self, F, device):
        """Local-window indices over clean frames for noisy-Q (strictly past chunks)."""
        chunk_id = torch.arange(F, device=device) // max(self.chunk_size, 1)
        end = chunk_id * max(self.chunk_size, 1) - 1
        start = (end - self.window_size + 1).clamp(min=0)
        offsets = torch.arange(self.window_size, device=device)
        raw = start.unsqueeze(1) + offsets.unsqueeze(0)
        valid = (raw <= end.unsqueeze(1)) & (end.unsqueeze(1) >= 0)
        indices = raw.clamp(min=0, max=max(F - 1, 0))
        return indices, valid

    def retrieve(
        self,
        q_noisy, k_noisy, v_noisy,
        k_clean, v_clean,
        k_ctx, v_ctx,
        similarity,
        num_frames, num_ctx, frame_hw,
    ):
        """Training TF path. ``similarity``: ``[B, F_tgt, F_ctx + F_tgt]`` over
        pre-RoPE key means of ``[ctx | clean_tgt]``. Future clean is banned."""
        B, _, dim = q_noisy.shape
        F, HW, H = num_frames, frame_hw, self.num_heads
        F_ctx = num_ctx
        chunk_size = max(self.chunk_size, 1)

        q_frames = rearrange(q_noisy, "b (f hw) d -> b f hw d", f=F, hw=HW)
        kn = rearrange(k_noisy, "b (f hw) d -> b f hw d", f=F, hw=HW)
        vn = rearrange(v_noisy, "b (f hw) d -> b f hw d", f=F, hw=HW)
        kc = rearrange(k_clean, "b (f hw) d -> b f hw d", f=F, hw=HW)
        vc = rearrange(v_clean, "b (f hw) d -> b f hw d", f=F, hw=HW)
        if F_ctx > 0:
            k_pool = torch.cat([rearrange(k_ctx, "b (f hw) d -> b f hw d", f=F_ctx, hw=HW), kc], dim=1)
            v_pool = torch.cat([rearrange(v_ctx, "b (f hw) d -> b f hw d", f=F_ctx, hw=HW), vc], dim=1)
        else:
            k_pool, v_pool = kc, vc

        chunk_id = torch.arange(F, device=q_noisy.device) // chunk_size
        chunk_first = chunk_id * chunk_size
        chunk_last = ((chunk_id + 1) * chunk_size - 1).clamp(max=F - 1)
        peer_offsets = torch.arange(chunk_size, device=q_noisy.device)
        peer_indices = (chunk_first.unsqueeze(1) + peer_offsets.unsqueeze(0)).clamp(max=F - 1)
        peer_valid = peer_indices <= chunk_last.unsqueeze(1)

        past_clean_indices, past_clean_valid = self._past_clean_window(F, q_noisy.device)

        # Ban clean frames not strictly before the query chunk.
        clean_idx = torch.arange(F, device=q_noisy.device)
        is_future_clean = clean_idx.unsqueeze(0) >= chunk_first.unsqueeze(1)      # [F, F]
        is_ctx = torch.zeros(F, F_ctx, device=q_noisy.device, dtype=torch.bool)
        mask = torch.cat([is_ctx, is_future_clean], dim=1).unsqueeze(0).expand(B, F, F_ctx + F)
        sim_masked = similarity.masked_fill(mask, -1e9)
        k_eff = min(self.top_k, F_ctx + F)
        _, topk_indices = torch.topk(sim_masked, k=k_eff, dim=-1)

        n_valid_peer = peer_valid.sum(dim=1).tolist()
        n_valid_c2 = past_clean_valid.sum(dim=1).tolist()
        batch_idx = torch.arange(B, device=q_noisy.device).unsqueeze(1).expand(-1, k_eff)

        output = torch.zeros(B, F, HW, dim, device=q_noisy.device, dtype=q_noisy.dtype)
        q_mh = rearrange(q_frames, "b f hw (h d) -> b f h hw d", h=H)

        k_anchor = kc[:, 0] if self.attn_sink_first_target else None
        v_anchor = vc[:, 0] if self.attn_sink_first_target else None

        for f_idx in range(F):
            parts_k, parts_v = [], []
            if self.attn_sink_first_target:
                parts_k.append(k_anchor)
                parts_v.append(v_anchor)
            if n_valid_peer[f_idx] > 0:
                p_idx = peer_indices[f_idx][peer_valid[f_idx]]
                parts_k.append(rearrange(kn[:, p_idx], "b c hw d -> b (c hw) d"))
                parts_v.append(rearrange(vn[:, p_idx], "b c hw d -> b (c hw) d"))
            if n_valid_c2[f_idx] > 0:
                c_idx = past_clean_indices[f_idx][past_clean_valid[f_idx]]
                parts_k.append(rearrange(kc[:, c_idx], "b w hw d -> b (w hw) d"))
                parts_v.append(rearrange(vc[:, c_idx], "b w hw d -> b (w hw) d"))
            t_idx = topk_indices[:, f_idx]
            parts_k.append(rearrange(k_pool[batch_idx, t_idx], "b k hw d -> b (k hw) d"))
            parts_v.append(rearrange(v_pool[batch_idx, t_idx], "b k hw d -> b (k hw) d"))

            q_flat = rearrange(q_mh[:, f_idx], "b h hw d -> b hw (h d)")
            output[:, f_idx] = _attn(
                q_flat, torch.cat(parts_k, dim=1), torch.cat(parts_v, dim=1), self.num_heads,
            )
        return rearrange(output, "b f hw d -> b (f hw) d")

    def retrieve_cached(
        self,
        q_noisy, k_noisy, v_noisy,
        k_pool, v_pool,
        similarity,
        num_frames_q, f_ctx, n_clean, frame_hw,
        rel_chunk_first,
    ):
        """Cached inference path.

        ``k_pool``/``v_pool``: ``[B, f_ctx + n_clean, hw, dim]`` views into the
        preallocated history cache (ctx slots then committed clean slots).
        ``similarity``: ``[B, F_q, f_ctx + n_clean]`` from pre-RoPE key means.
        ``rel_chunk_first``: the chunk's first frame in clean-target coords
        (0 = anchor, 1 = first generated latent, ...).
        """
        B, _, dim = q_noisy.shape
        F_q, HW, H = num_frames_q, frame_hw, self.num_heads
        F_pool = f_ctx + n_clean

        kn = rearrange(k_noisy, "b (f hw) d -> b f hw d", f=F_q, hw=HW)
        vn = rearrange(v_noisy, "b (f hw) d -> b f hw d", f=F_q, hw=HW)

        # Ban committed clean slots not strictly before this chunk.
        pool_idx = torch.arange(F_pool, device=q_noisy.device)
        banned = pool_idx >= (f_ctx + rel_chunk_first)
        banned[:f_ctx] = False
        sim_masked = similarity.masked_fill(banned.view(1, 1, -1), -1e9)
        k_eff = min(self.top_k, F_pool)
        _, topk_indices = torch.topk(sim_masked, k=k_eff, dim=-1)
        batch_idx = torch.arange(B, device=q_noisy.device).unsqueeze(1).expand(-1, k_eff)

        w = min(self.window_size, n_clean)
        c2_slots = torch.arange(f_ctx + n_clean - w, f_ctx + n_clean, device=q_noisy.device)

        output = torch.zeros(B, F_q, HW, dim, device=q_noisy.device, dtype=q_noisy.dtype)
        q_mh = rearrange(
            rearrange(q_noisy, "b (f hw) d -> b f hw d", f=F_q, hw=HW),
            "b f hw (h d) -> b f h hw d", h=H,
        )

        use_anchor = self.attn_sink_first_target and rel_chunk_first >= 1
        for f_idx in range(F_q):
            parts_k, parts_v = [], []
            if use_anchor:
                parts_k.append(k_pool[:, f_ctx])                      # clean slot 0 = anchor
                parts_v.append(v_pool[:, f_ctx])
            # C1: all noisy frames of the current chunk.
            parts_k.append(rearrange(kn, "b c hw d -> b (c hw) d"))
            parts_v.append(rearrange(vn, "b c hw d -> b (c hw) d"))
            # C2: local window over the last committed clean frames.
            parts_k.append(rearrange(k_pool[:, c2_slots], "b w hw d -> b (w hw) d"))
            parts_v.append(rearrange(v_pool[:, c2_slots], "b w hw d -> b (w hw) d"))
            # Top-k retrieval over [ctx | past clean].
            t_idx = topk_indices[:, f_idx]
            parts_k.append(rearrange(k_pool[batch_idx, t_idx], "b k hw d -> b (k hw) d"))
            parts_v.append(rearrange(v_pool[batch_idx, t_idx], "b k hw d -> b (k hw) d"))

            q_flat = rearrange(q_mh[:, f_idx], "b h hw d -> b hw (h d)")
            output[:, f_idx] = _attn(
                q_flat, torch.cat(parts_k, dim=1), torch.cat(parts_v, dim=1), self.num_heads,
            )
        return rearrange(output, "b f hw d -> b (f hw) d")


class SelfAttentionAR(nn.Module):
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
        self.attn = CausalRetrievalAttention(num_heads)

    def forward(
        self, x, freqs, grid_size, f_ctx, f_tgt,
        cache_state=None, block_cache=None, mode=None, frame_start=0, n_clean=None,
    ):
        if cache_state is None:
            return self._train_attention(x, freqs, grid_size, f_ctx, f_tgt)
        return self._cached_attention(
            x, freqs, grid_size, cache_state, block_cache, mode, frame_start, n_clean,
        )

    # ------------------------------ training ------------------------------

    def _clean_blockwise_causal(self, q_clean, k_clean, v_clean, f_tgt, hw, chunk_size):
        num_chunks = (f_tgt + chunk_size - 1) // chunk_size
        out = torch.zeros_like(q_clean)
        for c in range(num_chunks):
            start, end = c * chunk_size, min((c + 1) * chunk_size, f_tgt)
            q_s, q_e = start * hw, end * hw
            out[:, q_s:q_e] = _attn(
                q_clean[:, q_s:q_e], k_clean[:, :q_e], v_clean[:, :q_e], self.num_heads,
            )
        return out

    def _train_attention(self, x, freqs, grid_size, f_ctx, f_tgt):
        """TF attention on the sequence ``[ctx | noisy | clean]``."""
        f, h, w = grid_size
        hw = h * w
        assert f == f_ctx + 2 * f_tgt

        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)

        ctx_seq = f_ctx * hw
        tgt_seq = f_tgt * hw
        noisy_start, noisy_end = ctx_seq, ctx_seq + tgt_seq
        clean_start, clean_end = noisy_end, noisy_end + tgt_seq
        chunk_size = max(self.attn.chunk_size, 1)

        # Context: full self-attn within itself.
        q_ctx = rope_apply(q[:, :ctx_seq], freqs[:ctx_seq], self.num_heads)
        k_ctx = rope_apply(k[:, :ctx_seq], freqs[:ctx_seq], self.num_heads)
        v_ctx = v[:, :ctx_seq]
        context_updated = _attn(q_ctx, k_ctx, v_ctx, self.num_heads)

        # Clean: block-wise causal.
        freqs_clean = freqs[clean_start:clean_end]
        q_clean = rope_apply(q[:, clean_start:clean_end], freqs_clean, self.num_heads)
        k_clean = rope_apply(k[:, clean_start:clean_end], freqs_clean, self.num_heads)
        v_clean = v[:, clean_start:clean_end]
        clean_updated = self._clean_blockwise_causal(q_clean, k_clean, v_clean, f_tgt, hw, chunk_size)

        # Noisy: C1 + C2 + top-k over [ctx | clean].
        freqs_noisy = freqs[noisy_start:noisy_end]
        q_noisy_raw = q[:, noisy_start:noisy_end]
        q_noisy = rope_apply(q_noisy_raw, freqs_noisy, self.num_heads)
        k_noisy = rope_apply(k[:, noisy_start:noisy_end], freqs_noisy, self.num_heads)
        v_noisy = v[:, noisy_start:noisy_end]

        # Similarity from PRE-RoPE per-frame means (must match cached inference).
        q_repr = rearrange(q_noisy_raw, "b (f h w) d -> b f h w d", f=f_tgt, h=h, w=w).mean(dim=(2, 3))
        k_clean_repr = rearrange(k[:, clean_start:clean_end], "b (f h w) d -> b f h w d", f=f_tgt, h=h, w=w).mean(dim=(2, 3))
        if f_ctx > 0:
            k_ctx_repr = rearrange(k[:, :ctx_seq], "b (f h w) d -> b f h w d", f=f_ctx, h=h, w=w).mean(dim=(2, 3))
            k_repr = torch.cat([k_ctx_repr, k_clean_repr], dim=1)
        else:
            k_repr = k_clean_repr
        similarity = torch.matmul(q_repr, k_repr.transpose(-2, -1))

        noisy_updated = self.attn.retrieve(
            q_noisy=q_noisy, k_noisy=k_noisy, v_noisy=v_noisy,
            k_clean=k_clean, v_clean=v_clean,
            k_ctx=k_ctx, v_ctx=v_ctx,
            similarity=similarity,
            num_frames=f_tgt, num_ctx=f_ctx, frame_hw=hw,
        )
        return self.o(torch.cat([context_updated, noisy_updated, clean_updated], dim=1))

    # ------------------------------ cached inference ------------------------------

    def _cached_attention(self, x, freqs, grid_size, cache_state, block_cache, mode, frame_start, n_clean=None):
        N, h, w = grid_size
        hw = h * w
        f_ctx = cache_state["f_ctx"]
        # n_clean must be frozen at call time (passed explicitly).
        if n_clean is None:
            n_clean = cache_state["n_clean"]
        # Cache-writing modes must not be part of an autograd graph.
        if mode in ("context", "anchor", "commit"):
            assert not torch.is_grad_enabled(), f"cache-writing mode {mode!r} requires no_grad"

        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        # Pre-RoPE per-frame key means feed retrieval similarity (train parity).
        k_repr_raw = rearrange(k, "b (f hw) d -> b f hw d", f=N, hw=hw).mean(dim=2)
        q_roped = rope_apply(q, freqs, self.num_heads)
        k_roped = rope_apply(k, freqs, self.num_heads)

        k_by = rearrange(k_roped, "b (f hw) d -> b f hw d", f=N, hw=hw)
        v_by = rearrange(v, "b (f hw) d -> b f hw d", f=N, hw=hw)

        if mode == "context":
            assert frame_start == 0 and N == f_ctx
            out = _attn(q_roped, k_roped, v, self.num_heads)
            block_cache["k_hist"][:, :N] = k_by
            block_cache["v_hist"][:, :N] = v_by
            block_cache["k_repr"][:, :N] = k_repr_raw
            return self.o(out)

        if mode == "anchor":
            rel = frame_start - f_ctx
            assert N == 1 and rel == 0 and n_clean == 0
            out = _attn(q_roped, k_roped, v, self.num_heads)
            block_cache["k_hist"][:, f_ctx:f_ctx + 1] = k_by
            block_cache["v_hist"][:, f_ctx:f_ctx + 1] = v_by
            block_cache["k_repr"][:, f_ctx:f_ctx + 1] = k_repr_raw
            return self.o(out)

        if mode == "commit":
            rel = frame_start - f_ctx
            assert n_clean >= 1 and rel == n_clean, (
                f"commit out of order: rel={rel}, n_clean={n_clean}"
            )
            # Write own K/V first, then attend over [clean_0 .. clean_{rel+N})
            # as one contiguous view — block-wise causal, zero-copy.
            block_cache["k_hist"][:, f_ctx + rel:f_ctx + rel + N] = k_by
            block_cache["v_hist"][:, f_ctx + rel:f_ctx + rel + N] = v_by
            block_cache["k_repr"][:, f_ctx + rel:f_ctx + rel + N] = k_repr_raw
            k_hist = block_cache["k_hist"][:, f_ctx:f_ctx + rel + N].flatten(1, 2)
            v_hist = block_cache["v_hist"][:, f_ctx:f_ctx + rel + N].flatten(1, 2)
            out = _attn(q_roped, k_hist, v_hist, self.num_heads)
            return self.o(out)

        if mode == "denoise":
            rel = frame_start - f_ctx
            assert n_clean >= 1 and rel == n_clean, (
                f"denoise out of order: rel={rel}, n_clean={n_clean}"
            )
            q_repr = rearrange(q, "b (f hw) d -> b f hw d", f=N, hw=hw).mean(dim=2)
            k_repr_pool = block_cache["k_repr"][:, :f_ctx + n_clean]
            if torch.is_grad_enabled():
                k_repr_pool = k_repr_pool.clone()
            similarity = torch.matmul(q_repr, k_repr_pool.transpose(-2, -1))
            out = self.attn.retrieve_cached(
                q_noisy=q_roped, k_noisy=k_roped, v_noisy=v,
                k_pool=block_cache["k_hist"][:, :f_ctx + n_clean],
                v_pool=block_cache["v_hist"][:, :f_ctx + n_clean],
                similarity=similarity,
                num_frames_q=N, f_ctx=f_ctx, n_clean=n_clean, frame_hw=hw,
                rel_chunk_first=rel,
            )
            return self.o(out)

        raise ValueError(f"unknown cache mode: {mode}")


class DiTBlockAR(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.self_attn = SelfAttentionAR(dim, num_heads, eps)
        self.cross_attn = CrossAttentionAR(dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)
        self.gate = GateModule()

    def forward(
        self, x, context, t_mod, freqs, grid_size, f_ctx, f_tgt,
        abs_rt_input=None,
        cache_state=None, block_cache=None, mode=None, frame_start=0, n_clean=None,
    ):
        f, h, w = grid_size
        hw = h * w
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=2)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
            shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
        )

        input_x = _modulate_per_frame(self.norm1(x), shift_msa, scale_msa, hw)

        if abs_rt_input is not None:
            input_x = rearrange(input_x, "b (f h w) c -> b c f h w", f=f, h=h, w=w)
            if cache_state is not None:
                enc = self.cam_encoder_ctx if mode == "context" else self.cam_encoder_tgt
                emb = enc(abs_rt_input).permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x = input_x + emb
            elif f_ctx > 0:
                emb_ctx = self.cam_encoder_ctx(abs_rt_input[:, :f_ctx])
                emb_ctx = emb_ctx.permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x[:, :, :f_ctx] = input_x[:, :, :f_ctx] + emb_ctx
                emb_tgt = self.cam_encoder_tgt(abs_rt_input[:, f_ctx:])
                emb_tgt = emb_tgt.permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x[:, :, f_ctx:] = input_x[:, :, f_ctx:] + emb_tgt
            else:
                emb_tgt = self.cam_encoder_tgt(abs_rt_input)
                emb_tgt = emb_tgt.permute(0, 2, 1).unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, h, w)
                input_x = input_x + emb_tgt
            input_x = rearrange(input_x, "b c f h w -> b (f h w) c")

        attn_out = self.self_attn(
            input_x, freqs, grid_size=grid_size, f_ctx=f_ctx, f_tgt=f_tgt,
            cache_state=cache_state, block_cache=block_cache, mode=mode,
            frame_start=frame_start, n_clean=n_clean,
        )
        x = _gate_per_frame(x, gate_msa, attn_out, hw)

        # Text cross-attn: skip ctx (both paths). Cached path reuses text K/V.
        if cache_state is not None:
            if mode != "context":
                x = x + self.cross_attn(self.norm3(x), context, kv_cache=block_cache)
        elif f_ctx > 0:
            ctx_seq = f_ctx * hw
            x_tgt = x[:, ctx_seq:] + self.cross_attn(self.norm3(x[:, ctx_seq:]), context)
            x = torch.cat([x[:, :ctx_seq], x_tgt], dim=1)
        else:
            x = x + self.cross_attn(self.norm3(x), context)

        input_x = _modulate_per_frame(self.norm2(x), shift_mlp, scale_mlp, hw)
        x = _gate_per_frame(x, gate_mlp, self.ffn(input_x), hw)
        return x


class WanModelAR(torch.nn.Module):
    """AR teacher-forcing Wan DiT. Weight-compatible with the bidirectional WanModel."""

    _repeated_blocks = ["DiTBlockAR"]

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

        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlockAR(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)

    def patchify(self, x: torch.Tensor):
        return self.patch_embedding(x)

    def unpatchify(self, x: torch.Tensor, grid_size: Tuple[int, int, int]):
        return rearrange(
            x, "b (f h w) (x y z c) -> b c (f x) (h y) (w z)",
            f=grid_size[0], h=grid_size[1], w=grid_size[2],
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2],
        )

    def _embed_time(self, t_bf: torch.Tensor, ego_motion, dtype):
        """``t_bf``: ``[B, F]`` -> ``(t_emb [B,F,dim], t_mod [B,F,6,dim])``."""
        b, fx = t_bf.shape
        emb = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t_bf.reshape(-1)).to(dtype)
        ).unflatten(0, (b, fx))
        if ego_motion is not None:
            emb = emb + self.ego_motion_embedder(ego_motion)
        mod = self.time_projection(emb).unflatten(2, (6, self.dim))
        return emb, mod

    def _freqs_for_range(self, f_start, f_end, h, w, device):
        fsz = f_end - f_start
        ff = self.freqs[0][f_start:f_end].view(fsz, 1, 1, -1).expand(fsz, h, w, -1)
        hh = self.freqs[1][:h].view(1, h, 1, -1).expand(fsz, h, w, -1)
        ww = self.freqs[2][:w].view(1, 1, w, -1).expand(fsz, h, w, -1)
        return torch.cat([ff, hh, ww], dim=-1).reshape(fsz * h * w, 1, -1).to(device)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clean_x: Optional[torch.Tensor] = None,
        aug_t: Optional[torch.Tensor] = None,
        context_latent_length: int = 0,
        abs_rt_input: Optional[torch.Tensor] = None,
        ego_motion: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        cache: Optional[dict] = None,
        mode: Optional[str] = None,
        frame_start: int = 0,
        **_ignored,
    ):
        """Single entry point.

        Training (``cache is None``): requires ``clean_x`` + ``aug_t``; ``x`` is
        the noisy stream ``[B, C, ctx+f_tgt, H, W]``; returns flow prediction
        ``[B, C_out, ctx+f_tgt, H, W]`` with zeros on ctx.

        Cached inference (``cache`` from `init_cache`): ``x`` is one chunk
        ``[B, C, N, H, W]``; ``mode`` in {"context","anchor","denoise","commit"};
        returns flow prediction only for "denoise", else None.
        """
        if cache is None:
            assert clean_x is not None and aug_t is not None, "training requires clean_x + aug_t"
            return self._forward_train(
                x, timestep, clean_x, aug_t, context, context_latent_length,
                abs_rt_input, ego_motion,
                use_gradient_checkpointing, use_gradient_checkpointing_offload,
            )
        assert mode in CACHE_MODES, f"mode must be one of {CACHE_MODES}, got {mode}"
        return self._forward_cached(
            x, timestep, context, cache, mode, frame_start, abs_rt_input, ego_motion,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

    # ------------------------------ training ------------------------------

    def _forward_train(
        self, x, timestep, clean_x, aug_t, context, context_latent_length,
        abs_rt_input, ego_motion,
        use_gradient_checkpointing, use_gradient_checkpointing_offload,
    ):
        f_ctx = int(context_latent_length or 0)
        f_tgt = int(clean_x.shape[2])
        assert timestep.shape[1] == f_ctx + f_tgt
        assert aug_t.shape[1] == f_tgt

        ego_clean = ego_motion[:, f_ctx:] if ego_motion is not None else None
        t_noisy, tmod_noisy = self._embed_time(timestep, ego_motion, x.dtype)
        _, tmod_clean = self._embed_time(aug_t, ego_clean, x.dtype)
        t_mod = torch.cat([tmod_noisy, tmod_clean], dim=1)

        context = self.text_embedding(context)
        x = self.patchify(x)
        clean_x = self.patchify(clean_x)
        f_noisy, h, w = x.shape[2], x.shape[3], x.shape[4]
        assert f_noisy == f_ctx + f_tgt and clean_x.shape[2] == f_tgt

        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()
        clean_x = rearrange(clean_x, "b c f h w -> b (f h w) c").contiguous()
        x_doubled = torch.cat([x, clean_x], dim=1)

        freqs = torch.cat([
            self._freqs_for_range(0, f_ctx + f_tgt, h, w, x.device),
            self._freqs_for_range(f_ctx, f_ctx + f_tgt, h, w, x.device),
        ], dim=0)

        abs_rt_doubled = None
        if abs_rt_input is not None:
            abs_rt_doubled = torch.cat([abs_rt_input, abs_rt_input[:, f_ctx:]], dim=1)

        grid_size = (f_ctx + 2 * f_tgt, h, w)
        for block in self.blocks:
            if self.training:
                x_doubled = gradient_checkpoint_forward(
                    block, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                    x_doubled, context, t_mod, freqs, grid_size, f_ctx, f_tgt, abs_rt_doubled,
                )
            else:
                x_doubled = block(
                    x_doubled, context, t_mod, freqs, grid_size, f_ctx, f_tgt, abs_rt_doubled,
                )

        tgt_start = f_ctx * h * w
        tgt_end = (f_ctx + f_tgt) * h * w
        x_tgt = x_doubled[:, tgt_start:tgt_end]
        x_tgt = self.head(x_tgt, t_noisy[:, f_ctx:], grid_size=(f_tgt, h, w))
        x_tgt = self.unpatchify(x_tgt, (f_tgt, h, w))
        b, c_out, _, H_full, W_full = x_tgt.shape
        x_out = x_tgt.new_zeros(b, c_out, f_ctx + f_tgt, H_full, W_full)
        x_out[:, :, f_ctx:] = x_tgt
        return x_out

    # ------------------------------ cached inference ------------------------------

    @torch.no_grad()
    def init_cache(self, batch_size, f_ctx, f_tgt, h_lat, w_lat, dtype, device):
        """Allocate the per-video AR cache.

        Per block, one contiguous history tensor covers ``[ctx | clean_tgt]`` slots:
          - ``k_hist``/``v_hist``: ``[B, f_ctx + f_tgt, hw, dim]`` (RoPE'd K, raw V)
          - ``k_repr``: ``[B, f_ctx + f_tgt, dim]`` pre-RoPE per-frame key means (retrieval similarity)
          - ``text_k``/``text_v``: cross-attn K/V, computed once per video
        """
        hw = h_lat * w_lat
        f_hist = f_ctx + f_tgt
        freqs_full = self._freqs_for_range(0, f_hist, h_lat, w_lat, device)
        cache = {
            "f_ctx": int(f_ctx),
            "f_tgt_max": int(f_tgt),
            "h_lat": int(h_lat),
            "w_lat": int(w_lat),
            "n_clean": 0,                 # committed clean frames (anchor included)
            "freqs_full": freqs_full,
            "context_emb": None,          # text_embedding(context), once per video
            "per_block": [],
            # Frame axis (dim=1 of k_hist/v_hist) is the natural SP shard axis.
            "shard_axes": {"batch": 0, "frame": 1, "token": 2},
        }
        for _ in self.blocks:
            cache["per_block"].append({
                "k_hist": torch.zeros((batch_size, f_hist, hw, self.dim), dtype=dtype, device=device),
                "v_hist": torch.zeros((batch_size, f_hist, hw, self.dim), dtype=dtype, device=device),
                "k_repr": torch.zeros((batch_size, f_hist, self.dim), dtype=dtype, device=device),
                "text_k": None,
                "text_v": None,
            })
        return cache

    def _forward_cached(
        self, x, timestep, context, cache, mode, frame_start, abs_rt_input, ego_motion,
        use_gradient_checkpointing=False,
    ):
        """DMD rollouts enable grad only on the exit-step "denoise" call. Cache
        writes (context/anchor/commit) must always run under no_grad.
        """

        N = x.shape[2]
        t_emb, t_mod = self._embed_time(timestep, ego_motion, x.dtype)

        # Once-per-video text embedding.
        if cache["context_emb"] is None:
            with torch.no_grad():
                cache["context_emb"] = self.text_embedding(context)
        context_emb = cache["context_emb"]

        x = self.patchify(x)
        h, w = x.shape[3], x.shape[4]
        assert x.shape[2] == N
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        hw = h * w
        freqs = cache["freqs_full"][frame_start * hw:(frame_start + N) * hw]
        grid_size = (N, h, w)

        use_gc = use_gradient_checkpointing and torch.is_grad_enabled() and mode == "denoise"
        n_clean_frozen = cache["n_clean"]
        for block, block_cache in zip(self.blocks, cache["per_block"]):
            x = gradient_checkpoint_forward(
                block, use_gc, False,
                x, context_emb, t_mod, freqs, grid_size,
                f_ctx=cache["f_ctx"], f_tgt=None,
                abs_rt_input=abs_rt_input,
                n_clean=n_clean_frozen,
                cache_state=cache, block_cache=block_cache,
                mode=mode, frame_start=frame_start,
            )

        if mode == "denoise":
            x = self.head(x, t_emb, grid_size=grid_size)
            return self.unpatchify(x, (N, h, w))
        return None


def advance_cache(cache: dict, mode: str, n_frames: int = 1):
    """Advance the clean-frame counter AFTER an "anchor"/"commit" forward."""
    if mode == "anchor":
        assert cache["n_clean"] == 0
        cache["n_clean"] = 1
    elif mode == "commit":
        cache["n_clean"] += int(n_frames)


def init_ar_modules(
    dit: WanModelAR,
    top_k=5,
    window_size=3,
    chunk_size=1,
    attn_sink_first_target=True,
):
    """Attach AR retrieval attention + camera/ego modules (parity with stage1's
    ``init_extra_modules``)."""
    dim = dit.blocks[0].self_attn.q.weight.shape[0]
    num_heads = dit.blocks[0].self_attn.num_heads
    dtype = dit.blocks[0].self_attn.q.weight.dtype
    device = dit.blocks[0].self_attn.q.weight.device

    for block in dit.blocks:
        block.self_attn.attn = CausalRetrievalAttention(
            num_heads=num_heads,
            top_k=top_k,
            window_size=window_size,
            chunk_size=chunk_size,
            attn_sink_first_target=attn_sink_first_target,
        )
        if not hasattr(block, "cam_encoder_ctx"):
            block.cam_encoder_ctx = nn.Linear(12, dim, device=device, dtype=dtype)
            block.cam_encoder_ctx.weight.data.zero_()
            block.cam_encoder_ctx.bias.data.zero_()
        if not hasattr(block, "cam_encoder_tgt"):
            block.cam_encoder_tgt = nn.Linear(12, dim, device=device, dtype=dtype)
            block.cam_encoder_tgt.weight.data.zero_()
            block.cam_encoder_tgt.bias.data.zero_()

    if not hasattr(dit, "ego_motion_embedder"):
        dit.ego_motion_embedder = EgoMotionEmbedder(
            input_dim=12, out_dim=dim, num_freqs=4,
        ).to(device=device, dtype=dtype)
    return dit


def wan_model_ar_from_bidirectional(
    src,
    top_k=5,
    window_size=3,
    chunk_size=1,
    attn_sink_first_target=True,
) -> WanModelAR:
    """Warm-start: build ``WanModelAR`` and copy weights from a bidirectional
    ``WanModel`` (training only; inference loads AR checkpoints directly)."""
    import math

    block0 = src.blocks[0]
    out_dim = src.head.head.out_features // int(math.prod(src.patch_size))
    ar = WanModelAR(
        dim=src.dim,
        in_dim=src.in_dim,
        ffn_dim=block0.ffn_dim,
        out_dim=out_dim,
        text_dim=src.text_embedding[0].in_features,
        freq_dim=src.freq_dim,
        eps=block0.norm1.eps,
        patch_size=tuple(src.patch_size),
        num_heads=block0.num_heads,
        num_layers=len(src.blocks),
        has_image_input=src.has_image_input,
        seperated_timestep=src.seperated_timestep,
        fuse_vae_embedding_in_latents=src.fuse_vae_embedding_in_latents,
    )
    ar = ar.to(device=next(src.parameters()).device, dtype=next(src.parameters()).dtype)
    # Attach cam/ego before load so src's extra-module weights land in-place.
    init_ar_modules(
        ar,
        top_k=top_k,
        window_size=window_size,
        chunk_size=chunk_size,
        attn_sink_first_target=attn_sink_first_target,
    )
    missing, unexpected = ar.load_state_dict(src.state_dict(), strict=False)
    print(f"[ar convert] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print(f"  first missing: {missing[:5]}")
    if unexpected:
        print(f"  first unexpected: {unexpected[:5]}")
    return ar
