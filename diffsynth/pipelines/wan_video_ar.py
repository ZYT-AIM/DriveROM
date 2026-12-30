"""AR cached rollout for DriveROM.

Loop per chunk: denoise with the cache read-only, then commit
the clean result back into the cache at t=0 (or the aug timestep).
"""
from __future__ import annotations

import time

import torch
from tqdm import tqdm

from ..models.wan_video_dit_ar import advance_cache


def _slice_or_none(t, dim, start, end):
    if t is None:
        return None
    return t.narrow(dim, start, end - start).contiguous()


@torch.no_grad()
def ar_rollout(
    pipe,
    inputs_shared: dict,
    inputs_posi: dict,
    num_frame_per_block: int = 1,
    context_noise: float = 0.0,
    seed: int = 0,
    progress: bool = True,
    sampling: str = "ode",
):
    """Chunk-by-chunk AR generation with the WanModelAR cache.

    Expects pipeline units to have already produced latents / context / cameras
    in ``inputs_shared`` / ``inputs_posi`` (same assembly as bidirectional).
    Returns generated target latents (ctx stripped), ready for VAE decode.

    ``sampling``:
      - "ode": deterministic Euler flow step (stage2 flow-matching checkpoints).
      - "renoise": predict x0, then re-noise it to the next sigma with fresh
        noise. REQUIRED for few-step students from stage3 (DMD).
    """
    assert sampling in ("ode", "renoise"), sampling
    dit = pipe.dit
    device = pipe.device
    torch_dtype = pipe.torch_dtype
    scheduler = pipe.scheduler
    ts = scheduler.timesteps.to(device=device, dtype=torch_dtype)
    sigmas = scheduler.sigmas.to(device=device, dtype=torch_dtype)

    latents: torch.Tensor = inputs_shared["latents"]
    B, C, F_lat, H, W = latents.shape
    ctx_len = int(inputs_shared.get("context_latent_length", 0) or 0)
    if "first_frame_latents" not in inputs_shared:
        raise ValueError("AR rollout requires first_frame_latents (i2v anchor).")
    # ctx_len == 0 (no context video) is allowed: the context prefill is
    # skipped and the rollout starts directly from the i2v anchor. NOTE:
    # stage2/3 training always includes context, so no-context inference
    # is out of distribution (only stage1 trained with context dropout).

    f_ctx = ctx_len
    f_tgt = F_lat - f_ctx
    num_target_generated = f_tgt - 1
    if num_target_generated <= 0:
        raise ValueError(f"Nothing to generate: f_tgt={f_tgt}")
    if num_target_generated % num_frame_per_block != 0:
        raise ValueError(
            f"num_target_generated ({num_target_generated}) must be divisible by "
            f"num_frame_per_block ({num_frame_per_block})"
        )
    num_chunks = num_target_generated // num_frame_per_block

    patch_size = dit.patch_size
    h_lat = H // patch_size[1]
    w_lat = W // patch_size[2]

    context_pos = inputs_posi["context"]
    abs_rt = inputs_shared.get("abs_rt_input")
    ego = inputs_shared.get("ego_motion")

    cache = dit.init_cache(
        batch_size=B, f_ctx=f_ctx, f_tgt=f_tgt,
        h_lat=h_lat, w_lat=w_lat,
        dtype=torch_dtype, device=device,
    )

    if progress:
        print(
            f"[AR] rollout: f_ctx={f_ctx}, f_tgt={f_tgt} "
            f"({num_chunks} chunks x {num_frame_per_block} latent x {len(ts)} steps)"
        )
    prefill_t0 = time.time()

    # Prefill: clean context (if any), then the i2v anchor.
    if f_ctx > 0:
        dit(
            x=latents[:, :, :f_ctx].contiguous(),
            timestep=torch.zeros(B, f_ctx, device=device, dtype=torch_dtype),
            context=context_pos,
            cache=cache, mode="context", frame_start=0,
            abs_rt_input=_slice_or_none(abs_rt, 1, 0, f_ctx),
            ego_motion=_slice_or_none(ego, 1, 0, f_ctx),
        )
    dit(
        x=inputs_shared["first_frame_latents"],
        timestep=torch.zeros(B, 1, device=device, dtype=torch_dtype),
        context=context_pos,
        cache=cache, mode="anchor", frame_start=f_ctx,
        abs_rt_input=_slice_or_none(abs_rt, 1, f_ctx, f_ctx + 1),
        ego_motion=_slice_or_none(ego, 1, f_ctx, f_ctx + 1),
    )
    advance_cache(cache, "anchor")
    latents[:, :, f_ctx:f_ctx + 1] = inputs_shared["first_frame_latents"]

    if progress:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(f"[AR] prefill ctx+anchor: {time.time() - prefill_t0:.1f}s")

    pbar = tqdm(
        total=num_chunks * len(ts), desc="AR denoise",
        disable=not progress, dynamic_ncols=True,
    )
    aug_ts_scalar = float(context_noise)
    for c in range(num_chunks):
        chunk_t0 = time.time()
        chunk_first_abs = f_ctx + 1 + c * num_frame_per_block
        chunk_last_abs = chunk_first_abs + num_frame_per_block

        gen = torch.Generator(device="cpu").manual_seed(seed + c)
        chunk_lat = torch.randn(
            [B, C, num_frame_per_block, H, W], generator=gen,
        ).to(device=device, dtype=latents.dtype)

        abs_rt_chunk = _slice_or_none(abs_rt, 1, chunk_first_abs, chunk_last_abs)
        ego_chunk = _slice_or_none(ego, 1, chunk_first_abs, chunk_last_abs)

        for step_idx, t in enumerate(ts):
            step_ts = torch.full(
                (B, num_frame_per_block), float(t), device=device, dtype=torch_dtype
            )
            flow_pred = dit(
                x=chunk_lat,
                timestep=step_ts,
                context=context_pos,
                cache=cache, mode="denoise", frame_start=chunk_first_abs,
                abs_rt_input=abs_rt_chunk,
                ego_motion=ego_chunk,
            )
            if sampling == "renoise":
                x0 = chunk_lat - sigmas[step_idx] * flow_pred
                if step_idx + 1 < len(ts):
                    fresh = torch.randn(x0.shape, generator=gen).to(
                        device=device, dtype=x0.dtype
                    )
                    chunk_lat = (1.0 - sigmas[step_idx + 1]) * x0 + sigmas[step_idx + 1] * fresh
                else:
                    chunk_lat = x0
            else:
                chunk_lat = scheduler.step(flow_pred, t, chunk_lat)
            pbar.update(1)

        commit_ts = torch.full(
            (B, num_frame_per_block), aug_ts_scalar, device=device, dtype=torch_dtype
        )
        dit(
            x=chunk_lat,
            timestep=commit_ts,
            context=context_pos,
            cache=cache, mode="commit", frame_start=chunk_first_abs,
            abs_rt_input=abs_rt_chunk,
            ego_motion=ego_chunk,
        )
        advance_cache(cache, "commit", num_frame_per_block)
        latents[:, :, chunk_first_abs:chunk_last_abs] = chunk_lat

        if progress:
            chunk_dt = time.time() - chunk_t0
            pbar.set_postfix_str(
                f"chunk {c + 1}/{num_chunks} (lat {chunk_first_abs}-{chunk_last_abs - 1}), "
                f"{chunk_dt:.1f}s/chunk, {chunk_dt / len(ts):.2f}s/step"
            )
    pbar.close()

    expected = 1 + num_chunks * num_frame_per_block
    assert cache["n_clean"] == expected, (
        f"n_clean={cache['n_clean']} != expected {expected}"
    )
    if progress:
        print(f"[AR] rollout done: {time.time() - prefill_t0:.1f}s total")

    # Strip ctx before decode.
    return latents[:, :, f_ctx:]


def ar_training_rollout(
    dit,
    rollout_scheduler,
    *,
    input_latents: torch.Tensor,
    first_frame_latents: torch.Tensor,
    context_latent_length: int,
    context: torch.Tensor,
    abs_rt_input: torch.Tensor = None,
    ego_motion: torch.Tensor = None,
    num_frame_per_block: int = 1,
    exit_step: int = None,
    use_gradient_checkpointing: bool = True,
):
    """Self-forcing rollout for DMD training.

    Per chunk, walk the few-step schedule of ``rollout_scheduler``; steps
    before ``exit_step`` run under no_grad (predict x0, re-noise to the next
    sigma with fresh noise); the exit step runs under the caller's grad mode
    and its x0 becomes the chunk output; the chunk is committed to the cache
    detached at t=0. ``exit_step`` must be identical across ranks (the caller
    samples on rank0 and broadcasts).

    Returns generated target latents ``[B, C, f_tgt, H, W]``; frame 0 is the
    pinned clean anchor (no grad), the remaining frames carry grad through the
    exit-step forward when grad is enabled.
    """
    latents = input_latents
    B, C, F_lat, H, W = latents.shape
    device, dtype = latents.device, latents.dtype
    f_ctx = int(context_latent_length)
    assert f_ctx > 0, "AR training rollout requires context frames"
    f_tgt = F_lat - f_ctx
    num_generated = f_tgt - 1
    assert num_generated > 0 and num_generated % num_frame_per_block == 0
    num_chunks = num_generated // num_frame_per_block

    ts = rollout_scheduler.timesteps.to(device=device, dtype=dtype)
    sigmas = rollout_scheduler.sigmas.to(device=device, dtype=dtype)
    n_steps = len(ts)
    if exit_step is None:
        exit_step = n_steps - 1
    assert 0 <= exit_step < n_steps

    patch_size = dit_module(dit).patch_size
    h_lat, w_lat = H // patch_size[1], W // patch_size[2]

    with torch.no_grad():
        cache = dit_module(dit).init_cache(
            batch_size=B, f_ctx=f_ctx, f_tgt=f_tgt,
            h_lat=h_lat, w_lat=w_lat, dtype=dtype, device=device,
        )
        dit(
            x=latents[:, :, :f_ctx].contiguous(),
            timestep=torch.zeros(B, f_ctx, device=device, dtype=dtype),
            context=context,
            cache=cache, mode="context", frame_start=0,
            abs_rt_input=_slice_or_none(abs_rt_input, 1, 0, f_ctx),
            ego_motion=_slice_or_none(ego_motion, 1, 0, f_ctx),
        )
        anchor = first_frame_latents.to(device=device, dtype=dtype)
        dit(
            x=anchor,
            timestep=torch.zeros(B, 1, device=device, dtype=dtype),
            context=context,
            cache=cache, mode="anchor", frame_start=f_ctx,
            abs_rt_input=_slice_or_none(abs_rt_input, 1, f_ctx, f_ctx + 1),
            ego_motion=_slice_or_none(ego_motion, 1, f_ctx, f_ctx + 1),
        )
        advance_cache(cache, "anchor")

    generated = [anchor]
    for c in range(num_chunks):
        chunk_first_abs = f_ctx + 1 + c * num_frame_per_block
        chunk_last_abs = chunk_first_abs + num_frame_per_block
        abs_rt_chunk = _slice_or_none(abs_rt_input, 1, chunk_first_abs, chunk_last_abs)
        ego_chunk = _slice_or_none(ego_motion, 1, chunk_first_abs, chunk_last_abs)

        chunk_lat = torch.randn(
            B, C, num_frame_per_block, H, W, device=device, dtype=dtype,
        )
        x0 = None
        for step_idx in range(exit_step + 1):
            t = ts[step_idx]
            sigma = sigmas[step_idx]
            step_ts = torch.full((B, num_frame_per_block), float(t), device=device, dtype=dtype)
            is_exit = step_idx == exit_step
            with torch.set_grad_enabled(is_exit and torch.is_grad_enabled()):
                flow_pred = dit(
                    x=chunk_lat,
                    timestep=step_ts,
                    context=context,
                    cache=cache, mode="denoise", frame_start=chunk_first_abs,
                    abs_rt_input=abs_rt_chunk,
                    ego_motion=ego_chunk,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                )
                x0 = chunk_lat - sigma * flow_pred
            if not is_exit:
                # Re-noise x0 to the next sigma with fresh noise.
                next_sigma = sigmas[step_idx + 1]
                chunk_lat = (1.0 - next_sigma) * x0.detach() + next_sigma * torch.randn_like(x0)

        with torch.no_grad():
            dit(
                x=x0.detach(),
                timestep=torch.zeros(B, num_frame_per_block, device=device, dtype=dtype),
                context=context,
                cache=cache, mode="commit", frame_start=chunk_first_abs,
                abs_rt_input=abs_rt_chunk,
                ego_motion=ego_chunk,
            )
            advance_cache(cache, "commit", num_frame_per_block)
        generated.append(x0)

    return torch.cat(generated, dim=2)


def dit_module(dit):
    return dit.module if hasattr(dit, "module") else dit
