"""Teacher-forcing AR flow-matching loss for DriveROM.

Invariants:
- Context frames stay clean (t=0), never receive Error Recycling.
- Target i2v anchor stays clean and is excluded from loss.
- Chunk timesteps: frames inside a ``num_frame_per_block`` share one t.
- Error recycling only corrupts target (noisy and/or clean_tgt streams).
"""
from __future__ import annotations

import random
from typing import Optional

import torch

from .error_buffer import ErrorBuffer, inject_error


def build_chunked_timestep(
    batch_size: int,
    num_lat_frames: int,
    num_frame_per_block: int,
    context_latent_length: int,
    scheduler_timesteps: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    has_first_frame_pin: bool,
    timestep_ids: Optional[torch.Tensor] = None,
):
    ctx = context_latent_length
    first_frame_pin = 1 if has_first_frame_pin else 0
    protected = ctx + first_frame_pin
    num_target_frames = num_lat_frames - protected
    if num_target_frames <= 0:
        raise ValueError(f"num_lat_frames ({num_lat_frames}) must exceed protected ({protected})")
    if num_target_frames % num_frame_per_block != 0:
        raise ValueError(
            f"num_target_frames ({num_target_frames}) must be divisible by "
            f"num_frame_per_block ({num_frame_per_block})"
        )
    num_chunks = num_target_frames // num_frame_per_block
    if timestep_ids is None:
        timestep_ids = torch.randint(0, len(scheduler_timesteps), (num_chunks,), device=device)
    assert timestep_ids.shape[0] == num_chunks

    sched_ts = scheduler_timesteps.to(timestep_ids.device)
    per_chunk_t = sched_ts[timestep_ids].to(dtype=dtype, device=device)
    per_frame_t = per_chunk_t.repeat_interleave(num_frame_per_block)
    timestep = torch.zeros(num_lat_frames, dtype=dtype, device=device)
    timestep[protected:] = per_frame_t
    return timestep.unsqueeze(0).expand(batch_size, -1).contiguous(), timestep_ids


def build_chunked_aug_timestep(
    batch_size: int,
    num_target_frames: int,
    num_frame_per_block: int,
    scheduler_timesteps: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
    aug_max_timestep: float,
    first_target_pin: bool,
):
    if aug_max_timestep <= 0.0:
        return torch.zeros(batch_size, num_target_frames, dtype=dtype, device=device)
    assert num_target_frames % num_frame_per_block == 0
    num_chunks = num_target_frames // num_frame_per_block
    sched_ts = scheduler_timesteps.to(device=device, dtype=dtype)
    small_mask = sched_ts <= aug_max_timestep
    if not small_mask.any():
        return torch.zeros(batch_size, num_target_frames, dtype=dtype, device=device)
    small_idx = torch.nonzero(small_mask, as_tuple=False).flatten()
    chunk_ids = small_idx[torch.randint(0, len(small_idx), (num_chunks,), device=device)]
    per_frame_t = sched_ts[chunk_ids].repeat_interleave(num_frame_per_block)
    if first_target_pin and num_target_frames > 0:
        per_frame_t = per_frame_t.clone()
        per_frame_t[0] = 0
    return per_frame_t.unsqueeze(0).expand(batch_size, -1).contiguous()


def DriveROMARLoss(pipe, **inputs) -> torch.Tensor:
    dit = pipe.dit
    scheduler = pipe.scheduler

    input_latents: torch.Tensor = inputs["input_latents"]
    B, C, F_lat, H, W = input_latents.shape
    ctx_len = int(inputs.get("context_latent_length", 0) or 0)
    has_first_frame = "first_frame_latents" in inputs
    first_frame_pin = 1 if has_first_frame else 0
    protected = ctx_len + first_frame_pin

    num_frame_per_block = int(inputs.get("num_frame_per_block", 1))
    dtype = pipe.torch_dtype
    device = pipe.device

    timestep_per_batch, _ = build_chunked_timestep(
        batch_size=B,
        num_lat_frames=F_lat,
        num_frame_per_block=num_frame_per_block,
        context_latent_length=ctx_len,
        scheduler_timesteps=scheduler.timesteps,
        dtype=dtype,
        device=device,
        has_first_frame_pin=has_first_frame,
    )
    timestep_per_frame = timestep_per_batch[0]

    er_lat: Optional[ErrorBuffer] = inputs.get("ar_latent_error_buffer")
    er_noise: Optional[ErrorBuffer] = inputs.get("ar_noise_error_buffer")
    er_probs = inputs.get("ar_inject_probs") or {}
    er_start = int(inputs.get("ar_start_step", 0))
    er_warmup = int(inputs.get("ar_warmup_iter", 50))
    global_step = int(inputs.get("ar_global_step", 0))
    er_ready = (
        er_lat is not None and er_noise is not None
        and global_step >= er_start
        and global_step >= er_warmup
    )

    p_clean = float(er_probs.get("clean", 0.0))
    p_ctx = float(er_probs.get("context", 0.0))  # inject into clean_tgt history stream
    p_latent = float(er_probs.get("latent", 0.0))
    p_noise = float(er_probs.get("noise", 0.0))
    use_clean = er_ready and p_clean > 0 and random.random() < p_clean

    noise = torch.randn_like(input_latents)
    noise_injected = False
    if (er_ready and not use_clean and p_noise > 0
            and not er_noise.is_empty() and random.random() < p_noise):
        # Only corrupt target span (protected includes ctx + anchor).
        noise = inject_error(noise, er_noise, timestep_per_frame, protected)
        noise_injected = True

    clean_for_noise = input_latents
    latent_injected = False
    if (er_ready and not use_clean and p_latent > 0
            and not er_lat.is_empty() and random.random() < p_latent):
        clean_for_noise = inject_error(input_latents, er_lat, timestep_per_frame, protected)
        if ctx_len > 0:
            clean_for_noise = clean_for_noise.clone()
            clean_for_noise[:, :, :ctx_len] = input_latents[:, :, :ctx_len]
        latent_injected = True

    sched_ts = scheduler.timesteps.to(device=device, dtype=timestep_per_frame.dtype)
    sched_sigmas = scheduler.sigmas.to(device=device, dtype=input_latents.dtype)
    sigma_ids = torch.argmin(
        (sched_ts.unsqueeze(0) - timestep_per_frame.unsqueeze(1)).abs(), dim=1
    )
    per_frame_sigma = sched_sigmas[sigma_ids].view(1, 1, -1, 1, 1)

    noisy_latents = (1.0 - per_frame_sigma) * clean_for_noise + per_frame_sigma * noise
    training_target = noise - input_latents

    # Pin ctx + i2v anchor clean.
    if ctx_len > 0:
        noisy_latents[:, :, :ctx_len] = input_latents[:, :, :ctx_len]
    if has_first_frame:
        noisy_latents[:, :, ctx_len:ctx_len + 1] = inputs["first_frame_latents"]

    # Teacher-forcing clean target stream (target only).
    aug_max_timestep = float(inputs.get("ar_aug_max_timestep", 0.0))
    num_target_frames = F_lat - ctx_len
    clean_x = input_latents[:, :, ctx_len:].clone()
    aug_t = build_chunked_aug_timestep(
        batch_size=B,
        num_target_frames=num_target_frames,
        num_frame_per_block=num_frame_per_block,
        scheduler_timesteps=scheduler.timesteps,
        dtype=dtype,
        device=device,
        aug_max_timestep=aug_max_timestep,
        first_target_pin=has_first_frame,
    )
    if aug_max_timestep > 0.0:
        aug_sigma_ids = torch.argmin(
            (sched_ts.unsqueeze(0) - aug_t[0].unsqueeze(1)).abs(), dim=1
        )
        aug_sigma = sched_sigmas[aug_sigma_ids].view(1, 1, -1, 1, 1)
        clean_x = (1.0 - aug_sigma) * clean_x + aug_sigma * torch.randn_like(clean_x)

    ctx_injected = False
    if (er_ready and not use_clean and p_ctx > 0
            and er_lat is not None and not er_lat.is_empty()
            and random.random() < p_ctx and num_target_frames > first_frame_pin):
        tgt_timestep_per_frame = timestep_per_frame[ctx_len:]
        clean_x = inject_error(clean_x, er_lat, tgt_timestep_per_frame, first_frame_pin)
        ctx_injected = True

    if has_first_frame:
        clean_x[:, :, 0:1] = inputs["first_frame_latents"]

    abs_rt = inputs.get("abs_rt_input")
    ego = inputs.get("ego_motion")
    if abs_rt is not None and abs_rt.shape[1] != F_lat:
        raise ValueError(f"abs_rt_input frames ({abs_rt.shape[1]}) != F_lat ({F_lat})")
    if ego is not None and ego.shape[1] != F_lat:
        raise ValueError(f"ego_motion frames ({ego.shape[1]}) != F_lat ({F_lat})")

    # WanModelAR.forward routes to the TF training path when cache is None.
    flow_pred = dit(
        x=noisy_latents,
        timestep=timestep_per_batch,
        clean_x=clean_x,
        aug_t=aug_t,
        context=inputs["context"],
        context_latent_length=ctx_len,
        abs_rt_input=abs_rt,
        ego_motion=ego,
        use_gradient_checkpointing=inputs.get("use_gradient_checkpointing", True),
        use_gradient_checkpointing_offload=inputs.get("use_gradient_checkpointing_offload", False),
    )

    pred_slice = flow_pred[:, :, protected:]
    tgt_slice = training_target[:, :, protected:]
    per_frame_ts = timestep_per_frame[protected:].to(flow_pred.device)
    chunk_ts_values = per_frame_ts[::num_frame_per_block]
    weights = torch.stack([scheduler.training_weight(t) for t in chunk_ts_values]).float()
    loss = torch.nn.functional.mse_loss(pred_slice.float(), tgt_slice.float())
    loss = loss * weights.mean()

    if er_lat is not None and er_noise is not None:
        with torch.no_grad():
            v_err = flow_pred.detach() - training_target.detach()
            target_sigmas = sched_sigmas[sigma_ids[protected:]].view(1, 1, -1, 1, 1)
            latent_err = -target_sigmas * v_err[:, :, protected:]
            noise_err = (1.0 - target_sigmas) * v_err[:, :, protected:]
            for f in range(latent_err.shape[2]):
                ts_val = per_frame_ts[f]
                er_lat.add(latent_err[0, :, f], ts_val, block_id=f)
                er_noise.add(noise_err[0, :, f], ts_val, block_id=f)

    log = inputs.setdefault("_ar_log", {})
    log.update({
        "er_ctx_injected": ctx_injected,
        "er_latent_injected": latent_injected,
        "er_noise_injected": noise_injected,
        "er_used_clean": use_clean,
    })
    if er_lat is not None:
        log["er_total_entries"] = er_lat.stats()["total_entries"]
    return loss
