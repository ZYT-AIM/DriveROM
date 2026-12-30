"""DMD losses for DriveROM stage3.

The real/fake scores are bidirectional models
while the student is causal; both scores init from stage1 5B.
"""
from __future__ import annotations

import torch


def sample_score_timestep(
    scheduler,
    device,
    dtype,
    min_frac: float = 0.02,
    max_frac: float = 0.98,
):
    """Uniformly sample a scoring timestep from the (shifted) training schedule,
    clamped away from both extremes."""
    n = len(scheduler.timesteps)
    lo, hi = int(min_frac * n), int(max_frac * n)
    tid = torch.randint(lo, hi, (1,))
    t = scheduler.timesteps[tid].to(device=device, dtype=dtype)
    sigma = scheduler.sigmas[tid].to(device=device, dtype=dtype)
    return t, sigma


def _score_forward(dit, x_seq, t, context, ctx_len, abs_rt, ego, gradient_checkpointing=False):
    """One bidirectional score query with full context conditioning."""
    return dit(
        x=x_seq,
        timestep=t,
        context=context,
        context_latent_length=ctx_len,
        abs_rt_input=abs_rt,
        ego_motion=ego,
        use_gradient_checkpointing=gradient_checkpointing,
    )


def _noisy_score_input(gen_latents, ctx_latents, sigma):
    """Corrupt generated target frames and assemble ``[ctx | anchor | noisy]``.

    The anchor (target frame 0) stays pinned clean; ctx stays clean.
    Returns (x_seq, noise).
    """
    noise = torch.randn_like(gen_latents)
    noisy_tgt = (1.0 - sigma) * gen_latents + sigma * noise
    noisy_tgt = torch.cat([gen_latents[:, :, 0:1], noisy_tgt[:, :, 1:]], dim=2)
    x_seq = torch.cat([ctx_latents, noisy_tgt], dim=2)
    return x_seq, noise


def dmd_generator_loss(
    gen_latents: torch.Tensor,
    ctx_latents: torch.Tensor,
    teacher,
    critic,
    scheduler,
    context_posi: torch.Tensor,
    context_nega: torch.Tensor,
    abs_rt_input: torch.Tensor = None,
    ego_motion: torch.Tensor = None,
    guidance_scale: float = 3.0,
    timestep_frac_range=(0.02, 0.98),
):
    """Distribution-matching loss on generator rollouts.

    gen_latents: [B, C, f_tgt, H, W].
    ctx_latents: [B, C, f_ctx, H, W].
    
    Returns (loss, log_dict).
    """
    ctx_len = ctx_latents.shape[2]
    device, dtype = gen_latents.device, gen_latents.dtype

    with torch.no_grad():
        t, sigma = sample_score_timestep(
            scheduler, device, dtype, *timestep_frac_range,
        )
        x_seq, _ = _noisy_score_input(gen_latents, ctx_latents, sigma)
        noisy_tgt = x_seq[:, :, ctx_len:]

        v_fake = _score_forward(critic, x_seq, t, context_posi, ctx_len, abs_rt_input, ego_motion)
        v_real_cond = _score_forward(teacher, x_seq, t, context_posi, ctx_len, abs_rt_input, ego_motion)
        v_real_uncond = _score_forward(teacher, x_seq, t, context_nega, ctx_len, abs_rt_input, ego_motion)

        # Flow -> x0 on the target span: x0 = x_t - sigma * v.
        x0_fake = noisy_tgt - sigma * v_fake[:, :, ctx_len:]
        x0_cond = noisy_tgt - sigma * v_real_cond[:, :, ctx_len:]
        x0_uncond = noisy_tgt - sigma * v_real_uncond[:, :, ctx_len:]
        x0_real = x0_cond + guidance_scale * (x0_cond - x0_uncond)

        grad = x0_fake - x0_real
        normalizer = (gen_latents.double() - x0_real.double()).abs().mean(
            dim=[1, 2, 3, 4], keepdim=True,
        )
        grad = (grad.double() / normalizer).nan_to_num()
        # The anchor is pinned and carries no loss.
        grad[:, :, 0:1] = 0.0

    target = (gen_latents.double() - grad).detach()
    loss = 0.5 * torch.nn.functional.mse_loss(
        gen_latents[:, :, 1:].double(), target[:, :, 1:], reduction="mean",
    )
    log = {
        "dmd_t": float(t.item()),
        "dmd_grad_norm": float(grad.norm().item()),
        "dmd_normalizer": float(normalizer.mean().item()),
    }
    return loss, log


def dmd_critic_loss(
    gen_latents: torch.Tensor,
    ctx_latents: torch.Tensor,
    critic,
    scheduler,
    context_posi: torch.Tensor,
    abs_rt_input: torch.Tensor = None,
    ego_motion: torch.Tensor = None,
    timestep_frac_range=(0.02, 0.98),
    gradient_checkpointing: bool = True,
):
    """Flow-matching loss training the critic on (detached) generator samples."""
    gen_latents = gen_latents.detach()
    ctx_len = ctx_latents.shape[2]
    device, dtype = gen_latents.device, gen_latents.dtype

    t, sigma = sample_score_timestep(scheduler, device, dtype, *timestep_frac_range)
    x_seq, noise = _noisy_score_input(gen_latents, ctx_latents, sigma)

    v_pred = _score_forward(
        critic, x_seq, t, context_posi, ctx_len, abs_rt_input, ego_motion,
        gradient_checkpointing=gradient_checkpointing,
    )

    # Same slicing as DriveROMLoss: skip ctx and the pinned anchor.
    target = noise - gen_latents
    loss = torch.nn.functional.mse_loss(
        v_pred[:, :, ctx_len + 1:].float(), target[:, :, 1:].float(),
    )
    log = {"critic_t": float(t.item()), "critic_loss": float(loss.item())}
    return loss, log
