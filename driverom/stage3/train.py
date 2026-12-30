"""DriveROM Stage3: asymmetric DMD with FSDP.

Three models (context-conditioned supervision):
  - generator: WanModelAR student, init from the stage2 causal EMA checkpoint
  - teacher (real_score): bidirectional WanModel, init from stage1, frozen
  - critic (fake_score): bidirectional WanModel, init from stage1, trainable
"""
import argparse
import os
import sys
import time
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from diffsynth.core import load_state_dict
from diffsynth.core.data.unified_dataset import ParquetPairedUnifiedDataset
from diffsynth.diffusion.dmd import dmd_critic_loss, dmd_generator_loss
from diffsynth.diffusion.flow_match import FlowMatchScheduler
from diffsynth.models.wan_video_dit import WanModel, init_extra_modules
from diffsynth.models.wan_video_dit_ar import TI2V_5B_AR_KWARGS, WanModelAR, init_ar_modules
from diffsynth.pipelines.wan_video import compute_camera_control
from diffsynth.pipelines.wan_video_ar import ar_training_rollout
from diffsynth.utils.fsdp import ShardedEMA, barrier, fsdp_state_dict, fsdp_wrap, launch_distributed_job
from diffsynth.utils.resume import add_fsdp_resume_args, resolve_fsdp_resume
from diffsynth.utils.state_dict_converters.wan_video_dit import maybe_wan_video_dit_from_diffusers

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_args():
    p = argparse.ArgumentParser(description="DriveROM Stage3 asymmetric DMD (FSDP).")
    # Checkpoints
    p.add_argument("--generator_ckpt", type=str, required=True,
                   help="Stage2 causal EMA checkpoint (student init).")
    p.add_argument("--teacher_ckpt", type=str, required=True,
                   help="Stage1 bidirectional checkpoint (frozen real_score).")
    p.add_argument("--critic_ckpt", type=str, default=None,
                   help="Critic init; defaults to --teacher_ckpt.")
    add_fsdp_resume_args(p)
    p.add_argument("--resume_generator", type=str, default=None,
                   help="Override generator weights when resuming (does not change the step).")
    p.add_argument("--resume_critic", type=str, default=None,
                   help="Override critic weights when resuming (defaults to critic_step-N).")
    p.add_argument("--resume_ema", type=str, default=None,
                   help="Override EMA shadow safetensors when resuming "
                        "(defaults to ema_step-N next to the resume checkpoint).")
    # Data
    p.add_argument("--cache_index_path", type=str, required=True)
    p.add_argument("--nega_embedding_path", type=str, required=True,
                   help=".pt with {'prompt','text_embedding'} for the negative prompt ")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=81)
    p.add_argument("--dataset_num_workers", type=int, default=2)
    # AR / rollout
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--window_size", type=int, default=3)
    p.add_argument("--num_frame_per_block", type=int, default=1)
    p.add_argument("--denoising_steps", type=int, default=4)
    p.add_argument("--sigma_shift", type=float, default=5.0)
    p.add_argument("--last_step_only", default=False, action="store_true",
                   help="Always exit at the final denoising step instead of a random one.")
    # DMD
    p.add_argument("--guidance_scale", type=float, default=3.0)
    p.add_argument("--dfake_gen_update_ratio", type=int, default=5)
    p.add_argument("--min_timestep_frac", type=float, default=0.02)
    p.add_argument("--max_timestep_frac", type=float, default=0.98)
    # Optimization
    p.add_argument("--lr_generator", type=float, default=2e-6)
    p.add_argument("--lr_critic", type=float, default=4e-7)
    p.add_argument("--beta1", type=float, default=0.0)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=10.0)
    p.add_argument("--max_steps", type=int, default=10000)
    p.add_argument("--gradient_checkpointing", default=True, action="store_true")
    p.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")
    # EMA
    p.add_argument("--ema_decay", type=float, default=0.99)
    p.add_argument("--ema_start_step", type=int, default=200)
    p.add_argument("--no_ema", dest="use_ema", default=True, action="store_false")
    # FSDP
    p.add_argument("--sharding_strategy", type=str, default="full",
                   choices=["full", "hybrid_full", "hybrid_zero2", "no_shard"])
    p.add_argument("--fsdp_min_num_params", type=int, default=int(5e7))
    # Logging / saving
    p.add_argument("--output_path", type=str, required=True)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--log_steps", type=int, default=10)
    p.add_argument("--save_critic", default=True, action="store_true")
    p.add_argument("--no_save_critic", dest="save_critic", action="store_false")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _read_dit_state_dict(path):
    state_dict = load_state_dict(path)
    if any(k.startswith("pipe.dit.") for k in state_dict):
        state_dict = {k.replace("pipe.dit.", "", 1): v for k, v in state_dict.items()}
    return maybe_wan_video_dit_from_diffusers(state_dict)


def _load_dit_ckpt(model, path, label=""):
    """Load a stage checkpoint."""
    state_dict = _read_dit_state_dict(path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[stage3 init] {label}: {path} missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        raise RuntimeError(
            f"[stage3 init] {label}: checkpoint {path} left {len(missing)} keys "
            f"uninitialized (e.g. {missing[:3]}). Refusing to train on a partial load."
        )
    if unexpected and int(os.environ.get("RANK", 0)) == 0:
        print(f"  WARNING unexpected keys ignored: {unexpected[:5]}")
    return model


def build_generator(args, ckpt_path):
    """Student WanModelAR in fp32 (FSDP mixed precision keeps fp32 masters)."""
    gen = WanModelAR(**TI2V_5B_AR_KWARGS)
    init_ar_modules(
        gen, top_k=args.top_k, window_size=args.window_size,
        chunk_size=args.num_frame_per_block, attn_sink_first_target=True,
    )
    _load_dit_ckpt(gen, ckpt_path, label="generator")
    gen = gen.float().train().requires_grad_(True)
    return fsdp_wrap(
        gen, sharding_strategy=args.sharding_strategy, mixed_precision=True,
        wrap_strategy="size", min_num_params=args.fsdp_min_num_params,
    )


def build_bidirectional(args, ckpt_path, trainable, label):
    model = WanModel(**TI2V_5B_AR_KWARGS)
    init_extra_modules(model, top_k=args.top_k, window_size=args.window_size)
    _load_dit_ckpt(model, ckpt_path, label=label)
    if trainable:
        model = model.float().train().requires_grad_(True)
        mixed_precision = True
    else:
        # Frozen teacher: bf16 module, no fp32 masters needed.
        model = model.to(torch.bfloat16).eval().requires_grad_(False)
        mixed_precision = False
    return fsdp_wrap(
        model, sharding_strategy=args.sharding_strategy, mixed_precision=mixed_precision,
        wrap_strategy="size", min_num_params=args.fsdp_min_num_params,
    )


def _to_device(data, device, dtype):
    if isinstance(data, torch.Tensor):
        data = data.to(device)
        if data.dtype in (torch.float, torch.float16, torch.bfloat16):
            data = data.to(dtype)
        return data
    if isinstance(data, dict):
        return {k: _to_device(v, device, dtype) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(_to_device(v, device, dtype) for v in data)
    return data


def _ensure_batched(t):
    return t if t.dim() == 3 else t.unsqueeze(0)


def prepare_batch(data, device, dtype, context_nega):
    """Turn a ParquetPairedUnifiedDataset sample into rollout/score inputs."""
    inputs_shared, inputs_posi, _ = data
    inputs_shared = _to_device(inputs_shared, device, dtype)
    inputs_posi = _to_device(inputs_posi, device, dtype)

    cam = compute_camera_control(
        inputs_shared["camera_poses"], inputs_shared["context_camera_poses"], device, dtype,
    )
    ctx_len = int(inputs_shared["context_latent_length"])
    return {
        "input_latents": inputs_shared["input_latents"],
        "first_frame_latents": inputs_shared["first_frame_latents"],
        "context_latent_length": ctx_len,
        "context_posi": _ensure_batched(inputs_posi["context"]),
        "context_nega": _ensure_batched(context_nega).to(device=device, dtype=dtype),
        "abs_rt_input": cam.get("abs_rt_input"),
        "ego_motion": cam.get("ego_motion"),
    }


def sample_exit_step(args, device, rank):
    if args.last_step_only:
        return args.denoising_steps - 1
    step = torch.randint(0, args.denoising_steps, (1,), device=device)
    dist.broadcast(step, src=0)
    return int(step.item())


def rollout(generator, rollout_scheduler, batch, args, exit_step, with_grad):
    ctx = torch.enable_grad if with_grad else torch.no_grad
    with ctx():
        gen_latents = ar_training_rollout(
            generator, rollout_scheduler,
            input_latents=batch["input_latents"],
            first_frame_latents=batch["first_frame_latents"],
            context_latent_length=batch["context_latent_length"],
            context=batch["context_posi"],
            abs_rt_input=batch["abs_rt_input"],
            ego_motion=batch["ego_motion"],
            num_frame_per_block=args.num_frame_per_block,
            exit_step=exit_step,
            use_gradient_checkpointing=args.gradient_checkpointing,
        )
    return gen_latents


def save_checkpoint(args, step, generator, critic, ema, rank):
    gen_sd = fsdp_state_dict(generator)
    critic_sd = fsdp_state_dict(critic) if args.save_critic else None
    ema_sd = ema.full_state_dict(generator) if ema is not None else None  # collective
    if rank != 0:
        return
    os.makedirs(args.output_path, exist_ok=True)

    def _save(sd, name):
        sd = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}
        path = os.path.join(args.output_path, name)
        save_file(sd, path)
        print(f"[stage3 save] {path}")

    # Key-compatible with stage2 checkpoints: load directly in stage2 inference.
    _save(gen_sd, f"step-{step}.safetensors")
    if critic_sd is not None:
        _save(critic_sd, f"critic_step-{step}.safetensors")
    if ema_sd is not None:
        _save(ema_sd, f"ema_step-{step}.safetensors")


def main():
    args = parse_args()
    launch_distributed_job()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    dtype = torch.bfloat16
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        print(f"[stage3] asymmetric DMD: world_size={world_size}, "
              f"denoising_steps={args.denoising_steps}, ratio={args.dfake_gen_update_ratio}")

    # Schedulers: 1000-step (shifted) table for score-timestep sampling;
    # a few-step warped table for the student rollout.
    score_scheduler = FlowMatchScheduler("Wan")
    score_scheduler.set_timesteps(1000, training=True)
    rollout_scheduler = FlowMatchScheduler("Wan")
    rollout_scheduler.set_timesteps(args.denoising_steps, shift=args.sigma_shift)

    resume = resolve_fsdp_resume(
        args,
        roles={"generator": "step-", "critic": "critic_step-", "ema": "ema_step-"},
        overrides={
            "generator": args.resume_generator,
            "critic": args.resume_critic,
            "ema": args.resume_ema,
        },
        rank=rank,
    )
    start_step = resume.step
    if start_step >= args.max_steps:
        if rank == 0:
            print(f"[stage3] already at step {start_step} >= max_steps={args.max_steps}; nothing to do.")
        return
    if start_step > 0 and "critic" not in resume.paths and rank == 0:
        print("[stage3] WARNING no critic_step file at the resume step; "
              "critic re-inits from --critic_ckpt/--teacher_ckpt.")

    # Models (each rank loads, FSDP shards).
    generator = build_generator(args, resume.paths.get("generator") or args.generator_ckpt)
    teacher = build_bidirectional(args, args.teacher_ckpt, trainable=False, label="teacher")
    critic = build_bidirectional(
        args,
        resume.paths.get("critic") or args.critic_ckpt or args.teacher_ckpt,
        trainable=True, label="critic",
    )
    barrier()

    gen_opt = torch.optim.AdamW(
        generator.parameters(), lr=args.lr_generator,
        betas=(args.beta1, args.beta2), weight_decay=args.weight_decay,
    )
    critic_opt = torch.optim.AdamW(
        critic.parameters(), lr=args.lr_critic,
        betas=(args.beta1, args.beta2), weight_decay=args.weight_decay,
    )

    nega_payload = torch.load(args.nega_embedding_path, map_location="cpu")
    context_nega = nega_payload["text_embedding"]
    if rank == 0:
        print(f"[stage3] negative prompt: {nega_payload.get('prompt', '')!r}")

    dataset = ParquetPairedUnifiedDataset(
        cache_index_path=args.cache_index_path,
        num_frames=args.num_frames, height=args.height, width=args.width,
    )
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, sampler=sampler, batch_size=1,
        collate_fn=lambda x: x[0], num_workers=args.dataset_num_workers,
    )

    def batches():
        epoch = 0
        while True:
            sampler.set_epoch(epoch)
            for item in dataloader:
                yield item
            epoch += 1

    batch_iter = batches()
    ema = None
    if args.use_ema and start_step >= args.ema_start_step:
        ema_path = resume.paths.get("ema")
        if ema_path:
            ema = ShardedEMA.from_full_state_dict(
                generator, _read_dit_state_dict(ema_path), decay=args.ema_decay,
            )
            if rank == 0:
                print(f"[stage3] restored EMA shadow from {ema_path}")
        else:
            ema = ShardedEMA(generator, decay=args.ema_decay)
            if rank == 0:
                print("[stage3] no ema_step file; seeding EMA shadow from the generator")

    for step in range(start_step + 1, args.max_steps + 1):
        t0 = time.time()
        log = {}
        train_generator = step % args.dfake_gen_update_ratio == 0

        # ---- Generator (DMD) step ----
        if train_generator:
            batch = prepare_batch(next(batch_iter), device, dtype, context_nega)
            exit_step = sample_exit_step(args, device, rank)
            gen_latents = rollout(generator, rollout_scheduler, batch, args, exit_step, with_grad=True)
            ctx_latents = batch["input_latents"][:, :, :batch["context_latent_length"]]
            gen_loss, gen_log = dmd_generator_loss(
                gen_latents, ctx_latents, teacher, critic, score_scheduler,
                context_posi=batch["context_posi"], context_nega=batch["context_nega"],
                abs_rt_input=batch["abs_rt_input"], ego_motion=batch["ego_motion"],
                guidance_scale=args.guidance_scale,
                timestep_frac_range=(args.min_timestep_frac, args.max_timestep_frac),
            )
            gen_opt.zero_grad(set_to_none=True)
            gen_loss.backward()
            gen_grad_norm = generator.clip_grad_norm_(args.max_grad_norm)
            gen_opt.step()
            log.update(gen_log)
            log["gen_loss"] = float(gen_loss.item())
            log["gen_grad_norm"] = float(gen_grad_norm)
            log["exit_step"] = exit_step

            if args.use_ema and step >= args.ema_start_step:
                if ema is None:
                    ema = ShardedEMA(generator, decay=args.ema_decay)
                else:
                    ema.update(generator)

        # ---- Critic step (every step) ----
        batch = prepare_batch(next(batch_iter), device, dtype, context_nega)
        exit_step = sample_exit_step(args, device, rank)
        gen_latents = rollout(generator, rollout_scheduler, batch, args, exit_step, with_grad=False)
        ctx_latents = batch["input_latents"][:, :, :batch["context_latent_length"]]
        critic_loss, critic_log = dmd_critic_loss(
            gen_latents, ctx_latents, critic, score_scheduler,
            context_posi=batch["context_posi"],
            abs_rt_input=batch["abs_rt_input"], ego_motion=batch["ego_motion"],
            timestep_frac_range=(args.min_timestep_frac, args.max_timestep_frac),
            gradient_checkpointing=args.gradient_checkpointing,
        )
        critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad_norm = critic.clip_grad_norm_(args.max_grad_norm)
        critic_opt.step()
        log.update(critic_log)
        log["critic_grad_norm"] = float(critic_grad_norm)

        if rank == 0 and (step % args.log_steps == 0 or train_generator):
            msg = " ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in log.items()
            )
            print(f"[stage3 step {step}] {msg} ({time.time() - t0:.1f}s)", flush=True)

        if step % args.save_steps == 0:
            save_checkpoint(args, step, generator, critic, ema, rank)
            barrier()

    save_checkpoint(args, args.max_steps, generator, critic, ema, rank)
    barrier()
    if rank == 0:
        print("[stage3] training done")


if __name__ == "__main__":
    main()
