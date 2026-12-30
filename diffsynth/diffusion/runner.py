import os, json, glob, torch
from tqdm import tqdm
from accelerate import Accelerator, skip_first_batches
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from ..core import load_state_dict


def _step_of(path, prefix):
    """Parse the trailing integer step from a 'prefix{N}...' basename."""
    base = os.path.basename(path.rstrip("/"))
    try:
        return int(base.split(prefix)[-1].split(".")[0])
    except (ValueError, IndexError):
        return -1


def find_latest_full_state(output_path):
    dirs = [d for d in glob.glob(os.path.join(output_path, "full_state_step-*")) if os.path.isdir(d)]
    if not dirs:
        return None
    return max(dirs, key=lambda d: _step_of(d, "full_state_step-"))


def find_latest_safetensors(output_path):
    files = [f for f in glob.glob(os.path.join(output_path, "step-*.safetensors")) if os.path.isfile(f)]
    if not files:
        return None
    return max(files, key=lambda f: _step_of(f, "step-"))


def resolve_resume_checkpoint(accelerator: Accelerator, args):
    """Resolve which checkpoint to resume from, or None for a fresh start.
    Priority: explicit --resume_from_checkpoint, else (if --resume) latest full state,
    else (if --resume) latest step-N.safetensors.
    """
    if args is None:
        return None
    explicit = getattr(args, "resume_from_checkpoint", None)
    if explicit is not None:
        if not os.path.exists(explicit):
            if accelerator.is_main_process:
                print(f"[Resume] --resume_from_checkpoint not found: {explicit}; starting fresh.")
            return None
        return explicit
    if getattr(args, "resume", False):
        ckpt = find_latest_full_state(args.output_path)
        if ckpt is None:
            ckpt = find_latest_safetensors(args.output_path)
        if ckpt is None and accelerator.is_main_process:
            print(f"[Resume] No checkpoint found under {args.output_path}; starting fresh from step 0.")
        return ckpt
    return None


def load_weights_only(accelerator: Accelerator, model: DiffusionTrainingModule, ckpt_path):
    """Weights-only resume from a step-N.safetensors. Must be called BEFORE accelerator.prepare
    so DeepSpeed builds its fp32 master copy from the loaded weights. Optimizer/scheduler/RNG
    are NOT restored — expect a small transient loss bump while Adam moments re-accumulate.
    Returns the parsed step.
    """
    state_dict = load_state_dict(ckpt_path)
    dit = model.pipe.dit  # keys have 'pipe.dit.' stripped on save, so they map onto dit directly
    load_result = dit.load_state_dict(state_dict, strict=False)
    step = _step_of(ckpt_path, "step-")
    step = max(step, 0)
    if accelerator.is_main_process:
        print(f"[Resume] Weights-only resume from {ckpt_path} at step {step} "
              f"(missing={len(load_result.missing_keys)}, unexpected={len(load_result.unexpected_keys)}). "
              f"Optimizer momentum NOT restored — expect a small transient loss bump for ~50-200 steps.")
    return step


def load_full_state(accelerator: Accelerator, ckpt_dir):
    """Full DeepSpeed-state resume from a full_state_step-N directory. Must be called AFTER
    accelerator.prepare (the DeepSpeed engine must exist). Returns the restored step.
    """
    # DeepSpeed checkpoints pickle non-tensor globals (e.g. LossScaler). PyTorch>=2.6 defaults
    # torch.load to weights_only=True, which rejects them. We trust our own checkpoint, so force
    # weights_only=False for the duration of load_state.
    _orig_torch_load = torch.load
    def _patched_torch_load(*a, **kw):
        kw["weights_only"] = False
        return _orig_torch_load(*a, **kw)
    torch.load = _patched_torch_load
    try:
        accelerator.load_state(ckpt_dir)
    finally:
        torch.load = _orig_torch_load
    step_file = os.path.join(ckpt_dir, "training_step.json")
    if os.path.exists(step_file):
        with open(step_file) as f:
            step = int(json.load(f).get("num_steps", 0))
    else:
        step = max(_step_of(ckpt_dir, "full_state_step-"), 0)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(f"[Resume] Resumed from full state at step {step}: {ckpt_dir}")
    return step


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        model_logger.keep_full_state = getattr(args, "keep_full_state", model_logger.keep_full_state)

    # Resolve resume checkpoint up front (before building the DeepSpeed engine).
    resume_ckpt = resolve_resume_checkpoint(accelerator, args)
    resumed_steps = 0
    # Weights-only must be loaded BEFORE prepare so DeepSpeed's fp32 master is built from it.
    if resume_ckpt is not None and not os.path.isdir(resume_ckpt):
        resumed_steps = load_weights_only(accelerator, model, resume_ckpt)

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    initialize_deepspeed_gradient_checkpointing(accelerator)

    # Full-state must be loaded AFTER prepare (the DeepSpeed engine must exist).
    if resume_ckpt is not None and os.path.isdir(resume_ckpt):
        resumed_steps = load_full_state(accelerator, resume_ckpt)

    model_logger.num_steps = resumed_steps

    # Fast-forward the data pipeline so we don't re-train on already-seen batches.
    steps_per_epoch = len(dataloader) if len(dataloader) > 0 else 1
    start_epoch = resumed_steps // steps_per_epoch
    skip_batches = resumed_steps % steps_per_epoch
    if resumed_steps > 0 and accelerator.is_main_process:
        print(f"[Resume] Continuing at step {resumed_steps}: start_epoch={start_epoch}, "
              f"skip_batches={skip_batches} (steps_per_epoch={steps_per_epoch}).")

    log_steps = getattr(args, "log_steps", 10) if args is not None else 10

    def _global_grad_norm(model):
        """DeepSpeed computes the global grad norm during step() when
        gradient_clipping is enabled in the config."""
        engine = getattr(model, "engine", model)
        if hasattr(engine, "get_global_grad_norm"):
            norm = engine.get_global_grad_norm()
            if norm is not None:
                return float(norm)
        return None

    for epoch_id in range(start_epoch, num_epochs):
        if epoch_id == start_epoch and skip_batches > 0:
            active_dataloader = skip_first_batches(dataloader, skip_batches)
        else:
            active_dataloader = dataloader
        pbar = tqdm(active_dataloader, disable=not accelerator.is_main_process)
        for data in pbar:
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                # bf16 training has no loss-scaler overflow protection: one
                # non-finite loss would flow through Adam and permanently NaN
                # every parameter. The skip must be synchronized — if only some
                # ranks skipped backward/step, DeepSpeed's collectives would
                # deadlock — so any bad rank makes every rank skip this step.
                bad = (~torch.isfinite(loss.detach())).to(torch.float32)
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(bad, op=torch.distributed.ReduceOp.MAX)
                if bad.item() > 0:
                    if not torch.isfinite(loss):
                        print(f"[rank {accelerator.process_index}] WARNING: non-finite loss "
                              f"({loss.item()}) at step {model_logger.num_steps}; step skipped on all ranks.")
                    optimizer.zero_grad()
                    model_logger.on_step_end(accelerator, model, save_steps, loss=loss.detach())
                    continue
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)

                # Cross-rank mean loss (tiny collective; must run on all ranks).
                loss_mean = accelerator.reduce(loss.detach(), reduction="mean").item()
                grad_norm = _global_grad_norm(model)
                if accelerator.is_main_process:
                    postfix = f"loss={loss_mean:.4f}"
                    if grad_norm is not None:
                        postfix += f", grad_norm={grad_norm:.4f}"
                    pbar.set_postfix_str(postfix)
                    if log_steps and model_logger.num_steps % log_steps == 0:
                        gn = f"{grad_norm:.4f}" if grad_norm is not None else "n/a"
                        print(f"[step {model_logger.num_steps}] loss={loss_mean:.4f} grad_norm={gn}", flush=True)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)



def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)


def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
