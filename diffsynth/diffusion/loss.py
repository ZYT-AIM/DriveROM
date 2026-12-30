from .base_pipeline import BasePipeline
import torch


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    
    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
    
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


def DriveROMLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    ctx_len = inputs["context_latent_length"]
    input_latents = inputs["input_latents"]

    ctx_drop_prob = inputs.get("ctx_drop_prob", 0.1)
    if ctx_len and torch.rand(1).item() < ctx_drop_prob:
        input_latents = input_latents[:, :, ctx_len:]
        for key in ("abs_rt_input", "ego_motion"):
            if inputs.get(key) is not None:
                inputs[key] = inputs[key][:, ctx_len:]
        inputs["context_latent_length"] = None
        ctx_len = 0

    noise = torch.randn_like(input_latents)
    noisy_latents = pipe.scheduler.add_noise(input_latents, noise, timestep)

    if ctx_len:
        noisy_latents[:, :, :ctx_len] = input_latents[:, :, :ctx_len]

    inputs["latents"] = noisy_latents

    training_target = pipe.scheduler.training_target(
        input_latents[:, :, ctx_len:], noise[:, :, ctx_len:], timestep
    )

    has_first_frame = "first_frame_latents" in inputs
    if has_first_frame:
        inputs["latents"][:, :, ctx_len:ctx_len + 1] = inputs["first_frame_latents"]

    noise_pred = pipe.dit(x=inputs["latents"], timestep=timestep, **inputs)

    pred_start = ctx_len + (1 if has_first_frame else 0)
    tgt_start = 1 if has_first_frame else 0

    loss = torch.nn.functional.mse_loss(
        noise_pred[:, :, pred_start:].float(),
        training_target[:, :, tgt_start:].float()
    )
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss
