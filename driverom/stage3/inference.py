"""Stage3 few-step AR inference."""

import sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from diffsynth.utils.data import save_video, VideoData
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.pipelines.wan_video_ar import ar_rollout
from diffsynth.core.data.operators import LoadCameraPoses
from diffsynth.core import load_state_dict
from diffsynth.models.wan_video_dit_ar import TI2V_5B_AR_KWARGS, WanModelAR, init_ar_modules

CHECKPOINT = "/path/to/ckpt/stage3/step-xxx.safetensors"
MODEL = "/path/to/Wan2.2-TI2V-5B"

def build_pipe(args, device: str = "cuda"):
    # Only T5 + VAE go through the pipeline loader; the DiT is AR-native.
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        use_usp=False,
        model_configs=[
            ModelConfig(path=args.t5_path),
            ModelConfig(path=args.vae_path),
        ],
        tokenizer_config=ModelConfig(path=args.tokenizer_path),
    )

    with torch.device(device):
        dit = WanModelAR(**TI2V_5B_AR_KWARGS)
    dit = dit.to(device=device, dtype=torch.bfloat16)
    init_ar_modules(
        dit,
        top_k=args.top_k,
        window_size=args.window_size,
        chunk_size=args.num_frame_per_block,
        attn_sink_first_target=args.attn_sink_first_target,
    )

    state_dict = load_state_dict(args.checkpoint)
    # AR checkpoints saved with remove_prefix_in_ckpt=pipe.dit. may be raw.
    if any(k.startswith("pipe.dit.") for k in state_dict):
        state_dict = {k.replace("pipe.dit.", "", 1): v for k, v in state_dict.items()}
    missing, unexpected = dit.load_state_dict(state_dict, strict=False)
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[AR] loaded {args.checkpoint}: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        raise RuntimeError(f"AR checkpoint missing {len(missing)} keys, e.g. {missing[:5]}")

    dit.eval().requires_grad_(False)
    pipe.dit = dit
    return pipe


def run_units(pipe, args, input_image, context_video, camera_poses, context_camera_poses, seed=None):
    if seed is None:
        seed = args.seed
    inputs_posi = {
        "prompt": args.prompt,
        "num_inference_steps": args.num_inference_steps,
    }
    inputs_nega = {
        "negative_prompt": "",
        "num_inference_steps": args.num_inference_steps,
    }
    inputs_shared = {
        "input_image": input_image,
        "context_video": context_video,
        "denoising_strength": 1.0,
        "camera_poses": camera_poses,
        "context_camera_poses": context_camera_poses,
        "seed": seed,
        "rand_device": "cpu",
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "cfg_scale": args.cfg_scale,
        "cfg_merge": False,
        "sigma_shift": args.sigma_shift,
        "tiled": False,
        "tile_size": (30, 52),
        "tile_stride": (15, 26),
        "framewise_decoding": False,
    }
    for unit in pipe.units:
        inputs_shared, inputs_posi, _ = pipe.unit_runner(
            unit, pipe, inputs_shared, inputs_posi, inputs_nega
        )
    return inputs_shared, inputs_posi


def generate_video(
    pipe,
    args,
    input_image,
    context_video,
    camera_poses,
    context_camera_poses,
    seed=None,
):
    """Run AR KV-cache rollout and decode to video frames."""
    if seed is None:
        seed = args.seed
    pipe.scheduler.set_timesteps(
        args.num_inference_steps, denoising_strength=1.0, shift=args.sigma_shift
    )
    inputs_shared, inputs_posi = run_units(
        pipe, args, input_image, context_video, camera_poses, context_camera_poses, seed=seed
    )

    pipe.load_models_to_device(pipe.in_iteration_models)
    latents = ar_rollout(
        pipe,
        inputs_shared,
        inputs_posi,
        num_frame_per_block=args.num_frame_per_block,
        context_noise=args.context_noise,
        seed=seed,
        sampling=args.sampling,
    )

    pipe.load_models_to_device(["vae"])
    video = pipe.vae.decode(latents, device=pipe.device)
    return pipe.vae_output_to_video(video)


args = SimpleNamespace(
    checkpoint=CHECKPOINT,
    num_frame_per_block=1,
    top_k=5,
    window_size=3,
    attn_sink_first_target=True,
    prompt="This is the video captured by the front-facing camera in the self-driving scenario.",
    height=480,
    width=832,
    num_frames=81,
    num_inference_steps=4,
    sampling="renoise",
    sigma_shift=5.0,
    cfg_scale=1.0,
    seed=0,
    context_noise=0.0,
    t5_path=f"{MODEL}/models_t5_umt5-xxl-enc-bf16.pth",
    vae_path=f"{MODEL}/Wan2.2_VAE.pth",
    tokenizer_path=f"{MODEL}/google/umt5-xxl/",
)

pipe = build_pipe(args)
input_image = VideoData(video_file=f"examples/9f0a/9f0a_seg002.mp4", height=args.height, width=args.width)[0]
context_video = VideoData(video_file=f"examples/9f0a/9f0a_seg001.mp4", height=args.height, width=args.width)
cam = LoadCameraPoses(target_resolution=(args.height, args.width))
camera_poses = cam("examples/9f0a/9f0a_seg002.json")
context_camera_poses = cam("examples/9f0a/9f0a_seg001.json")

video = generate_video(pipe, args, input_image, context_video, camera_poses, context_camera_poses)
if not dist.is_initialized() or dist.get_rank() == 0:
    save_video(video, "test_ar_9f0a.mp4", fps=10, quality=10)
