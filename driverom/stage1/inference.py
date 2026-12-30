"""HyDRA stage-1 inference on the DriveROM data format."""
import torch
from diffsynth.utils.data import save_video, VideoData
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from PIL import Image
import torch.distributed as dist
from diffsynth.core.data.operators import LoadCameraPoses
from diffsynth.core import load_state_dict
from diffsynth.models.wan_video_dit import init_extra_modules

CHECKPOINT = "/path/to/ckpt/hydra/step-xxx.safetensors"
MODEL = "/path/to/Wan2.2-TI2V-5B"

pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    use_usp=False,
    model_configs=[
        ModelConfig([f"{MODEL}/diffusion_pytorch_model-00001-of-00003.safetensors",
                     f"{MODEL}/diffusion_pytorch_model-00002-of-00003.safetensors",
                     f"{MODEL}/diffusion_pytorch_model-00003-of-00003.safetensors"
                    ]),
        ModelConfig(path=f"{MODEL}/models_t5_umt5-xxl-enc-bf16.pth"),
        ModelConfig(path=f"{MODEL}/Wan2.2_VAE.pth"),
    ],
    tokenizer_config=ModelConfig(path=f"{MODEL}/google/umt5-xxl/"),
)

init_extra_modules(pipe.dit, top_k=5, window_size=3, hydra=True)

state_dict = load_state_dict(CHECKPOINT)
missing, unexpected = pipe.dit.load_state_dict(state_dict, strict=False)
print(f"[pretrain load] missing={len(missing)} unexpected={len(unexpected)}")
if unexpected: print("  unexpected sample:", unexpected[:5])

input_image = VideoData(video_file="examples/9f0a/9f0a_seg002.mp4", height=480, width=832)[0]
camera_pose_loader = LoadCameraPoses(target_resolution=(480, 832))
camera_poses = camera_pose_loader("examples/9f0a/9f0a_seg002.json")
context_video = VideoData(video_file="examples/9f0a/9f0a_seg001.mp4", height=480, width=832)
context_camera_poses = camera_pose_loader("examples/9f0a/9f0a_seg001.json")

video = pipe(
    prompt="This is the video captured by the front-facing camera in the self-driving scenario.",
    negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
    seed=0,
    input_image=input_image, context_video=context_video,
    camera_poses=camera_poses, context_camera_poses=context_camera_poses, num_frames=81, num_inference_steps=50, cfg_scale=3.0,
)
if not dist.is_initialized() or dist.get_rank() == 0:
    save_video(video, "test_hydra_9f0a.mp4", fps=10, quality=10)