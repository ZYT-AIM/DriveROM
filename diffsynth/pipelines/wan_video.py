import torch, types, math
import numpy as np
from PIL import Image
from einops import repeat
from typing import Optional, Union
from einops import rearrange
from dataclasses import dataclass
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Optional
from typing_extensions import Literal
from transformers import Wav2Vec2Processor

from ..core.device.npu_compatible_device import get_device_type
from ..diffusion.flow_match import FlowMatchScheduler
from ..core import ModelConfig, gradient_checkpoint_forward
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit

from ..models.wan_video_dit import WanModel, sinusoidal_embedding_1d
from ..models.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer
from ..models.wan_video_vae import WanVideoVAE
from ..models.wan_video_image_encoder import WanImageEncoder


@dataclass
class CameraPoseSequence:
    """Camera pose sequence for camera control.

    Attributes:
        c2ws: Camera-to-world transformation matrices.
            Shape: [num_frames, 4, 4]. Should be absolute (will be relativized
            so that the first frame becomes the coordinate origin).
        intrinsics: Camera intrinsic parameters (fx, fy, cx, cy) in **pixel
            coordinates** for the target video resolution (height × width).
            Shape: [4] if shared across all frames, or [num_frames, 4] for
            per-frame intrinsics.
    """
    c2ws: torch.Tensor
    intrinsics: torch.Tensor


class WanVideoPipeline(BasePipeline):

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler("Wan")
        self.tokenizer: HuggingfaceTokenizer = None
        self.text_encoder: WanTextEncoder = None
        self.image_encoder: WanImageEncoder = None
        self.dit: WanModel = None
        self.vae: WanVideoVAE = None
        self.in_iteration_models = ("dit",)
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_PromptEmbedder(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_ContextVideoEmbedder(),
            WanVideoUnit_ImageEmbedderFused(),
            WanVideoUnit_CameraControl(),
            WanVideoUnit_UnifiedSequenceParallel(),
            WanVideoUnit_CfgMerger(),
        ]
        self.model_fn = model_fn_wan_video
        self.compilable_models = ["dit"]


    def enable_usp(self):
        from ..utils.xfuser import get_sequence_parallel_world_size, usp_attn_forward, usp_dit_forward, usp_vace_forward

        for block in self.dit.blocks:
            block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
        self.dit.forward = types.MethodType(usp_dit_forward, self.dit)
        self.sp_size = get_sequence_parallel_world_size()
        self.use_unified_sequence_parallel = True


    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
        redirect_common_files: bool = True,
        use_usp: bool = False,
        vram_limit: float = None,
    ):
        # Redirect model path
        if redirect_common_files:
            redirect_dict = {
                "models_t5_umt5-xxl-enc-bf16.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors"),
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors"),
                "Wan2.1_VAE.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "Wan2.1_VAE.safetensors"),
                "Wan2.2_VAE.pth": ("DiffSynth-Studio/Wan-Series-Converted-Safetensors", "Wan2.2_VAE.safetensors"),
            }
            for model_config in model_configs:
                if model_config.origin_file_pattern is None or model_config.model_id is None:
                    continue
                if model_config.origin_file_pattern in redirect_dict and model_config.model_id != redirect_dict[model_config.origin_file_pattern][0]:
                    print(f"To avoid repeatedly downloading model files, ({model_config.model_id}, {model_config.origin_file_pattern}) is redirected to {redirect_dict[model_config.origin_file_pattern]}. You can use `redirect_common_files=False` to disable file redirection.")
                    model_config.model_id = redirect_dict[model_config.origin_file_pattern][0]
                    model_config.origin_file_pattern = redirect_dict[model_config.origin_file_pattern][1]
        
        if use_usp:
            from ..utils.xfuser import initialize_usp
            initialize_usp(device)
            import torch.distributed as dist
            from ..core.device.npu_compatible_device import get_device_name
            if dist.is_available() and dist.is_initialized():
                device = get_device_name()

        # Initialize pipeline
        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)
        
        # Fetch models
        pipe.text_encoder = model_pool.fetch_model("wan_video_text_encoder")
        pipe.dit = model_pool.fetch_model("wan_video_dit", index=2)
        pipe.vae = model_pool.fetch_model("wan_video_vae")
        pipe.image_encoder = model_pool.fetch_model("wan_video_image_encoder")

        # Size division factor
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        # Initialize tokenizer and processor
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            pipe.tokenizer = HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=512, clean='whitespace')
        
        # Unified Sequence Parallel
        if use_usp: pipe.enable_usp()
        
        # VRAM Management
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe


    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        # Video-to-video
        context_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # Precise camera pose control
        camera_poses: Optional[CameraPoseSequence] = None,
        context_camera_poses: Optional[CameraPoseSequence] = None,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 3.0,
        cfg_merge: Optional[bool] = False,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        framewise_decoding: bool = False,
        # progress_bar
        progress_bar_cmd=tqdm,
        output_type: Optional[Literal["quantized", "floatpoint"]] = "quantized",
    ):
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)
        
        # Inputs
        inputs_posi = {
            "prompt": prompt, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt, "num_inference_steps": num_inference_steps,
        }
        inputs_shared = {
            "input_image": input_image,
            "context_video": context_video, "denoising_strength": denoising_strength,
            "camera_poses": camera_poses, "context_camera_poses": context_camera_poses,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "framewise_decoding": framewise_decoding,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):   
            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            
            # Inference
            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            # Scheduler
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])

            # Keep context latents clean after each denoising step
            if "context_latents" in inputs_shared:
                ctx_len = inputs_shared["context_latent_length"]
                inputs_shared["latents"][:, :, :ctx_len] = inputs_shared["context_latents"]
                if "first_frame_latents" in inputs_shared:
                    inputs_shared["latents"][:, :, ctx_len:ctx_len + 1] = inputs_shared["first_frame_latents"]
            elif "first_frame_latents" in inputs_shared:
                inputs_shared["latents"][:, :, 0:1] = inputs_shared["first_frame_latents"]

        # Strip context latents before decoding (only decode target)
        if "context_latent_length" in inputs_shared:
            ctx_len = inputs_shared["context_latent_length"]
            inputs_shared["latents"] = inputs_shared["latents"][:, :, ctx_len:]

        # Decode
        self.load_models_to_device(['vae'])
        if framewise_decoding:
            video = self.vae.decode_framewise(inputs_shared["latents"], device=self.device)
        else:
            video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if output_type == "quantized":
            video = self.vae_output_to_video(video)
        elif output_type == "floatpoint":
            pass
        self.load_models_to_device([])
        return video


class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames"),
            output_params=("height", "width", "num_frames"),
        )

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}



class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames", "seed", "rand_device"),
            output_params=("noise",)
        )

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device):
        length = (num_frames - 1) // 4 + 1
        shape = (1, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        return {"noise": noise}
    


class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_video", "noise", "tiled", "tile_size", "tile_stride", "framewise_decoding"),
            output_params=("latents", "input_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_video, noise, tiled, tile_size, tile_stride, framewise_decoding):
        if input_video is None:
            return {"latents": noise}
        pipe.load_models_to_device(self.onload_model_names)
        input_video = pipe.preprocess_video(input_video)
        if framewise_decoding:
            input_latents = pipe.vae.encode_framewise(input_video, device=pipe.device)
        else:
            input_latents = pipe.vae.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents}


class WanVideoUnit_ContextVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("context_video", "latents", "input_latents", "noise", "tiled", "tile_size", "tile_stride"),
            output_params=("latents", "input_latents", "context_latent_length", "context_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, context_video, latents, input_latents, noise, tiled, tile_size, tile_stride):
        if context_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        ctx_vid = pipe.preprocess_video(context_video)
        ctx_latents = pipe.vae.encode(
            ctx_vid, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        ).to(dtype=pipe.torch_dtype, device=pipe.device)
        ctx_len = ctx_latents.shape[2]
        if pipe.scheduler.training:
            full_input_latents = torch.cat([ctx_latents, input_latents], dim=2)
            full_noise = torch.cat([torch.zeros_like(ctx_latents), noise], dim=2)
            return {
                "input_latents": full_input_latents,
                "latents": full_noise,
                "context_latent_length": ctx_len,
            }
        else:
            full_latents = torch.cat([ctx_latents, latents], dim=2)
            return {
                "latents": full_latents,
                "context_latent_length": ctx_len,
                "context_latents": ctx_latents,
            }


class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("context",),
            onload_model_names=("text_encoder",)
        )
    
    def encode_prompt(self, pipe: WanVideoPipeline, prompt):
        ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(pipe.device)
        mask = mask.to(pipe.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_emb = pipe.text_encoder(ids, mask)
        for i, v in enumerate(seq_lens):
            prompt_emb[:, v:] = 0
        return prompt_emb

    def process(self, pipe: WanVideoPipeline, prompt) -> dict:
        pipe.load_models_to_device(self.onload_model_names)
        prompt_emb = self.encode_prompt(pipe, prompt)
        return {"context": prompt_emb}
    

class WanVideoUnit_ImageEmbedderFused(PipelineUnit):
    """
    Encode input image to latents using VAE. This unit is for Wan-AI/Wan2.2-TI2V-5B.
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "latents", "height", "width", "tiled", "tile_size", "tile_stride", "context_latent_length"),
            output_params=("latents", "fuse_vae_embedding_in_latents", "first_frame_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, latents, height, width, tiled, tile_size, tile_stride, context_latent_length):
        if input_image is None or not pipe.dit.fuse_vae_embedding_in_latents:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).transpose(0, 1)
        z = pipe.vae.encode([image], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        # When context is prepended, target's first frame is at ctx_len
        offset = context_latent_length if context_latent_length is not None else 0
        latents[:, :, offset:offset + 1] = z
        return {"latents": latents, "fuse_vae_embedding_in_latents": True, "first_frame_latents": z}


def _relative_to_prev_frame(c2ws):
    F = c2ws.shape[0]
    out = torch.eye(4, dtype=c2ws.dtype, device=c2ws.device).unsqueeze(0).expand(F, -1, -1).contiguous()
    if F > 1:
        prev_inv = torch.linalg.inv(c2ws[:-1])
        out[1:] = prev_inv @ c2ws[1:]
    return out


def _symlog(v, s, y_max):
    """Symmetric-log normalization to roughly [-1, 1]: 0 -> 0, ±y_max -> ±1."""
    return torch.sign(v) * torch.log1p(s * v.abs()) / math.log1p(s * y_max)


def _ego_motion_features(rel_c2ws):
    """Map relative-to-previous camera poses to ego-motion features.

    The camera-pose computation is: forward = +z_cam, lateral = +x_cam,
    yaw = atan2(R[0,2], R[2,2]). Values are symlog-normalized with the constants,
    then packed 4 video frames -> one 12-dim latent-frame feature
    (frame 0 repeated 3x, matching the VAE's 4x causal temporal compression).
    Returns [F_latent, 12].
    """
    forward = rel_c2ws[:, 2, 3]
    lateral = rel_c2ws[:, 0, 3]
    yaw = torch.atan2(rel_c2ws[:, 0, 2], rel_c2ws[:, 2, 2])
    feats = torch.stack([
        _symlog(forward, s=1.0, y_max=2.5),
        _symlog(lateral, s=1000.0, y_max=0.01),
        _symlog(yaw, s=1000.0, y_max=math.pi / 300),
    ], dim=-1)
    feats = torch.cat([feats[:1].expand(3, -1), feats])  # F % 4 == 1 -> F + 3
    return feats.reshape(-1, 12)


def _rt_to_latents(poses, num_video_frames):
    """Subsample per-video-frame RT (3x4) to per-latent-frame and flatten to 12-dim.
    Returns tensor [F_latent, 12].
    """
    latent_indices = [0] + list(range(4, num_video_frames, 4))
    latent_indices = [i for i in latent_indices if i < num_video_frames]
    latent_poses = poses[latent_indices, :3, :4].reshape(len(latent_indices), 12)
    return latent_poses

def _pose_field(poses, name):
    """Read a field from either a CameraPoseSequence object or a dict."""
    if isinstance(poses, dict):
        return poses[name]
    return getattr(poses, name)


def compute_camera_control(camera_poses, context_camera_poses, device, dtype):
    """Build camera conditioning from context + target poses.

    1. Change of basis to the video's first frame.
    2. Previous-frame deltas, computed per clip on top of step 1.

    Outputs, concatenated along the latent-frame axis (context first):
    - `abs_rt_input`: flattened 3x4 RT from step 1, [1, F_ctx_lat + F_tgt_lat, 12];
    - `ego_motion`: per-latent-frame (forward, lateral, yaw) features from
      step 2, [1, F_ctx_lat + F_tgt_lat, 12].

    `context_camera_poses` may be None (no context video); then only the target
    clip is encoded.
    """
    tgt_c2ws = _pose_field(camera_poses, "c2ws").to(device=device, dtype=torch.float32)
    clips = [tgt_c2ws]
    if context_camera_poses is not None:
        ctx_c2ws = _pose_field(context_camera_poses, "c2ws").to(device=device, dtype=torch.float32)
        clips.insert(0, ctx_c2ws)

    w2c_first = torch.linalg.inv(tgt_c2ws[0])
    clips = [w2c_first @ c2ws for c2ws in clips]

    abs_rt = torch.cat([_rt_to_latents(c2ws, c2ws.shape[0]) for c2ws in clips], dim=0)
    ego = torch.cat([_ego_motion_features(_relative_to_prev_frame(c2ws)) for c2ws in clips], dim=0)

    return {
        "abs_rt_input": abs_rt.unsqueeze(0).to(dtype=dtype),
        "ego_motion": ego.unsqueeze(0).to(dtype=dtype),
    }


class WanVideoUnit_CameraControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("camera_poses", "context_camera_poses"),
            output_params=("abs_rt_input", "ego_motion"),
        )

    def process(self, pipe: WanVideoPipeline, camera_poses, context_camera_poses):
        if camera_poses is None:
            return {}
        return compute_camera_control(
            camera_poses, context_camera_poses, pipe.device, pipe.torch_dtype,
        )


class WanVideoUnit_UnifiedSequenceParallel(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=(), output_params=("use_unified_sequence_parallel",))

    def process(self, pipe: WanVideoPipeline):
        if hasattr(pipe, "use_unified_sequence_parallel"):
            if pipe.use_unified_sequence_parallel:
                return {"use_unified_sequence_parallel": True}
        return {}


class WanVideoUnit_CfgMerger(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)
        self.concat_tensor_names = ["context", "clip_feature", "y"]

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if not inputs_shared["cfg_merge"]:
            return inputs_shared, inputs_posi, inputs_nega
        for name in self.concat_tensor_names:
            tensor_posi = inputs_posi.get(name)
            tensor_nega = inputs_nega.get(name)
            tensor_shared = inputs_shared.get(name)
            if tensor_posi is not None and tensor_nega is not None:
                inputs_shared[name] = torch.concat((tensor_posi, tensor_nega), dim=0)
            elif tensor_shared is not None:
                inputs_shared[name] = torch.concat((tensor_shared, tensor_shared), dim=0)
        inputs_posi.clear()
        inputs_nega.clear()
        return inputs_shared, inputs_posi, inputs_nega


def model_fn_wan_video(
    dit: WanModel,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    use_unified_sequence_parallel: bool = False,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    fuse_vae_embedding_in_latents: bool = False,
    **kwargs,
):
    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)

    # Timestep
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        # Clean-conditioning frames get timestep 0: all context frames plus the
        # target's first frame (the fused conditioning image). Without context
        # this reduces to the original behavior (frame 0 only).
        f_ctx_t = kwargs.get("context_latent_length", None)
        num_clean = 1 if not f_ctx_t else f_ctx_t + 1
        tokens_per_frame = latents.shape[3] * latents.shape[4] // 4
        timestep = torch.concat([
            torch.zeros((num_clean, tokens_per_frame), dtype=latents.dtype, device=latents.device),
            torch.ones((latents.shape[2] - num_clean, tokens_per_frame), dtype=latents.dtype, device=latents.device) * timestep
        ]).flatten()
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        ego_motion = kwargs.get("ego_motion", None)
        if ego_motion is not None:
            # Ego-motion AdaLN: per-latent-frame embedding added to the
            # per-token time embedding (flows into t_mod and the head).
            ego_emb = dit.ego_motion_embedder(ego_motion)  # [B, F_lat, dim]
            t = t + torch.repeat_interleave(ego_emb, tokens_per_frame, dim=1)
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    
    context = dit.text_embedding(context)

    x = latents

    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)
        
    x = dit.patchify(x)
    f, h, w = x.shape[2:]
    grid_size = (f, h, w)

    x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()

    f_ctx = kwargs.get("context_latent_length", None)
    abs_rt_input = kwargs.get("abs_rt_input", None)

    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]
        
    # Block
    for block_id, block in enumerate(dit.blocks):
        x = gradient_checkpoint_forward(
            block,
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            x, context, t_mod, freqs, grid_size, f_ctx, abs_rt_input
        )
            
    x = dit.head(x, t)
    
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x

    x = dit.unpatchify(x, (f, h, w))
    return x
