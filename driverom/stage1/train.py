import torch, os, argparse, accelerate, warnings
from diffsynth.core import load_state_dict
from diffsynth.core.data.unified_dataset import PairedUnifiedDataset, ParquetPairedUnifiedDataset
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath, LoadCameraPoses
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.diffusion.logger import ModelLogger
from diffsynth.diffusion.loss import DriveROMLoss
from diffsynth.diffusion.parsers import add_general_config, add_video_size_config
from diffsynth.diffusion.runner import launch_training_task
from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.models.wan_video_dit import init_extra_modules
from diffsynth.utils.state_dict_converters.wan_video_dit import maybe_wan_video_dit_from_diffusers
from diffsynth.utils.prompt_utils import drop_prompt_suffix

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class DriveROMTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None, pretrained_path=None,
        tokenizer_path=None,
        trainable_models=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        top_k=5,
        window_size=3,
        suffix_dropout_prob=0.0,
    ):
        super().__init__()
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. Forcing it on.")
            use_gradient_checkpointing = True

        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)

        init_extra_modules(self.pipe.dit, top_k=top_k, window_size=window_size)

        if pretrained_path is not None:
            state_dict = load_state_dict(pretrained_path)
            state_dict = maybe_wan_video_dit_from_diffusers(state_dict)
            missing, unexpected = self.pipe.dit.load_state_dict(state_dict, strict=False)
            print(f"[pretrain load] missing={len(missing)} unexpected={len(unexpected)}")
            if unexpected: print("  unexpected sample:", unexpected[:5])

        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models)

        if task.endswith(":train"):
            from diffsynth.pipelines.wan_video import WanVideoUnit_CameraControl
            self.pipe.units = list(self.pipe.units) + [WanVideoUnit_CameraControl()]

        self.switch_pipe_to_training_mode(self.pipe, trainable_models, task=task)

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.suffix_dropout_prob = suffix_dropout_prob
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DriveROMLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DriveROMLoss(pipe, **inputs_shared, **inputs_posi),
        }

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared

    def get_pipeline_inputs(self, data):
        # Suffix dropout: keep only the anchor sentence for a fraction of
        # samples so anchor-only inference prompts stay in-distribution.
        prompt = data["prompt"]
        if self.suffix_dropout_prob > 0 and torch.rand(1).item() < self.suffix_dropout_prob:
            prompt = drop_prompt_suffix(prompt)
        inputs_posi = {"prompt": prompt}
        inputs_nega = {}
        inputs_shared = {
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def parse_args():
    parser = argparse.ArgumentParser(description="DriveROM Stage1 Teacher Training.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true")
    parser.add_argument("--pretrained_path", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--window_size", type=int, default=3)
    parser.add_argument(
        "--suffix_dropout_prob", type=float, default=0.1,
        help="Probability of keeping only the anchor sentence of the prompt "
             "during training (0 disables). With --cache_index_path, requires "
             "--anchor_embedding_path."
    )
    parser.add_argument(
        "--anchor_embedding_path", type=str, default=None,
        help="Precomputed anchor-prompt T5 embedding (.pt) for suffix dropout "
             "in cache-based training. Generate with "
             "driverom/preprocess/encode_prompt.py."
    )
    parser.add_argument(
        "--cache_index_path",
        type=str, default=None,
        help="If set, load per-sample parquet cache from this jsonl index "
             "instead of raw video/camera_poses from --dataset_metadata_path. "
             "Requires --task sft:train so per-sample-encoder units are pruned."
    )
    return parser


if __name__ == "__main__":
    parser = parse_args()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )

    video_operator = PairedUnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=16,
        width_division_factor=16,
        num_frames=args.num_frames,
        time_division_factor=4,
        time_division_remainder=1,
    )
    camera_operator = ToAbsolutePath(args.dataset_base_path) >> LoadCameraPoses(
        target_resolution=(args.height, args.width) if args.height and args.width else None
    )

    if args.cache_index_path is not None:
        if not args.task.endswith(":train"):
            warnings.warn(
                f"--cache_index_path is set but --task={args.task!r}; consider "
                "sft:train so per-sample-encoder units (VAE/text/camera) are pruned."
            )
        dataset = ParquetPairedUnifiedDataset(
            cache_index_path=args.cache_index_path,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            repeat=args.dataset_repeat,
            suffix_dropout_prob=args.suffix_dropout_prob,
            anchor_embedding_path=args.anchor_embedding_path,
        )
    else:
        dataset = PairedUnifiedDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.dataset_metadata_path,
            repeat=args.dataset_repeat,
            data_file_keys=args.data_file_keys.split(","),
            main_data_operator=video_operator,
            special_operator_map={
                "camera_poses": camera_operator,
            },
        )

    model = DriveROMTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        pretrained_path=args.pretrained_path,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        top_k=args.top_k,
        window_size=args.window_size,
        suffix_dropout_prob=args.suffix_dropout_prob,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
