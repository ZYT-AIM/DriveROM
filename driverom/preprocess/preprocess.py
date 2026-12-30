"""Precompute DriveROM per-sample encoder outputs into parquet files.

Per-sample cache design (see `parquet_schema.py` for the exact schema):
- The preprocessor iterates the raw metadata csv/json shard-by-shard on each
  DDP rank, runs the VAE + text encoder on each RAW sample, and writes one
  parquet file per sample under `--output_path/<mirror-of-video-path>.parquet`.
- Pairing is deliberately NOT done here — the target/context pair is drawn
  at load time by `ParquetPairedUnifiedDataset` so pairs are re-randomized
  every epoch, and the cache is independent of the world size used to build it.

Camera control is intentionally NOT precomputed. `compute_camera_control`
depends on BOTH target and context poses via a `w2c_first` change of basis
using the target's frame-0, so it must run after pairing at load time. We
cache only the raw c2ws / intrinsics; the load-time cost is a handful of 4x4
inverses (millisecond-scale).
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import warnings
from typing import Any

import torch
import torch.distributed as dist
from tqdm import tqdm

from diffsynth.core.data.unified_dataset import PairedUnifiedDataset
from diffsynth.core.data.operators import ToAbsolutePath, LoadCameraPoses
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from driverom.preprocess.parquet_io import (
    tensor_to_record_fields,
    write_parquet_atomic,
)
from driverom.preprocess.parquet_schema import driverom_sample_schema


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DriveROM per-sample parquet preprocess.")
    p.add_argument("--dataset_base_path", type=str, required=True)
    p.add_argument("--dataset_metadata_path", type=str, required=True)
    p.add_argument("--output_path", type=str, required=True,
                   help="Root dir under which per-sample parquet files are written.")
    p.add_argument("--data_file_keys", type=str, default="video,camera_poses")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=81)
    p.add_argument("--max_pixels", type=int, default=1920 * 1080)
    p.add_argument("--model_paths", type=str, default=None,
                   help="JSON list of VAE + text-encoder model_paths (skip DiT).")
    p.add_argument("--model_id_with_origin_paths", type=str, default=None)
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--negative_prompt", type=str, default="")
    p.add_argument("--tiled_vae", action="store_true")
    p.add_argument("--skip_existing", action="store_true", default=True)
    p.add_argument("--verify_first_frame_latent", action="store_true", default=True,
                   help="For the first successful sample on each rank, verify that "
                        "input_latents[:, :, 0:1] equals vae.encode(first_frame). "
                        "If it doesn't, first_frame_latents are cached explicitly.")
    return p.parse_args()


def _parse_model_configs(model_paths: str | None, model_id_with_origin_paths: str | None) -> list[ModelConfig]:
    import json
    configs: list[ModelConfig] = []
    if model_paths is not None:
        for path in json.loads(model_paths):
            configs.append(ModelConfig(path=path) if isinstance(path, str) else ModelConfig(path=path))
    if model_id_with_origin_paths is not None:
        for entry in model_id_with_origin_paths.split(","):
            model_id, origin = entry.split(":", 1)
            configs.append(ModelConfig(model_id=model_id, origin_file_pattern=origin))
    return configs


def _sample_output_path(video_rel_path: str, base_path: str, output_path: str) -> str:
    """Mirror the raw video's relative path under output_path, appending .parquet."""
    if video_rel_path.startswith(base_path):
        rel = os.path.relpath(video_rel_path, base_path)
    else:
        rel = video_rel_path.lstrip("/")
    return os.path.join(output_path, rel + ".parquet")


def _encode_text(pipe: WanVideoPipeline, prompt: str) -> torch.Tensor:
    """Mirror WanVideoUnit_PromptEmbedder.encode_prompt: keep full padded length
    with zeros beyond real seq_len (DiT cross-attn expects that shape)."""
    ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids = ids.to(pipe.device)
    mask = mask.to(pipe.device)
    with torch.no_grad():
        seq_lens = mask.gt(0).sum(dim=1).long()
        emb = pipe.text_encoder(ids, mask)
        for i, v in enumerate(seq_lens):
            emb[:, v:] = 0
    return emb.contiguous()


def _encode_video_latents(pipe: WanVideoPipeline, frames: list, tiled: bool) -> torch.Tensor:
    """Reproduce WanVideoUnit_InputVideoEmbedder for the VAE latents."""
    video = pipe.preprocess_video(frames).to(device=pipe.device, dtype=pipe.torch_dtype)
    with torch.no_grad():
        latents = pipe.vae.encode(video, device=pipe.device, tiled=tiled)
    return latents


def _init_dist() -> tuple[int, int]:
    """Return (rank, world_size). Single-process if torchrun env is absent."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank % torch.cuda.device_count())
    else:
        rank, world_size = 0, 1
    return rank, world_size


def _record_from_sample(
    pipe: WanVideoPipeline,
    data: dict,
    args: argparse.Namespace,
    force_store_first_frame: bool,
) -> tuple[dict[str, Any], bool]:
    """Run VAE + text encoder on one raw sample, return the parquet row dict.

    Second return value is True when this sample was verified to have
    `input_latents[:, :, 0:1] == vae.encode(first_frame)`.
    """
    frames = data["video"]
    prompt = data.get("prompt", "")
    height, width = frames[0].size[1], frames[0].size[0]
    num_frames = len(frames)

    input_latents = _encode_video_latents(pipe, frames, args.tiled_vae)
    text_emb = _encode_text(pipe, prompt)

    camera_poses = data["camera_poses"]
    c2ws = camera_poses.c2ws.contiguous().cpu()
    intr = camera_poses.intrinsics.contiguous().cpu()

    first_frame_ok = False
    first_frame_latents_fields: dict[str, Any] = {
        "first_frame_latents_bytes": None,
        "first_frame_latents_shape": None,
        "first_frame_latents_dtype": None,
    }
    need_ff = args.verify_first_frame_latent or force_store_first_frame
    if need_ff:
        with torch.no_grad():
            ff_video = pipe.preprocess_video([frames[0]]).to(device=pipe.device, dtype=pipe.torch_dtype)
            ff_latent = pipe.vae.encode(ff_video, device=pipe.device, tiled=args.tiled_vae)
        equal = torch.allclose(
            ff_latent.float().cpu(),
            input_latents[:, :, 0:1].float().cpu(),
            atol=1e-3, rtol=1e-3,
        )
        first_frame_ok = bool(equal)
        # Store the field only when we can't rely on input_latents[:, :, 0:1].
        if not equal or force_store_first_frame:
            first_frame_latents_fields = tensor_to_record_fields(ff_latent, "first_frame_latents")

    row: dict[str, Any] = {
        "video_path": data["_video_path"],
        "camera_poses_path": data["_camera_poses_path"],
        "prompt": prompt,
        "height": int(height),
        "width": int(width),
        "num_frames": int(num_frames),
        **tensor_to_record_fields(input_latents, "input_latents"),
        **first_frame_latents_fields,
        **tensor_to_record_fields(text_emb, "text_embedding"),
        **tensor_to_record_fields(c2ws, "c2ws"),
        **tensor_to_record_fields(intr, "intrinsics"),
    }
    return row, first_frame_ok


def main() -> None:
    args = parse_args()
    rank, world_size = _init_dist()

    device = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")

    tok_cfg = (
        ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
        if args.tokenizer_path is None else ModelConfig(path=args.tokenizer_path)
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=_parse_model_configs(args.model_paths, args.model_id_with_origin_paths),
        tokenizer_config=tok_cfg,
    )
    if pipe.vae is None or pipe.text_encoder is None:
        raise RuntimeError(
            "Preprocess needs both VAE and text_encoder in --model_paths / --model_id_with_origin_paths."
        )
    if pipe.dit is not None and rank == 0:
        warnings.warn("DiT was loaded but is not needed for preprocess; consider trimming model_paths to save VRAM.")

    video_operator = PairedUnifiedDataset.default_video_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels, height=args.height, width=args.width,
        height_division_factor=16, width_division_factor=16,
        num_frames=args.num_frames, time_division_factor=4, time_division_remainder=1,
    )
    camera_operator = ToAbsolutePath(args.dataset_base_path) >> LoadCameraPoses(
        target_resolution=(args.height, args.width)
    )

    # Iterate raw rows (no pairing during preprocess; pairing happens at load time).
    from diffsynth.core.data.unified_dataset import UnifiedDataset
    raw_dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=1,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=video_operator,
        special_operator_map={"camera_poses": camera_operator},
    )

    # Shard by rank.
    indices = list(range(rank, len(raw_dataset), world_size))
    verified_first_frame = False
    written = 0
    errors: list[tuple[int, str]] = []
    iterator = tqdm(indices, desc=f"[rank {rank}]", position=rank) if rank == 0 else indices

    for idx in iterator:
        raw_row = raw_dataset.data[idx]
        video_rel = raw_row["video"]
        out_path = _sample_output_path(video_rel, args.dataset_base_path, args.output_path)
        if args.skip_existing and os.path.exists(out_path):
            continue
        try:
            data = raw_dataset[idx]
            data["_video_path"] = video_rel
            data["_camera_poses_path"] = raw_row.get("camera_poses", "")
            # Only skip storing first_frame_latents once we've verified equality
            # on this rank; before that we cache them explicitly to be safe.
            row, ff_ok = _record_from_sample(
                pipe, data, args,
                force_store_first_frame=not verified_first_frame,
            )
            if ff_ok:
                verified_first_frame = True
            write_parquet_atomic(row, driverom_sample_schema, out_path)
            written += 1
        except Exception as exc:
            errors.append((idx, repr(exc)))
            if len(errors) <= 5:
                print(f"[rank {rank}] sample {idx} ({video_rel}) failed: {exc!r}", file=sys.stderr)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    print(f"[rank {rank}] wrote {written} parquet files, {len(errors)} errors")
    if dist.is_initialized():
        dist.barrier()

    # Rank 0 writes the sample_index.jsonl consumed by ParquetPairedUnifiedDataset.
    if rank == 0:
        import json
        index_path = os.path.join(args.output_path, "sample_index.jsonl")
        found = missing = 0
        with open(index_path, "w") as f:
            for row in raw_dataset.data:
                video_rel = row["video"]
                parquet_path = _sample_output_path(video_rel, args.dataset_base_path, args.output_path)
                if not os.path.exists(parquet_path):
                    missing += 1
                    continue
                f.write(json.dumps({"video": video_rel, "parquet": parquet_path}) + "\n")
                found += 1
        print(f"[rank 0] wrote sample_index.jsonl: {found} entries ({missing} missing).")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

