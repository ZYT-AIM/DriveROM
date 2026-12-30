"""PyArrow schema for the DriveROM per-sample preprocessed cache.

Each parquet file holds one raw sample (video + camera_poses + prompt), with
encoder outputs stored at their native precision (bf16 for VAE latents and
text embeddings, fp32 for camera poses which need `torch.inverse`).

Load-time pairing is done by `ParquetPairedUnifiedDataset` in
`diffsynth.core.data.unified_dataset`, which reads two of these files (target
and a random same-scene context) and combines them into the training tuple.

`first_frame_latents_*` fields are OPTIONAL.
"""

import pyarrow as pa

driverom_sample_schema = pa.schema([
    # ---- Provenance / pairing keys ----
    pa.field("video_path", pa.string()),
    pa.field("camera_poses_path", pa.string()),
    pa.field("prompt", pa.string()),

    # ---- VAE latents (bf16, [1, C_z, T_lat, H_lat, W_lat]) ----
    pa.field("input_latents_bytes", pa.binary()),
    pa.field("input_latents_shape", pa.list_(pa.int64())),
    pa.field("input_latents_dtype", pa.string()),

    # ---- Optional first-frame VAE latent (null when equivalent to
    # input_latents[:, :, 0:1]; see module docstring) ----
    pa.field("first_frame_latents_bytes", pa.binary(), nullable=True),
    pa.field("first_frame_latents_shape", pa.list_(pa.int64()), nullable=True),
    pa.field("first_frame_latents_dtype", pa.string(), nullable=True),

    # ---- Text encoder output (bf16, [1, seq_len, dim]) trimmed to real seq_len ----
    pa.field("text_embedding_bytes", pa.binary()),
    pa.field("text_embedding_shape", pa.list_(pa.int64())),
    pa.field("text_embedding_dtype", pa.string()),

    # ---- Raw camera poses (fp32, [F, 4, 4] and [F, 4] or [4]) ----
    pa.field("c2ws_bytes", pa.binary()),
    pa.field("c2ws_shape", pa.list_(pa.int64())),
    pa.field("c2ws_dtype", pa.string()),
    pa.field("intrinsics_bytes", pa.binary()),
    pa.field("intrinsics_shape", pa.list_(pa.int64())),
    pa.field("intrinsics_dtype", pa.string()),

    # ---- Metadata ----
    pa.field("height", pa.int64()),
    pa.field("width", pa.int64()),
    pa.field("num_frames", pa.int64()),
])
