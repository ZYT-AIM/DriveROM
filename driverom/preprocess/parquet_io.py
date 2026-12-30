"""Parquet I/O helpers for the DriveROM per-sample cache."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch


_TORCH_DTYPE_TO_STR = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
    torch.int64: "int64",
    torch.int32: "int32",
}
_STR_TO_TORCH_DTYPE = {v: k for k, v in _TORCH_DTYPE_TO_STR.items()}


def records_to_table(records: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    """Build a PyArrow table from record dicts, casting to the given schema."""
    if not records:
        return pa.table({}, schema=schema)
    return pa.Table.from_pylist(records, schema=schema)


def tensor_to_record_fields(tensor: torch.Tensor, name_prefix: str) -> dict[str, Any]:
    """Serialize a tensor into three schema fields: {name}_bytes / _shape / _dtype."""
    tensor = tensor.contiguous().cpu()
    dtype_str = _TORCH_DTYPE_TO_STR.get(tensor.dtype)
    if dtype_str is None:
        raise ValueError(f"Unsupported tensor dtype for parquet cache: {tensor.dtype}")
    if tensor.dtype is torch.bfloat16:
        buf = tensor.view(torch.uint8).numpy().tobytes()
    else:
        buf = tensor.numpy().tobytes()
    return {
        f"{name_prefix}_bytes": buf,
        f"{name_prefix}_shape": list(tensor.shape),
        f"{name_prefix}_dtype": dtype_str,
    }


def record_fields_to_tensor(row: dict[str, Any], name_prefix: str) -> torch.Tensor | None:
    """Inverse of `tensor_to_record_fields`. Returns None if the field is null."""
    raw = row.get(f"{name_prefix}_bytes")
    if raw is None:
        return None
    shape = list(row[f"{name_prefix}_shape"])
    dtype_str = row[f"{name_prefix}_dtype"]
    dtype = _STR_TO_TORCH_DTYPE.get(dtype_str)
    if dtype is None:
        raise ValueError(f"Unknown dtype string in cache: {dtype_str!r}")
    if dtype is torch.bfloat16:
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.bfloat16).reshape(shape).clone()
    np_dtype = np.dtype(dtype_str)
    arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
    return torch.from_numpy(arr)


def write_parquet_atomic(record: dict[str, Any], schema: pa.Schema, out_path: str) -> None:
    """Write one row as an atomic tmp→rename to `out_path`."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    table = records_to_table([record], schema)
    tmp = out_path + ".tmp"
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out_path)


def read_parquet_sample(parquet_path: str) -> dict[str, Any]:
    """Read a single-row parquet cache file and reconstruct tensors.

    Returns a dict with `input_latents`, `text_embedding`, `c2ws`, `intrinsics`,
    optional `first_frame_latents`, plus the raw metadata / string fields.
    """
    rows = pq.read_table(parquet_path).to_pylist()
    if not rows:
        raise ValueError(f"Empty parquet: {parquet_path}")
    row = rows[0]
    out: dict[str, Any] = {
        "video_path": row["video_path"],
        "camera_poses_path": row["camera_poses_path"],
        "prompt": row["prompt"],
        "height": int(row["height"]),
        "width": int(row["width"]),
        "num_frames": int(row["num_frames"]),
        "input_latents": record_fields_to_tensor(row, "input_latents"),
        "text_embedding": record_fields_to_tensor(row, "text_embedding"),
        "c2ws": record_fields_to_tensor(row, "c2ws"),
        "intrinsics": record_fields_to_tensor(row, "intrinsics"),
        "first_frame_latents": record_fields_to_tensor(row, "first_frame_latents"),
    }
    return out
