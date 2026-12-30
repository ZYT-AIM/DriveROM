"""Error recycling buffer for DriveROM AR training.

SVI-style buffer storing prediction-error residuals bucketed by timestep (and
optionally AR block position). Errors are re-injected only into target streams;
context stays clean by construction in the loss.
"""
import random
from typing import Optional

import torch


class ErrorBuffer:
    def __init__(
        self,
        num_buckets: int = 50,
        buffer_size_per_bucket: int = 500,
        num_train_timesteps: int = 1000,
        num_blocks: int = 0,
        modulate_factor: float = 0.3,
        replacement_strategy: str = "random",
    ):
        assert replacement_strategy in ("random", "fifo")
        self.num_buckets = num_buckets
        self.buffer_size = buffer_size_per_bucket
        self.num_train_timesteps = num_train_timesteps
        self.num_blocks = num_blocks
        self.modulate_factor = modulate_factor
        self.replacement_strategy = replacement_strategy
        self._buckets: dict = {}
        self._total_added = 0

    def _bucket_key(self, block_id: int, t_bucket_id: int):
        return (block_id, t_bucket_id) if self.num_blocks > 0 else (t_bucket_id,)

    def _t_to_bucket(self, timestep_value: torch.Tensor) -> torch.Tensor:
        t = timestep_value.long().clamp(0, self.num_train_timesteps - 1)
        return (t * self.num_buckets // self.num_train_timesteps).clamp(
            0, self.num_buckets - 1
        )

    def add(self, error_tensor: torch.Tensor, timestep_value: torch.Tensor, block_id: Optional[int] = None):
        if not torch.isfinite(error_tensor).all():
            return
        t_bucket = int(self._t_to_bucket(timestep_value).item())
        block = int(block_id) if (self.num_blocks > 0 and block_id is not None) else 0
        key = self._bucket_key(block, t_bucket)
        bucket = self._buckets.setdefault(key, [])
        entry = error_tensor.detach().to("cpu", dtype=torch.float32).clone()
        if len(bucket) < self.buffer_size:
            bucket.append(entry)
        elif self.replacement_strategy == "random":
            bucket[random.randrange(self.buffer_size)] = entry
        else:
            bucket.pop(0)
            bucket.append(entry)
        self._total_added += 1

    def sample(self, timestep_value: torch.Tensor, block_id: Optional[int] = None) -> Optional[torch.Tensor]:
        t_bucket = int(self._t_to_bucket(timestep_value).item())
        block = int(block_id) if (self.num_blocks > 0 and block_id is not None) else 0
        bucket = self._buckets.get(self._bucket_key(block, t_bucket))
        if not bucket:
            return None
        return random.choice(bucket)

    def is_empty(self) -> bool:
        return self._total_added == 0

    def stats(self) -> dict:
        filled = sum(1 for b in self._buckets.values() if b)
        entries = sum(len(b) for b in self._buckets.values())
        return {
            "total_added": self._total_added,
            "filled_buckets": filled,
            "total_entries": entries,
        }

    def state_dict(self):
        return {
            "buckets": {k: [t.clone() for t in v] for k, v in self._buckets.items()},
            "total_added": self._total_added,
        }

    def load_state_dict(self, state):
        self._buckets = {k: list(v) for k, v in state["buckets"].items()}
        self._total_added = int(state["total_added"])


def inject_error(
    target: torch.Tensor,
    buffer: ErrorBuffer,
    timestep_per_frame: torch.Tensor,
    protected_frames: int,
    modulate_factor: Optional[float] = None,
) -> torch.Tensor:
    """Add per-frame errors into ``target[:, :, protected:]`` only."""
    if buffer.is_empty():
        return target
    modulate = buffer.modulate_factor if modulate_factor is None else modulate_factor
    out = target.clone()
    F_lat = target.shape[2]
    for f in range(protected_frames, F_lat):
        err = buffer.sample(timestep_per_frame[f], block_id=(f - protected_frames))
        if err is None:
            continue
        err = err.to(device=target.device, dtype=target.dtype).view_as(out[:, :, f])
        out[:, :, f] = out[:, :, f] + modulate * err
    return out
