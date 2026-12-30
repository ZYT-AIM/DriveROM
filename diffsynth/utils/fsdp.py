"""FSDP utilities for DriveROM stage3 (DMD) training."""

from __future__ import annotations

import os
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy,
)


def launch_distributed_job(backend: str = "nccl"):
    """torchrun entry: init process group from env and pin the local device."""
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])
    init_method = f"tcp://[{host}]:{port}" if ":" in host else f"tcp://{host}:{port}"
    dist.init_process_group(
        rank=rank, world_size=world_size, backend=backend,
        init_method=init_method, timeout=timedelta(minutes=30),
    )
    torch.cuda.set_device(local_rank)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def fsdp_wrap(
    module,
    sharding_strategy: str = "full",
    mixed_precision: bool = True,
    wrap_strategy: str = "size",
    min_num_params: int = int(5e7),
    transformer_module=None,
    cpu_offload: bool = False,
):
    """Wrap a module with FSDP (Self-Forcing recipe).

    Mixed precision keeps fp32 master params with bf16 compute and fp32
    gradient reduction. ``cast_forward_inputs=False``: callers pass bf16
    tensors themselves.
    """
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False,
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module,
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params,
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    return FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False,  # every rank loads the checkpoint itself
    )


def fsdp_state_dict(model) -> dict:
    """Gather the full state dict on rank0 (CPU)."""
    policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, policy):
        return model.state_dict()


def fsdp_load_state_dict(model, state_dict):
    """Load a full (unsharded) state dict into an FSDP module on every rank."""
    policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, policy):
        return model.load_state_dict(state_dict, strict=False)


def _clean_param_name(name: str) -> str:
    """Nested FSDP units insert ``_fsdp_wrapped_module`` into parameter names;
    strip it so shadow keys match the plain (unwrapped) module."""
    return name.replace("_fsdp_wrapped_module.", "")


class ShardedEMA:
    """GPU fp32 EMA over FSDP sharded parameter views (``use_orig_params=True``).

    The shadow lives on GPU, sharded exactly like the source module, so
    ``update`` and ``copy_to`` are shard-local elementwise ops — no
    summon_full_params all-gather and no CPU round-trip on the training hot
    path (a CPU shadow of a 5B model costs 10-20s of GPU idle per step).

    Requirements: all modules passed in must be wrapped with the SAME FSDP
    auto-wrap policy and world size so their shard layouts match (dtype and
    MixedPrecision settings may differ; sharding splits by numel).
    """

    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.99):
        self.decay = decay
        self.shadow = {
            _clean_param_name(n): p.detach().clone().float()
            for n, p in fsdp_module.named_parameters()
        }

    @classmethod
    @torch.no_grad()
    def from_full_state_dict(cls, fsdp_module, state_dict, decay: float = 0.99):
        """Build a shadow from a full EMA checkpoint, then restore ``fsdp_module``.

        Used by stage3 weights-only resume: there is no separate ema_target
        FSDP copy, so the generator is temporarily loaded with the EMA
        weights, the shadow is cloned, and the student shards are copied back.
        """
        stash = {n: p.detach().clone() for n, p in fsdp_module.named_parameters()}
        missing, unexpected = fsdp_load_state_dict(fsdp_module, state_dict)
        if missing:
            raise RuntimeError(
                f"[ShardedEMA] EMA checkpoint left {len(missing)} keys uninitialized "
                f"(e.g. {missing[:3]})."
            )
        if unexpected and int(os.environ.get("RANK", 0)) == 0:
            print(f"  WARNING EMA unexpected keys ignored: {unexpected[:5]}")
        ema = cls(fsdp_module, decay=decay)
        for n, p in fsdp_module.named_parameters():
            p.data.copy_(stash[n])
        return ema

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        for n, p in fsdp_module.named_parameters():
            self.shadow[_clean_param_name(n)].mul_(d).add_(
                p.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, fsdp_module):
        """Write the EMA weights into an identically-wrapped FSDP module shard by shard."""
        for n, p in fsdp_module.named_parameters():
            p.data.copy_(self.shadow[_clean_param_name(n)].to(p.dtype))

    @torch.no_grad()
    def full_state_dict(self, fsdp_module) -> dict:
        """Gather the full EMA state on rank0 (CPU) for checkpointing.

        Uses a swap trick: stash the module's shards, write the shadow in,
        run the standard FSDP full-state gather, restore the shards. Only
        called at save time.
        """
        stash = {}
        for n, p in fsdp_module.named_parameters():
            stash[n] = p.detach().clone()
            p.data.copy_(self.shadow[_clean_param_name(n)].to(p.dtype))
        sd = fsdp_state_dict(fsdp_module)
        for n, p in fsdp_module.named_parameters():
            p.data.copy_(stash[n])
        return sd
