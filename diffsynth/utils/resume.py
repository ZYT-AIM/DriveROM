"""Weights-only resume for FSDP stage3.

Optimizer, scheduler, sampler position and RNG are NOT restored — same
contract as stage1/2 ``load_weights_only``. The training loop must start at
``spec.step + 1`` and keep writing ``step-{N}`` with the cumulative N so
older checkpoints are not overwritten.

Resolution order:
  1. ``--resume_from_checkpoint`` (a ``*.safetensors`` file or a directory)
  2. ``--resume``: latest ``step-N.safetensors`` under ``--output_path``
     (falls back to ``ema_step-*`` / ``critic_step-*`` if no student file)
  3. legacy per-role flags (``--resume_generator`` / ``--resume_ema`` /
     ``--resume_critic``): parse the step from the primary file
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

# Longest prefix first so ``ema_step-`` is not parsed as ``step-``.
_PREFIXES = ("critic_step-", "ema_step-", "step-")


def parse_ckpt_step(path: str) -> int:
    """Trailing integer in ``{prefix}{N}.safetensors``. ``-1`` if unknown."""
    base = os.path.basename(path.rstrip("/"))
    if base.endswith(".safetensors"):
        stem = base[: -len(".safetensors")]
    else:
        stem = base
    for prefix in _PREFIXES:
        if stem.startswith(prefix):
            rest = stem[len(prefix):]
            try:
                return int(rest)
            except ValueError:
                return -1
    return -1


def add_fsdp_resume_args(parser):
    parser.add_argument(
        "--resume", default=False, action="store_true",
        help="Auto-resume from the latest step-N.safetensors under --output_path. "
             "Falls back to ema_step-* / critic_step-* if no student file exists.",
    )
    parser.add_argument(
        "--resume_from_checkpoint", type=str, default=None,
        help="Explicit checkpoint to resume from: a step-N / ema_step-N / "
             "critic_step-N safetensors file, or a directory containing them. "
             "Overrides --resume auto-discovery.",
    )


@dataclass
class ResumeSpec:
    """``step`` is the last completed step; the loop should start at step+1."""
    step: int = 0
    paths: dict = field(default_factory=dict)
    source: str = "fresh"


def _glob_role(directory, prefix):
    files = [
        f for f in glob.glob(os.path.join(directory, f"{prefix}*.safetensors"))
        if os.path.isfile(f)
    ]
    if not files:
        return None
    return max(files, key=parse_ckpt_step)


def _latest_anchor(directory):
    """Prefer the newest student ``step-N``; else newest ema / critic file."""
    for prefix in ("step-", "ema_step-", "critic_step-"):
        found = _glob_role(directory, prefix)
        if found is not None:
            return found
    return None


def _sibling(directory, prefix, step):
    path = os.path.join(directory, f"{prefix}{step}.safetensors")
    return path if os.path.isfile(path) else None


def _fill_roles(directory, step, roles):
    """roles: name -> filename prefix. Missing files stay absent."""
    paths = {}
    for name, prefix in roles.items():
        found = _sibling(directory, prefix, step)
        if found is not None:
            paths[name] = found
    return paths


def _log(rank, msg):
    if rank == 0:
        print(msg, flush=True)


def resolve_fsdp_resume(args, roles, overrides=None, rank=0) -> ResumeSpec:
    """Pick the weights-only resume point.

    ``roles`` maps a role name to its save prefix, e.g.
    ``{"student": "step-", "ema": "ema_step-"}``.
    ``overrides`` maps a role name to an explicit path (legacy flags); those
    replace the auto-resolved file for that role but do not change ``step``.
    """
    overrides = {k: v for k, v in (overrides or {}).items() if v}

    anchor = None
    explicit = getattr(args, "resume_from_checkpoint", None)
    if explicit:
        if not os.path.exists(explicit):
            _log(rank, f"[Resume] --resume_from_checkpoint not found: {explicit}; starting fresh.")
            return ResumeSpec()
        if os.path.isdir(explicit):
            anchor = _latest_anchor(explicit)
            if anchor is None:
                _log(rank, f"[Resume] No checkpoint found under {explicit}; starting fresh.")
                return ResumeSpec()
            source = f"resume_from_checkpoint-dir:{explicit}"
        else:
            anchor = explicit
            source = f"resume_from_checkpoint:{explicit}"
    elif getattr(args, "resume", False):
        output_path = getattr(args, "output_path", None)
        if not output_path or not os.path.isdir(output_path):
            _log(rank, f"[Resume] --resume set but output_path {output_path!r} is empty; starting fresh.")
            return ResumeSpec()
        anchor = _latest_anchor(output_path)
        if anchor is None:
            _log(rank, f"[Resume] No checkpoint found under {output_path}; starting fresh from step 0.")
            return ResumeSpec()
        source = f"resume-latest:{anchor}"
    elif overrides:
        # Legacy: parse the step from the primary (first role) override, else any.
        primary = next(iter(roles))
        anchor = overrides.get(primary) or next(iter(overrides.values()))
        source = f"resume-legacy:{anchor}"
    else:
        return ResumeSpec()

    step = parse_ckpt_step(anchor)
    if step < 0:
        _log(rank, f"[Resume] Could not parse step from {anchor}; starting fresh.")
        return ResumeSpec()

    directory = os.path.dirname(os.path.abspath(anchor)) or "."
    paths = _fill_roles(directory, step, roles)

    # If the user pointed at an EMA/critic file and the student sibling is
    # missing, fall back to that file for the primary (trainable) role.
    primary = next(iter(roles))
    if primary not in paths:
        paths[primary] = os.path.abspath(anchor)
        _log(rank, f"[Resume] No {roles[primary]}{step}.safetensors; "
             f"loading {primary} from {paths[primary]}.")

    for name, path in overrides.items():
        if name not in roles:
            continue
        paths[name] = path
        parsed = parse_ckpt_step(path)
        if parsed >= 0 and parsed != step:
            _log(rank, f"[Resume] WARNING --resume_{name} is step {parsed} but "
                 f"resume step is {step}; keeping loop at {step}.")

    _log(rank, f"[Resume] Weights-only resume from step {step} ({source}). "
         f"Optimizer momentum NOT restored — expect a small transient loss bump. "
         f"Files: {paths}")
    return ResumeSpec(step=step, paths=paths, source=source)
