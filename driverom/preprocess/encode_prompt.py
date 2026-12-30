"""Encode prompts with the Wan T5 encoder.

With only ``--output``, write ``anchor.pt`` and ``negative.pt`` there.
With ``--prompt`` and ``--output``, write that prompt to the given file.

    python -m driverom.preprocess.encode_prompt \
        --model_paths '["/path/to/models_t5_umt5-xxl-enc-bf16.pth"]' \
        --tokenizer_path /path/to/google/umt5-xxl/ \
        --output /path/to/embeddings/
"""

import argparse
import os

import torch

from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.utils.prompt_utils import ANCHOR_PROMPT, NEGATIVE_PROMPT
from driverom.preprocess.preprocess import _encode_text, _parse_model_configs


def _load_pipe(model_paths: str, tokenizer_path: str | None) -> WanVideoPipeline:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_cfg = (
        ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
        if tokenizer_path is None else ModelConfig(path=tokenizer_path)
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=_parse_model_configs(model_paths, None),
        tokenizer_config=tok_cfg,
    )
    if pipe.text_encoder is None:
        raise RuntimeError("--model_paths must include the T5 text-encoder checkpoint.")
    return pipe


def _write(pipe: WanVideoPipeline, prompt: str, path: str) -> None:
    emb = _encode_text(pipe, prompt).cpu().contiguous()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"prompt": prompt, "text_embedding": emb}, path)
    print(f"Saved {tuple(emb.shape)} ({emb.dtype}) to {path}")
    print(f"Prompt: {prompt!r}")


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute T5 prompt embeddings.")
    p.add_argument("--model_paths", type=str, required=True,
                   help="JSON list containing the T5 text-encoder checkpoint path.")
    p.add_argument("--tokenizer_path", type=str, default=None)
    p.add_argument("--prompt", type=str, default=None,
                   help="Prompt text. Omit to write anchor.pt and negative.pt under --output.")
    p.add_argument("--output", type=str, required=True,
                   help="Directory for the default pair, or a .pt path when --prompt is set.")
    args = p.parse_args()

    pipe = _load_pipe(args.model_paths, args.tokenizer_path)
    if args.prompt is None:
        os.makedirs(args.output, exist_ok=True)
        _write(pipe, ANCHOR_PROMPT, os.path.join(args.output, "anchor.pt"))
        _write(pipe, NEGATIVE_PROMPT, os.path.join(args.output, "negative.pt"))
    else:
        _write(pipe, args.prompt, args.output)


if __name__ == "__main__":
    main()
