"""Anchor prompt shared across DriveROM training and data tooling.

All training prompts are anchor-prefixed:

    "<ANCHOR> {scene attributes}"

Suffix dropout: during training, a fraction of samples keep only the anchor
sentence so that anchor-only prompts (the recommended inference default) stay
fully in-distribution and the model does not over-rely on caption suffixes.
"""

ANCHOR_PROMPT = (
    "This is the video captured by the front-facing camera in the self-driving scenario."
)

NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def drop_prompt_suffix(prompt):
    """Return the anchor-only version of an anchor-prefixed prompt."""
    if prompt and prompt.startswith(ANCHOR_PROMPT):
        return ANCHOR_PROMPT
    return prompt
