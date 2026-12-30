import torch
import torch.nn as nn


class EgoMotionEmbedder(nn.Module):
    """Per-latent-frame ego-motion embedding.

    Input: [B, F_latent, 12] — 4 consecutive video frames × (forward, lateral,
    yaw), symlog-normalized. Each of the 12 dims is Fourier-encoded with
    frequencies (interleaved sin/cos per frequency, input
    included), projected to `out_dim`, then passed through a zero-initialized
    SiLU+Linear so the embedding is a no-op at initialization.
    """
    def __init__(self, input_dim=12, out_dim=3072, num_freqs=4):
        super().__init__()
        self.freq_bands = [2.0 ** i for i in range(num_freqs)]
        self.emb2token = nn.Linear(input_dim * (1 + 2 * num_freqs), out_dim)
        self.after_proj = nn.Sequential(nn.SiLU(), nn.Linear(out_dim, out_dim))
        nn.init.normal_(self.emb2token.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.emb2token.bias)
        nn.init.zeros_(self.after_proj[1].weight)
        nn.init.zeros_(self.after_proj[1].bias)

    def forward(self, ego_motion):
        feats = [ego_motion]
        for freq in self.freq_bands:
            feats += [torch.sin(ego_motion * freq), torch.cos(ego_motion * freq)]
        feats = torch.cat(feats, dim=-1).to(self.emb2token.weight.dtype)
        return self.after_proj(self.emb2token(feats))
