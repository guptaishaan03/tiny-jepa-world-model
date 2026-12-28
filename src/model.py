"""JEPA-style model: encoder + predictor, prediction in embedding space only.

  frame --[Encoder: small CNN]--> embedding (a 64-d summary of the frame)
  embedding_t --[Predictor: MLP]--> predicted embedding_{t+1}

The loss is the distance between the predicted embedding and the encoder's
embedding of the actual next frame. No pixel is ever predicted or
reconstructed by this model -- that is the whole JEPA point.

v2 (context=2): the predictor's input is the concatenation of the last TWO
embeddings, [z_{t-1}, z_t], instead of z_t alone. A single frame shows where
the ball *is* but not where it is *going*: velocity is the difference
between two consecutive positions, so with one frame of context a mid-air
reversal is in principle unpredictable (v1 measured reversal detection of
only 0.19-0.22). Two embeddings make velocity observable to the predictor
while keeping the per-frame encoder -- and everything else -- identical.
`context=1` reproduces v1 exactly.

Collapse guard: if the encoder mapped every frame to the same embedding, the
prediction loss would be a perfect 0 and the model would have learned
nothing. Two standard guards are used:

  * stop-gradient on the target embedding (the predictor chases a fixed
    target each step, it cannot drag the target toward itself), and
  * a VICReg-style variance hinge: each embedding dimension must keep a
    standard deviation of at least 1 across the batch, so a constant
    embedding is actively penalised.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EMB_DIM = 64


class Encoder(nn.Module):
    def __init__(self, emb_dim: int = EMB_DIM):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),   # 32 -> 16
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),  # 16 -> 8
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),  # 8 -> 4
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.GELU(),
            nn.Linear(128, emb_dim),
            # LayerNorm pins each embedding's scale. Without it the
            # variance hinge below pushes embedding magnitudes ever
            # larger and the MSE prediction loss chases a growing target
            # (observed in an early run: pred_loss 0.007 -> 22.1).
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x))


class Predictor(nn.Module):
    def __init__(self, emb_dim: int = EMB_DIM, context: int = 1):
        super().__init__()
        self.context = context
        self.net = nn.Sequential(
            nn.Linear(emb_dim * context, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, emb_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (..., emb_dim * context) -- concatenated context embeddings."""
        return self.net(z)


def context_windows(z: torch.Tensor, context: int) -> torch.Tensor:
    """Build predictor inputs from an embedding sequence.

    z: (B, T, D) -> (B, T - context, context * D), where row j is the
    concatenation [z_j, ..., z_{j+context-1}] used to predict
    z_{j+context}. For context=1 this is just z[:, :-1].
    """
    t = z.shape[1]
    if context < 1 or context >= t:
        raise ValueError(f"context must be in [1, {t - 1}], got {context}")
    parts = [z[:, o:o + t - context] for o in range(context)]
    return torch.cat(parts, dim=-1)


class JEPA(nn.Module):
    def __init__(self, emb_dim: int = EMB_DIM, context: int = 1):
        super().__init__()
        self.context = context
        self.encoder = Encoder(emb_dim)
        self.predictor = Predictor(emb_dim, context=context)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, z: torch.Tensor) -> torch.Tensor:
        """z: (..., emb_dim * context) concatenated context embeddings."""
        return self.predictor(z)

    def surprise_per_transition(self, frames: torch.Tensor) -> torch.Tensor:
        """Embedding prediction error for each predicted frame: (B, T-context).

        Transition j is the prediction of frame j+context from the
        `context` frames before it. For context=1 this is (B, T-1),
        exactly as in v1.
        """
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        with torch.no_grad():
            z = self.encode(flat).reshape(b, t, -1)
            ctx = context_windows(z, self.context)
            pred = self.predict_next(ctx.reshape(-1, ctx.shape[-1]))
            pred = pred.reshape(b, t - self.context, -1)
            err = ((pred - z[:, self.context:]) ** 2).mean(dim=-1)
        return err

    def surprise(self, frames: torch.Tensor) -> torch.Tensor:
        """Mean embedding prediction error per sequence: (B,).

        Higher = more surprising. This is the primary scorer.
        """
        return self.surprise_per_transition(frames).mean(dim=-1)

    def surprise_max(self, frames: torch.Tensor) -> torch.Tensor:
        """Worst single-transition error per sequence: (B,).

        Secondary scorer: a one-frame event (a teleport, a reversal) is
        diluted 15-to-1 by the mean, so the max asks 'was there any one
        moment the model could not explain?'
        """
        return self.surprise_per_transition(frames).max(dim=-1).values


def jepa_loss(model: JEPA, frames: torch.Tensor, var_weight: float = 1.0):
    """Prediction loss in embedding space + VICReg variance hinge.

    frames: (B, T, C, H, W) -- all consecutive pairs are used.
    """
    b, t = frames.shape[0], frames.shape[1]
    flat = frames.reshape(b * t, *frames.shape[2:])
    z = model.encode(flat).reshape(b, t, -1)
    ctx = context_windows(z, model.context)
    pred = model.predict_next(ctx.reshape(-1, ctx.shape[-1]))
    pred = pred.reshape(b, t - model.context, -1)
    target = z[:, model.context:].detach()  # stop-gradient target
    pred_loss = F.mse_loss(pred, target)

    # Variance hinge on all embeddings in the batch (flattened over B*T):
    # penalise any dimension whose std across samples drops below 1.
    zflat = z.reshape(-1, z.shape[-1])
    std = zflat.std(dim=0)
    var_loss = F.relu(1.0 - std).mean()
    return pred_loss + var_weight * var_loss, pred_loss, var_loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Pixel baseline: the simplest possible pixel predictor -- "the next frame
# looks like this frame" (copy-last-frame). Its surprise is the pixel MSE
# between consecutive frames. It has no learned physics at all; any model
# that claims to understand the world should beat it where understanding,
# not just motion size, is what matters.
# ---------------------------------------------------------------------------

def pixel_surprise(frames: torch.Tensor) -> torch.Tensor:
    """frames: (B, T, C, H, W) -> (B,) mean consecutive-frame pixel MSE."""
    diff = frames[:, 1:] - frames[:, :-1]
    return (diff ** 2).mean(dim=(1, 2, 3, 4))
