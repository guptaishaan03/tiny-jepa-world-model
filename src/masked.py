"""v7: masked prediction -- the real V-JEPA training task, at toy scale.

Every model so far (v1-v6) learned by predicting the NEXT frame's
embedding. Real V-JEPA / V-JEPA 2 pre-training (REPORT S14.1) works
differently: hide chunks of the video and learn to predict the hidden
parts' embeddings from the visible context -- in meaning-space, never
pixels. v7 changes ONLY the training task; the world, the CNN encoder
architecture and the 64-d embedding are v2/v6's, unchanged.

Design (pre-registered in REPORT S16.1 before any training):

  * Per 16-frame training clip, ONE contiguous block of frames is
    hidden: block length ~ Uniform{3..6}, start uniform over valid
    positions, resampled every time a clip is seen.
  * The sequence model sees, at each position t, either the frame's
    true embedding z_t (visible) or a learned MASK TOKEN (hidden),
    plus a learned positional embedding at every position. It is a
    small Transformer encoder (2 layers, d_model=64, 4 heads,
    feedforward 128, no dropout) -- the real V-JEPA predictor is a
    transformer; this is its toy-scale analogue.
  * Loss = MSE between the predicted embeddings at the hidden
    positions and the encoder's actual embeddings of those frames
    (stop-gradient targets), plus the same VICReg variance hinge
    v1-v6 use. No pixel is ever predicted.
  * NO EMA target encoder (real V-JEPA uses one). Declared deviation:
    the targets are this model's own encoder outputs under
    stop-gradient, guarded by the variance hinge -- the exact
    anti-collapse pair v1-v6 trained with, without collapse. An EMA
    target would be a second changed variable and would confound the
    frozen-note exam (S16): the question is what the TASK does to the
    note, so the encoder machinery stays v2's.

Exams (both pre-registered, REPORT S16.1):

  (a) Masked-surprise detection. For each eval clip and each frame
      position t, hide frame t ALONE, predict its embedding from the
      other 15, error at t = surprise. Clip scores are the mean / max
      over t, exactly as prior exams aggregate per-transition errors.
      Reported on the original test split (base 3000) and the S15
      big test (base 23000, thresholds from the enlarged validation,
      base 22000).
  (b) Frozen-note exam (headline). Freeze the v7 encoder; train a
      FRESH standard context-2 one-step predictor (the v2 predictor
      recipe: same architecture, Adam 2e-3, 30 epochs, batch 64,
      seed 0, on the standard base-1000 training clips) on the frozen
      embeddings; run the standard one-step exam (S8) + the v3
      rollout protocols. The identical exam is run on the frozen v2
      encoder as the control. This isolates the question "whose
      training task writes the better note?" from "whose predictor
      is better?" -- the reader is the same for both notes.

Pre-registered bars (S15.5 discipline: stable quantities only):
  (i)  masked-surprise AUC (mean scorer, big test) >= 0.975;
  (ii) frozen-note: v7-note one-step AUC (mean scorer, big test)
       >= 0.975 AND v7-note rollout drift at h=8 (big test)
       <= 0.65.
Per-type detection rates and X-ray probes are reporting-only.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import EMB_DIM, Encoder, Predictor, context_windows

SEQ_LEN = 16
MASK_MIN_LEN = 3
MASK_MAX_LEN = 6


def sample_block_masks(batch: int, seq_len: int = SEQ_LEN,
                       min_len: int = MASK_MIN_LEN,
                       max_len: int = MASK_MAX_LEN,
                       generator: torch.Generator | None = None
                       ) -> torch.Tensor:
    """One contiguous hidden block per clip: bool (B, T), True = hidden.

    Block length ~ Uniform{min_len..max_len} (inclusive), start
    uniform over the positions where a block of that length fits.
    """
    lengths = torch.randint(min_len, max_len + 1, (batch,),
                            generator=generator)
    max_start = seq_len - lengths  # inclusive upper bound per row
    u = torch.rand(batch, generator=generator)
    starts = (u * (max_start + 1).float()).long()
    pos = torch.arange(seq_len).unsqueeze(0)
    return (pos >= starts.unsqueeze(1)) & (pos < (starts + lengths)
                                              .unsqueeze(1))


class MaskedJEPA(nn.Module):
    """Encoder (v2's CNN, unchanged) + transformer masked predictor."""

    def __init__(self, emb_dim: int = EMB_DIM, seq_len: int = SEQ_LEN,
                 nhead: int = 4, num_layers: int = 2,
                 dim_feedforward: int = 128):
        super().__init__()
        self.emb_dim = emb_dim
        self.seq_len = seq_len
        self.encoder = Encoder(emb_dim)
        self.mask_token = nn.Parameter(torch.zeros(emb_dim))
        self.pos_embedding = nn.Embedding(seq_len, emb_dim)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=0.0,
            activation="gelu", batch_first=True)
        self.sequence = nn.TransformerEncoder(layer,
                                              num_layers=num_layers)

    # -- encoding ------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, T, C, H, W) -> embeddings (B, T, D), no grad."""
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        with torch.no_grad():
            return self.encode(flat).reshape(b, t, -1)

    # -- masked prediction ----------------------------------------------
    def masked_inputs(self, z: torch.Tensor,
                      mask: torch.Tensor) -> torch.Tensor:
        """Sequence-model inputs: (B, T, D).

        Visible position t gets z_t + pos_t; hidden position t gets
        mask_token + pos_t. The hidden frames' embeddings NEVER enter
        the input -- that is the no-leak property the tests pin.
        """
        pos = self.pos_embedding.weight[:z.shape[1]]          # (T, D)
        visible = z + pos
        hidden = self.mask_token + pos
        return torch.where(mask.unsqueeze(-1), hidden, visible)

    def predict_masked(self, z: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
        """Predicted embeddings at every position: (B, T, D)."""
        return self.sequence(self.masked_inputs(z, mask))

    # -- exam (a): single-frame masked surprise --------------------------
    def masked_surprise_per_frame(self, frames: torch.Tensor,
                                  batch: int = 64) -> torch.Tensor:
        """Error at each position when that position ALONE is hidden.

        Returns (B, T): entry [b, t] is the embedding MSE of the
        prediction for frame t made from the other T-1 frames'
        embeddings, with frame t's own embedding never an input.
        """
        outs = []
        with torch.no_grad():
            for i in range(0, frames.shape[0], batch):
                chunk = frames[i:i + batch]
                b, t = chunk.shape[0], chunk.shape[1]
                z = self.encode_sequence(chunk)               # (B, T, D)
                # One masked variant per target position.
                z_rep = z.repeat_interleave(t, dim=0)         # (B*T, T, D)
                mask = torch.zeros(b * t, t, dtype=torch.bool,
                                   device=z.device)
                mask[torch.arange(b * t), torch.arange(t).repeat(b)] = True
                pred = self.predict_masked(z_rep, mask)       # (B*T, T, D)
                tgt = torch.arange(t).repeat(b)
                rows = torch.arange(b * t)
                err = ((pred[rows, tgt] - z_rep[rows, tgt]) ** 2).mean(-1)
                outs.append(err.reshape(b, t))
        return torch.cat(outs)

    def surprise(self, frames: torch.Tensor) -> torch.Tensor:
        """Mean single-frame masked surprise per clip: (B,)."""
        return self.masked_surprise_per_frame(frames).mean(dim=-1)

    def surprise_max(self, frames: torch.Tensor) -> torch.Tensor:
        """Worst single-frame masked surprise per clip: (B,)."""
        return self.masked_surprise_per_frame(frames).max(dim=-1).values


def masked_jepa_loss(model: MaskedJEPA, frames: torch.Tensor,
                     generator: torch.Generator | None = None,
                     var_weight: float = 1.0):
    """Masked-prediction loss + VICReg variance hinge.

    Returns (total, pred_loss, var_loss). Targets are the encoder's
    embeddings of the hidden frames, stop-gradient -- the predictor
    chases a fixed target each step, exactly as in jepa_loss; the
    variance hinge on all embeddings is the second anti-collapse
    guard, unchanged from v1-v6.
    """
    b, t = frames.shape[0], frames.shape[1]
    flat = frames.reshape(b * t, *frames.shape[2:])
    z = model.encode(flat).reshape(b, t, -1)
    mask = sample_block_masks(b, t, generator=generator)
    pred = model.predict_masked(z, mask)
    target = z.detach()
    pred_loss = F.mse_loss(pred[mask], target[mask])
    zflat = z.reshape(-1, z.shape[-1])
    var_loss = F.relu(1.0 - zflat.std(dim=0)).mean()
    return pred_loss + var_weight * var_loss, pred_loss, var_loss


# ---------------------------------------------------------------------------
# Exam (b): the frozen-note reader. A fresh v2-recipe context-2 predictor
# trained on a FROZEN encoder's embeddings, wrapped in the JEPA-shaped
# interface the S8/S9 evaluation code uses (encode_sequence /
# predict_next / surprise / surprise_max / rollout / rollout_errors).
# ---------------------------------------------------------------------------

class FrozenNote:
    """Frozen encoder + separately trained context-2 predictor."""

    def __init__(self, encoder: nn.Module, predictor: Predictor):
        self.encoder = encoder
        self.predictor = predictor
        self.context = predictor.context

    def encode_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        with torch.no_grad():
            return self.encoder(flat).reshape(b, t, -1)

    def predict_next(self, ctx: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.predictor(ctx)

    def surprise_per_transition(self, frames: torch.Tensor) -> torch.Tensor:
        z = self.encode_sequence(frames)
        b, t = z.shape[0], z.shape[1]
        with torch.no_grad():
            ctx = context_windows(z, self.context)
            pred = self.predict_next(
                ctx.reshape(-1, ctx.shape[-1])).reshape(b, t - self.context,
                                                        -1)
            err = ((pred - z[:, self.context:]) ** 2).mean(dim=-1)
        return err

    def surprise(self, frames: torch.Tensor) -> torch.Tensor:
        return self.surprise_per_transition(frames).mean(dim=-1)

    def surprise_max(self, frames: torch.Tensor) -> torch.Tensor:
        return self.surprise_per_transition(frames).max(dim=-1).values

    def rollout(self, z: torch.Tensor, max_horizon: int,
                start_indices: list[int] | None = None) -> torch.Tensor:
        from .model import rollout_predictions
        return rollout_predictions(self.predict_next, self.context, z,
                                   max_horizon, start_indices)

    def rollout_errors(self, z: torch.Tensor, max_horizon: int,
                       start_indices: list[int] | None = None):
        from .model import rollout_errors_generic
        return rollout_errors_generic(self.predict_next, self.context, z,
                                      max_horizon, start_indices)


def train_fresh_predictor(encoder: nn.Module, frames: torch.Tensor,
                          epochs: int = 30, seed: int = 0,
                          batch_size: int = 64, lr: float = 2e-3,
                          emb_dim: int = EMB_DIM) -> tuple[Predictor, dict]:
    """Train a fresh context-2 Predictor on a frozen encoder's notes.

    The v2 predictor recipe, verbatim where it applies: Predictor
    architecture, Adam lr 2e-3, 30 epochs, batch 64, MSE against the
    (frozen, hence already fixed) next embeddings. No variance hinge:
    the embeddings cannot move, so the hinge would be a constant.
    The encoder is never given gradient and its parameters are never
    handed to the optimiser.
    """
    torch.manual_seed(seed)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    predictor = Predictor(emb_dim, context=2)
    with torch.no_grad():
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        z = encoder(flat).reshape(b, t, -1)
    ctx = context_windows(z, 2)
    x = ctx.reshape(-1, ctx.shape[-1])
    y = z[:, 2:].reshape(-1, emb_dim)
    opt = torch.optim.Adam(predictor.parameters(), lr=lr)
    n = x.shape[0]
    history = []
    for epoch in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = F.mse_loss(predictor(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
        history.append({"epoch": epoch + 1, "pred_loss": tot / n})
    predictor.eval()
    info = {"epochs": epochs, "seed": seed, "lr": lr,
            "batch_size": batch_size, "n_pairs": int(n),
            "first_pred_loss": history[0]["pred_loss"],
            "final_pred_loss": history[-1]["pred_loss"],
            "history": history}
    return predictor, info
