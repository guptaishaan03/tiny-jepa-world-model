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

v3 (rollout): `JEPA.rollout` / `JEPA.rollout_errors` feed the predictor its
own predictions back as context, recursively, to predict embeddings several
steps ahead with NO access to the true future frames. One-step prediction is
guessing the next second; rollout is imagining a whole chain of seconds
using only your own guesses, so small errors pile up (drift). The
teacher-forced errors returned alongside use the TRUE context at every step,
which separates "the model cannot predict far ahead" from "its own small
one-step errors compound".

v4 (rollout training): v3 measured that the v2 model -- which only ever
practised with the teacher showing it the real next frame every step --
drifts ~44x by 8 rollout steps. `jepa_rollout_loss` therefore trains the
SAME context=2 architecture with an added multi-step loss: during training
the predictor is unrolled on its OWN predicted embeddings for K steps and
penalised at every rolled-out step against the true future embeddings
(stop-gradient targets, exactly as in the one-step loss, so the encoder
cannot drag the targets toward the predictions). The busboy version: v2/v3
practised with the teacher holding the real plate; v4 practises with his
eyes closed for several seconds at a time, learning to stay on track from
his own guesses.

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

    # -- v3: multi-step rollout -------------------------------------------
    # A "start" s is the index of the LAST context frame: the rollout for
    # start s begins from the true embeddings z[:, s-context+1 : s+1] and
    # predicts z[:, s+1], z[:, s+2], ... feeding each prediction back as
    # context. The true embeddings after index s are used ONLY as scoring
    # targets, never as rollout inputs.

    def rollout(self, z: torch.Tensor, max_horizon: int,
                start_indices: list[int] | None = None) -> torch.Tensor:
        """Recursively roll the predictor forward from true context windows.

        z: (B, T, D) true embeddings of a full sequence.
        start_indices: last-context-frame indices to start from. Default:
        every start whose horizon-`max_horizon` target still lies inside
        the sequence, i.e. s in [context-1, T-1-max_horizon]. Using the
        SAME starts for every horizon keeps the per-horizon errors
        comparable (the drift curve is not confounded by changing windows).
        Returns predictions (B, S, max_horizon, D): entry [b, i, h] is the
        rolled-out prediction of z[b, start_indices[i] + h + 1].
        """
        b, t, d = z.shape
        ctx = self.context
        if max_horizon < 1 or ctx + max_horizon > t:
            raise ValueError(
                f"need context + max_horizon <= T, got {ctx} + "
                f"{max_horizon} > {t}")
        if start_indices is None:
            start_indices = list(range(ctx - 1, t - max_horizon))
        s = len(start_indices)
        with torch.no_grad():
            # Current context window per start: (B, S, ctx, D), all TRUE.
            cur = torch.stack(
                [z[:, i - ctx + 1:i + 1] for i in start_indices], dim=1)
            preds = []
            for _ in range(max_horizon):
                nxt = self.predict_next(
                    cur.reshape(b * s, ctx * d)).reshape(b, s, d)
                preds.append(nxt)
                # Slide the window: drop the oldest embedding, append the
                # PREDICTION (never a true future embedding).
                cur = torch.cat([cur[:, :, 1:], nxt.unsqueeze(2)], dim=2)
        return torch.stack(preds, dim=2)

    def rollout_errors(self, z: torch.Tensor, max_horizon: int,
                       start_indices: list[int] | None = None):
        """Per-(start, horizon) prediction errors: (rollout, teacher-forced).

        Both are (B, S, max_horizon) embedding MSEs against the true
        embedding at the target frame, with identical starts and targets:
          * rollout error -- the prediction came from recursively feeding
            the model its own earlier predictions;
          * teacher-forced error -- the prediction of the SAME target
            frame made in one step from the TRUE context window ending
            just before it (the ordinary v2 one-step setting). It carries
            no compounding, so rollout-minus-teacher-forced isolates the
            cost of the model's own errors feeding back.
        """
        b, t, d = z.shape
        ctx = self.context
        if start_indices is None:
            start_indices = list(range(ctx - 1, t - max_horizon))
        preds = self.rollout(z, max_horizon, start_indices)
        targets = torch.stack(
            [torch.stack([z[:, i + h + 1] for i in start_indices], dim=1)
             for h in range(max_horizon)], dim=2)          # (B, S, H, D)
        roll_err = ((preds - targets) ** 2).mean(dim=-1)   # (B, S, H)
        with torch.no_grad():
            win = context_windows(z, ctx)                  # (B, T-ctx, ctx*D)
            tf_pred = self.predict_next(
                win.reshape(-1, win.shape[-1])).reshape(b, t - ctx, d)
            # Row j of tf_pred predicts z[:, j + ctx]; the target of
            # (start i, horizon h) is frame i + h + 1 -> row i + h + 1 - ctx.
            tf_err_all = ((tf_pred - z[:, ctx:]) ** 2).mean(dim=-1)
            tf_err = torch.stack(
                [torch.stack([tf_err_all[:, i + h + 1 - ctx]
                              for i in start_indices], dim=1)
                 for h in range(max_horizon)], dim=2)      # (B, S, H)
        return roll_err, tf_err

    def encode_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, T, C, H, W) -> true embeddings (B, T, D), no grad."""
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        with torch.no_grad():
            return self.encode(flat).reshape(b, t, -1)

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


def rollout_step_errors(model: JEPA, z: torch.Tensor, rollout_steps: int):
    """Per-step rollout prediction errors from every valid start.

    z: (B, T, D) embeddings (WITH gradient -- the initial context windows
    and the predictions carry it). A start is the index s of the last
    context frame, s in [context-1, T-1-rollout_steps], so that all
    `rollout_steps` targets stay inside the clip. For T=16, context=2,
    K=8 that is starts 1..7 -- exactly the start set of the v3 drift
    protocol, so training and evaluation unroll over the same windows.

    The predictor is unrolled on its own predictions: step h predicts
    z[:, s+h] from the window ending at s+h-1, whose newest entries are
    earlier PREDICTIONS, never true embeddings. Targets are z detached
    (stop-gradient): the loss can move the predictions (and, through the
    initial context, the encoder), but it cannot pull the target
    embeddings toward the predictions.

    Returns a list of `rollout_steps` tensors, each (B, S) embedding MSE
    per (clip, start), h = 1..rollout_steps in order.
    """
    b, t, d = z.shape
    ctx = model.context
    if rollout_steps < 1 or ctx + rollout_steps > t:
        raise ValueError(
            f"need context + rollout_steps <= T, got {ctx} + "
            f"{rollout_steps} > {t}")
    starts = list(range(ctx - 1, t - rollout_steps))
    s_n = len(starts)
    target = z.detach()
    # Current context window per start: (B, S, ctx, D), all TRUE embeddings.
    cur = torch.stack([z[:, i - ctx + 1:i + 1] for i in starts], dim=1)
    errors = []
    for h in range(rollout_steps):
        nxt = model.predict_next(
            cur.reshape(b * s_n, ctx * d)).reshape(b, s_n, d)
        tgt = torch.stack([target[:, i + h + 1] for i in starts], dim=1)
        errors.append(((nxt - tgt) ** 2).mean(dim=-1))
        # Slide the window: drop the oldest embedding, append the
        # PREDICTION (never a true future embedding).
        cur = torch.cat([cur[:, :, 1:], nxt.unsqueeze(2)], dim=2)
    return errors


def jepa_rollout_loss(model: JEPA, frames: torch.Tensor,
                      rollout_steps: int = 8, rollout_weight: float = 1.0,
                      var_weight: float = 1.0):
    """v4 loss: v2 one-step loss + multi-step rollout loss + variance hinge.

    total = pred_loss + rollout_weight * rollout_loss + var_weight * var_loss

    where rollout_loss is the mean over horizons h = 1..rollout_steps of
    the per-step rollout MSE (each horizon weighted equally). Everything
    else -- architecture, anti-collapse guards, target stop-gradient -- is
    identical to `jepa_loss`; the ONLY change from v2 training is this
    added term. Returns (total, pred_loss, rollout_loss, var_loss).
    """
    b, t = frames.shape[0], frames.shape[1]
    flat = frames.reshape(b * t, *frames.shape[2:])
    z = model.encode(flat).reshape(b, t, -1)

    ctx = context_windows(z, model.context)
    pred = model.predict_next(ctx.reshape(-1, ctx.shape[-1]))
    pred = pred.reshape(b, t - model.context, -1)
    target = z[:, model.context:].detach()  # stop-gradient target
    pred_loss = F.mse_loss(pred, target)

    step_errors = rollout_step_errors(model, z, rollout_steps)
    rollout_loss = torch.stack(
        [e.mean() for e in step_errors]).mean()

    zflat = z.reshape(-1, z.shape[-1])
    std = zflat.std(dim=0)
    var_loss = F.relu(1.0 - std).mean()
    total = pred_loss + rollout_weight * rollout_loss + var_weight * var_loss
    return total, pred_loss, rollout_loss, var_loss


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
