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

v6 (split-note): `SplitJEPA` splits the 64-d embedding into two protected
32-d halves with separate predictors -- a SHARP half trained with the
one-step loss only (v2 recipe) and a STEADY half trained with one-step +
the arm-C rollout dose (K=4, weight 0.3). The X-ray (REPORT S11) found
the two objectives entangled over the same dims in v2/v4; the split
gives each objective its own lines, and the rollout loss has no
computational path to the sharp half's head or predictor at all.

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


def rollout_predictions(predict_next, context: int, z: torch.Tensor,
                        max_horizon: int,
                        start_indices: list[int] | None = None
                        ) -> torch.Tensor:
    """Recursive rollout from true context windows, for any predictor.

    predict_next: callable mapping (..., context * D) -> (..., D).
    z: (B, T, D) true embeddings. start_indices: last-context-frame
    indices; default every start whose horizon-`max_horizon` target
    still lies inside the sequence. Returns (B, S, max_horizon, D):
    entry [b, i, h] is the rolled-out prediction of
    z[b, start_indices[i] + h + 1]. True embeddings after a start are
    NEVER rollout inputs -- each prediction is fed back as the newest
    context entry instead.
    """
    b, t, d = z.shape
    if max_horizon < 1 or context + max_horizon > t:
        raise ValueError(
            f"need context + max_horizon <= T, got {context} + "
            f"{max_horizon} > {t}")
    if start_indices is None:
        start_indices = list(range(context - 1, t - max_horizon))
    s = len(start_indices)
    with torch.no_grad():
        # Current context window per start: (B, S, ctx, D), all TRUE.
        cur = torch.stack(
            [z[:, i - context + 1:i + 1] for i in start_indices], dim=1)
        preds = []
        for _ in range(max_horizon):
            nxt = predict_next(
                cur.reshape(b * s, context * d)).reshape(b, s, d)
            preds.append(nxt)
            # Slide the window: drop the oldest embedding, append the
            # PREDICTION (never a true future embedding).
            cur = torch.cat([cur[:, :, 1:], nxt.unsqueeze(2)], dim=2)
    return torch.stack(preds, dim=2)


def rollout_errors_generic(predict_next, context: int, z: torch.Tensor,
                           max_horizon: int,
                           start_indices: list[int] | None = None):
    """(rollout, teacher-forced) per-(start, horizon) errors, each
    (B, S, max_horizon) embedding MSE against the true embedding at
    the target frame, with identical starts and targets. See
    JEPA.rollout_errors for the protocol description."""
    b, t, d = z.shape
    if start_indices is None:
        start_indices = list(range(context - 1, t - max_horizon))
    preds = rollout_predictions(predict_next, context, z, max_horizon,
                                start_indices)
    targets = torch.stack(
        [torch.stack([z[:, i + h + 1] for i in start_indices], dim=1)
         for h in range(max_horizon)], dim=2)          # (B, S, H, D)
    roll_err = ((preds - targets) ** 2).mean(dim=-1)   # (B, S, H)
    with torch.no_grad():
        win = context_windows(z, context)              # (B, T-ctx, ctx*D)
        tf_pred = predict_next(
            win.reshape(-1, win.shape[-1])).reshape(b, t - context, d)
        # Row j of tf_pred predicts z[:, j + context]; the target of
        # (start i, horizon h) is frame i + h + 1 -> row i + h + 1 - ctx.
        tf_err_all = ((tf_pred - z[:, context:]) ** 2).mean(dim=-1)
        tf_err = torch.stack(
            [torch.stack([tf_err_all[:, i + h + 1 - context]
                          for i in start_indices], dim=1)
             for h in range(max_horizon)], dim=2)      # (B, S, H)
    return roll_err, tf_err


def rollout_step_errors_generic(predict_next, context: int,
                                z: torch.Tensor, rollout_steps: int):
    """Per-step rollout errors WITH gradient (training version).

    z: (B, T, D) embeddings carrying gradient. Starts and recursion
    are exactly as in `rollout_step_errors` (which see); targets are
    z detached (stop-gradient). Returns a list of `rollout_steps`
    tensors, each (B, S) embedding MSE per (clip, start).
    """
    b, t, d = z.shape
    if rollout_steps < 1 or context + rollout_steps > t:
        raise ValueError(
            f"need context + rollout_steps <= T, got {context} + "
            f"{rollout_steps} > {t}")
    starts = list(range(context - 1, t - rollout_steps))
    s_n = len(starts)
    target = z.detach()
    # Current context window per start: (B, S, ctx, D), all TRUE embeddings.
    cur = torch.stack([z[:, i - context + 1:i + 1] for i in starts], dim=1)
    errors = []
    for h in range(rollout_steps):
        nxt = predict_next(
            cur.reshape(b * s_n, context * d)).reshape(b, s_n, d)
        tgt = torch.stack([target[:, i + h + 1] for i in starts], dim=1)
        errors.append(((nxt - tgt) ** 2).mean(dim=-1))
        # Slide the window: drop the oldest embedding, append the
        # PREDICTION (never a true future embedding).
        cur = torch.cat([cur[:, :, 1:], nxt.unsqueeze(2)], dim=2)
    return errors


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
        return rollout_predictions(self.predict_next, self.context, z,
                                   max_horizon, start_indices)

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
        return rollout_errors_generic(self.predict_next, self.context, z,
                                      max_horizon, start_indices)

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
    return rollout_step_errors_generic(model.predict_next, model.context,
                                       z, rollout_steps)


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


# ---------------------------------------------------------------------------
# v6: split-note. The X-ray (S11) found position/velocity distributed and
# entangled across all 64 embedding dims, with no junk dims to trim, and
# v4 showed the two objectives fighting over the same dims (rollout
# training relocated velocity information and cost reversal detection).
# v6 therefore splits the note BY CONSTRUCTION: dims 0..31 are the SHARP
# half, dims 32..63 the STEADY half. One shared encoder trunk feeds two
# heads (one per half); each half has its OWN predictor, which sees only
# that half's last two embeddings (context=2 within the half).
#
#   * The sharp predictor is trained with the one-step loss ONLY (the
#     v2 recipe). No rollout gradient can touch the sharp head or the
#     sharp predictor: the rollout loss is computed exclusively from
#     steady-half embeddings through the steady predictor, so there is
#     no computational path from it to the sharp path at all (pinned by
#     an explicit gradient-isolation test). The shared trunk is the one
#     deliberate exception -- it serves both halves and receives both
#     losses, exactly as a shared retina would.
#   * The steady predictor is trained with one-step loss PLUS the
#     arm-C rollout dose from the v5 sweep (K=4, weight 0.3, the
#     best-balanced dose found there).
#
# The variance hinge is applied per half, so neither half may collapse.
# Total embedding stays 64-d: capacity is comparable to v2/v4, only its
# organisation changes. The busboy version: one note, two pages -- the
# sharp page only ever practises the next second, the steady page
# practises imagining ahead, and they no longer fight because they no
# longer share lines.
# ---------------------------------------------------------------------------

SPLIT_HALF = EMB_DIM // 2  # 32: sharp = dims [0, 32), steady = [32, 64)


class SplitEncoder(nn.Module):
    """Shared conv trunk + two heads, one per embedding half.

    Structurally the v1/v2 encoder with its final linear split in two:
    trunk = conv stack + Linear(1024, 128) + GELU (shared), then
    head_sharp / head_steady = Linear(128, 32) + LayerNorm(32) each.
    The parameter count of the two heads together equals the single
    v2 head exactly (2 * (128*32 + 32) + 2 * 2*32 = 128*64 + 64 +
    2*64), so the encoder's capacity is unchanged.
    """

    def __init__(self, emb_dim: int = EMB_DIM):
        super().__init__()
        half = emb_dim // 2
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.GELU(),   # 32 -> 16
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),  # 16 -> 8
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),  # 8 -> 4
        )
        self.trunk = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.GELU(),
        )
        self.head_sharp = nn.Sequential(
            nn.Linear(128, half), nn.LayerNorm(half))
        self.head_steady = nn.Sequential(
            nn.Linear(128, half), nn.LayerNorm(half))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(self.conv(x))
        return torch.cat([self.head_sharp(h), self.head_steady(h)], dim=-1)


class SplitJEPA(nn.Module):
    """v6 split-note model: one 64-d embedding, two protected halves."""

    def __init__(self, emb_dim: int = EMB_DIM, context: int = 2):
        super().__init__()
        if emb_dim % 2:
            raise ValueError(f"emb_dim must be even, got {emb_dim}")
        self.emb_dim = emb_dim
        self.half_dim = emb_dim // 2
        self.context = context
        self.encoder = SplitEncoder(emb_dim)
        self.predictor_sharp = Predictor(self.half_dim, context=context)
        self.predictor_steady = Predictor(self.half_dim, context=context)

    # -- halves ---------------------------------------------------------
    def split_z(self, z: torch.Tensor):
        """(..., 64) -> (sharp (..., 32), steady (..., 32))."""
        return z[..., :self.half_dim], z[..., self.half_dim:]

    def half_slice(self, half: str) -> slice:
        if half == "sharp":
            return slice(0, self.half_dim)
        if half == "steady":
            return slice(self.half_dim, self.emb_dim)
        raise ValueError(f"half must be 'sharp' or 'steady', got {half!r}")

    def predictor_for(self, half: str) -> Predictor:
        return (self.predictor_sharp if half == "sharp"
                else self.predictor_steady)

    def predict_half(self, ctx: torch.Tensor, half: str) -> torch.Tensor:
        """ctx: (..., context * half_dim) concatenated half-context."""
        return self.predictor_for(half)(ctx)

    # -- encoding -------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def encode_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, T, C, H, W) -> true embeddings (B, T, 64), no grad."""
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        with torch.no_grad():
            return self.encode(flat).reshape(b, t, -1)

    # -- combined (full-64) prediction ----------------------------------
    def predict_next_full(self, ctx: torch.Tensor) -> torch.Tensor:
        """Predict the full next embedding from a full context window.

        ctx: (..., context * 64) as built by context_windows on the
        full embedding: the concatenation of the per-frame 64-d
        embeddings. Each half's predictor receives exactly its own
        half's slices of those frames, in order.
        """
        d, h = self.emb_dim, self.half_dim
        frames_ctx = ctx.reshape(*ctx.shape[:-1], self.context, d)
        sharp_ctx = frames_ctx[..., :h].reshape(*ctx.shape[:-1], -1)
        steady_ctx = frames_ctx[..., h:].reshape(*ctx.shape[:-1], -1)
        return torch.cat([self.predict_half(sharp_ctx, "sharp"),
                          self.predict_half(steady_ctx, "steady")], dim=-1)

    def surprise_per_transition(self, frames: torch.Tensor) -> torch.Tensor:
        """Full-64 one-step prediction error per transition: (B, T-ctx)."""
        z = self.encode_sequence(frames)
        b, t = z.shape[0], z.shape[1]
        with torch.no_grad():
            ctx = context_windows(z, self.context)
            pred = self.predict_next_full(
                ctx.reshape(-1, ctx.shape[-1])).reshape(b, t - self.context, -1)
            err = ((pred - z[:, self.context:]) ** 2).mean(dim=-1)
        return err

    def surprise(self, frames: torch.Tensor) -> torch.Tensor:
        return self.surprise_per_transition(frames).mean(dim=-1)

    def surprise_max(self, frames: torch.Tensor) -> torch.Tensor:
        return self.surprise_per_transition(frames).max(dim=-1).values

    def rollout(self, z: torch.Tensor, max_horizon: int,
                start_indices: list[int] | None = None) -> torch.Tensor:
        """Full-64 rollout (both predictors, combined predictions)."""
        return rollout_predictions(self.predict_next_full, self.context,
                                   z, max_horizon, start_indices)

    def rollout_errors(self, z: torch.Tensor, max_horizon: int,
                       start_indices: list[int] | None = None):
        return rollout_errors_generic(self.predict_next_full, self.context,
                                      z, max_horizon, start_indices)

    def half_view(self, half: str) -> "SplitHalfView":
        return SplitHalfView(self, half)


class SplitHalfView:
    """One half of a SplitJEPA, exposing the JEPA-shaped interface the
    v2/v3 evaluation code uses (encode_sequence / predict_next /
    surprise / surprise_max / rollout / rollout_errors, .context).

    Everything is computed on the half's 32 dims only: the encoder runs
    once on the full frame and the half is sliced out; predictions come
    from that half's own predictor.
    """

    def __init__(self, model: SplitJEPA, half: str):
        self._model = model
        self.half = half
        self.context = model.context
        self._slice = model.half_slice(half)

    def encode_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        return self._model.encode_sequence(frames)[..., self._slice]

    def predict_next(self, ctx: torch.Tensor) -> torch.Tensor:
        return self._model.predict_half(ctx, self.half)

    def surprise_per_transition(self, frames: torch.Tensor) -> torch.Tensor:
        z = self.encode_sequence(frames)
        b, t = z.shape[0], z.shape[1]
        with torch.no_grad():
            ctx = context_windows(z, self.context)
            pred = self.predict_next(
                ctx.reshape(-1, ctx.shape[-1])).reshape(b, t - self.context, -1)
            err = ((pred - z[:, self.context:]) ** 2).mean(dim=-1)
        return err

    def surprise(self, frames: torch.Tensor) -> torch.Tensor:
        return self.surprise_per_transition(frames).mean(dim=-1)

    def surprise_max(self, frames: torch.Tensor) -> torch.Tensor:
        return self.surprise_per_transition(frames).max(dim=-1).values

    def rollout(self, z: torch.Tensor, max_horizon: int,
                start_indices: list[int] | None = None) -> torch.Tensor:
        return rollout_predictions(self.predict_next, self.context, z,
                                   max_horizon, start_indices)

    def rollout_errors(self, z: torch.Tensor, max_horizon: int,
                       start_indices: list[int] | None = None):
        return rollout_errors_generic(self.predict_next, self.context, z,
                                      max_horizon, start_indices)


def _variance_hinge(z: torch.Tensor) -> torch.Tensor:
    """VICReg-style hinge for one embedding tensor: (..., D) flattened
    over all but the last dim; each dim's std is pushed to >= 1."""
    zflat = z.reshape(-1, z.shape[-1])
    return F.relu(1.0 - zflat.std(dim=0)).mean()


def split_losses(model: SplitJEPA, frames: torch.Tensor,
                 rollout_steps: int = 4, rollout_weight: float = 0.3,
                 var_weight: float = 1.0) -> dict:
    """All v6 loss components for one batch (each a scalar tensor).

    sharp_total  = one-step MSE on the sharp half + var hinge (sharp)
                   -- the v2 recipe, and the ONLY loss the sharp half
                   and sharp predictor ever see.
    steady_total = one-step MSE on the steady half
                   + rollout_weight * K-step rollout MSE (steady half)
                   + var hinge (steady)   -- the arm-C dose.
    total        = sharp_total + steady_total.

    All targets are stop-gradient, as in jepa_loss / jepa_rollout_loss.
    The rollout term is computed ONLY from steady-half embeddings
    through the steady predictor: by construction it has no path to
    the sharp head or the sharp predictor.
    """
    b, t = frames.shape[0], frames.shape[1]
    flat = frames.reshape(b * t, *frames.shape[2:])
    z = model.encode(flat).reshape(b, t, -1)
    z_sharp, z_steady = model.split_z(z)

    def one_step(z_half: torch.Tensor, half: str) -> torch.Tensor:
        ctx = context_windows(z_half, model.context)
        pred = model.predict_half(ctx.reshape(-1, ctx.shape[-1]), half)
        pred = pred.reshape(b, t - model.context, -1)
        return F.mse_loss(pred, z_half[:, model.context:].detach())

    pred_sharp = one_step(z_sharp, "sharp")
    var_sharp = _variance_hinge(z_sharp)
    pred_steady = one_step(z_steady, "steady")
    var_steady = _variance_hinge(z_steady)
    step_errors = rollout_step_errors_generic(
        lambda c: model.predict_half(c, "steady"), model.context,
        z_steady, rollout_steps)
    rollout_steady = torch.stack([e.mean() for e in step_errors]).mean()

    sharp_total = pred_sharp + var_weight * var_sharp
    steady_total = (pred_steady + rollout_weight * rollout_steady
                    + var_weight * var_steady)
    return {
        "total": sharp_total + steady_total,
        "sharp_total": sharp_total,
        "steady_total": steady_total,
        "pred_loss_sharp": pred_sharp,
        "pred_loss_steady": pred_steady,
        "rollout_loss_steady": rollout_steady,
        "var_loss_sharp": var_sharp,
        "var_loss_steady": var_steady,
    }


def split_jepa_loss(model: SplitJEPA, frames: torch.Tensor,
                    rollout_steps: int = 4, rollout_weight: float = 0.3,
                    var_weight: float = 1.0):
    """v6 loss: returns (total, parts dict) -- see split_losses."""
    parts = split_losses(model, frames, rollout_steps=rollout_steps,
                         rollout_weight=rollout_weight,
                         var_weight=var_weight)
    return parts["total"], parts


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
