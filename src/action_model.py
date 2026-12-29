"""v8: the action-conditioned JEPA (S17).

Same CNN encoder and 64-d embedding as v2. The predictor takes the
context-2 window PLUS the action that was applied at the window's
last state, as a one-hot:

    [z_{t-1}, z_t, one-hot(a_t)]  --[ActionPredictor]-->  z_{t+1} hat

where a_t is the action applied to state s_t to produce s_{t+1}
(the src.interactive convention). Conditioning on the action is
what turns the world model from a critic into a planner: the same
predictor can now answer "where does the ball end up IF I push
left?" for every candidate push.

Three pre-registered variants (S17.1), one class, two switches:
  * v8         -- use_action=True, one-step loss (the v2 recipe);
  * v8-steady  -- use_action=True, one-step + arm-C rollout dose
                  (K=4, weight 0.3), unrolled on the model's own
                  predictions conditioned on the clips' ACTUAL
                  future actions;
  * v8-blind   -- use_action=False: the control. Its predictor has
                  no action input at all (narrower first layer, and
                  predict_next ignores any action argument), so on
                  transitions where a push was applied it must
                  guess an average future. Bar (i-a) is that v8
                  beats it exactly there.

Anti-collapse guards are the project's standard pair: stop-gradient
targets + the VICReg variance hinge, unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interactive import N_ACTIONS
from .model import EMB_DIM, Encoder, context_windows

CONTEXT = 2


class ActionPredictor(nn.Module):
    def __init__(self, emb_dim: int = EMB_DIM, context: int = CONTEXT,
                 n_actions: int = N_ACTIONS, use_action: bool = True):
        super().__init__()
        self.emb_dim = emb_dim
        self.context = context
        self.n_actions = n_actions
        self.use_action = use_action
        in_dim = emb_dim * context + (n_actions if use_action else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(),
            nn.Linear(128, 128), nn.GELU(),
            nn.Linear(128, emb_dim),
        )

    def forward(self, ctx: torch.Tensor,
                actions: torch.Tensor | None = None) -> torch.Tensor:
        """ctx: (..., context * emb_dim); actions: (...,) long indices
        of the action applied at each window's last state. For the
        blind predictor (use_action=False) `actions` is accepted for
        interface compatibility and IGNORED -- no action tensor ever
        influences its output (pinned by a test)."""
        if self.use_action:
            if actions is None:
                raise ValueError("action-conditioned predictor needs "
                                 "the action indices")
            oh = F.one_hot(actions.long(), self.n_actions).to(ctx.dtype)
            x = torch.cat([ctx, oh], dim=-1)
        else:
            x = ctx
        return self.net(x)


class ActionJEPA(nn.Module):
    def __init__(self, emb_dim: int = EMB_DIM, context: int = CONTEXT,
                 use_action: bool = True):
        super().__init__()
        self.emb_dim = emb_dim
        self.context = context
        self.use_action = use_action
        self.encoder = Encoder(emb_dim)
        self.predictor = ActionPredictor(emb_dim, context=context,
                                         use_action=use_action)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def predict_next(self, ctx: torch.Tensor,
                     actions: torch.Tensor | None = None) -> torch.Tensor:
        return self.predictor(ctx, actions)

    def encode_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B, T, C, H, W) -> true embeddings (B, T, D), no grad."""
        b, t = frames.shape[0], frames.shape[1]
        flat = frames.reshape(b * t, *frames.shape[2:])
        with torch.no_grad():
            return self.encode(flat).reshape(b, t, -1)


def transition_actions(actions: torch.Tensor, context: int) -> torch.Tensor:
    """Per-window governing actions.

    actions: (B, T) per-state actions (a_t applied to s_t). Context
    window j is [z_j, ..., z_{j+context-1}] and predicts frame
    j+context; the action that produces that frame is the one
    applied at its immediately preceding state, a_{j+context-1}.
    Returns (B, T-context) indices aligned with context_windows.
    """
    t = actions.shape[1]
    return actions[:, context - 1:t - 1]


def _encode_with_grad(model: ActionJEPA, frames: torch.Tensor):
    b, t = frames.shape[0], frames.shape[1]
    flat = frames.reshape(b * t, *frames.shape[2:])
    return model.encode(flat).reshape(b, t, -1)


def _one_step_pred_loss(model: ActionJEPA, z: torch.Tensor,
                        actions: torch.Tensor) -> torch.Tensor:
    b, t, d = z.shape
    ctx = context_windows(z, model.context)                 # (B, T-c, cD)
    a = transition_actions(actions, model.context)          # (B, T-c)
    pred = model.predict_next(ctx.reshape(-1, ctx.shape[-1]),
                              a.reshape(-1))
    pred = pred.reshape(b, t - model.context, d)
    return F.mse_loss(pred, z[:, model.context:].detach())


def _variance_hinge(z: torch.Tensor) -> torch.Tensor:
    zflat = z.reshape(-1, z.shape[-1])
    return F.relu(1.0 - zflat.std(dim=0)).mean()


def action_jepa_loss(model: ActionJEPA, frames: torch.Tensor,
                     actions: torch.Tensor, var_weight: float = 1.0):
    """v8 loss: one-step action-conditioned prediction + variance
    hinge. Returns (total, pred_loss, var_loss)."""
    z = _encode_with_grad(model, frames)
    pred_loss = _one_step_pred_loss(model, z, actions)
    var_loss = _variance_hinge(z)
    return pred_loss + var_weight * var_loss, pred_loss, var_loss


def action_rollout_predictions(model: ActionJEPA, z: torch.Tensor,
                               actions: torch.Tensor, rollout_steps: int,
                               start_indices: list[int] | None = None
                               ) -> torch.Tensor:
    """Roll the action-conditioned predictor forward on its OWN
    predictions, conditioned on given future actions.

    z: (B, T, D) embeddings (gradient flows if z carries it);
    actions: (B, T) per-state action indices. A start s is the index
    of the last context frame; the rollout from s predicts frames
    s+1 .. s+rollout_steps, where the prediction of frame s+h+1 is
    conditioned on action a_{s+h} -- the action applied at the
    (true or predicted) state s+h. True embeddings after s are
    never rollout inputs; each prediction is fed back as the newest
    context entry. Returns (B, S, rollout_steps, D).
    """
    b, t, d = z.shape
    ctx = model.context
    if rollout_steps < 1 or ctx + rollout_steps > t:
        raise ValueError(
            f"need context + rollout_steps <= T, got {ctx} + "
            f"{rollout_steps} > {t}")
    if start_indices is None:
        start_indices = list(range(ctx - 1, t - rollout_steps))
    s_n = len(start_indices)
    # Current context window per start: (B, S, ctx, D), all TRUE.
    cur = torch.stack(
        [z[:, i - ctx + 1:i + 1] for i in start_indices], dim=1)
    preds = []
    for h in range(rollout_steps):
        # The window ends at frame s+h; the governing action is
        # a_{s+h} for each start s.
        a = torch.stack([actions[:, i + h] for i in start_indices],
                        dim=1)                                    # (B, S)
        nxt = model.predict_next(
            cur.reshape(b * s_n, ctx * d),
            a.reshape(-1)).reshape(b, s_n, d)
        preds.append(nxt)
        cur = torch.cat([cur[:, :, 1:], nxt.unsqueeze(2)], dim=2)
    return torch.stack(preds, dim=2)


def action_rollout_step_errors(model: ActionJEPA, z: torch.Tensor,
                               actions: torch.Tensor, rollout_steps: int):
    """Per-step rollout errors WITH gradient (training version):
    a list of `rollout_steps` tensors, each (B, S) embedding MSE
    against the stop-gradient true embedding at the target frame.
    Starts are every s whose K targets stay inside the clip -- the
    same start set as the passive rollout protocol."""
    preds = action_rollout_predictions(model, z, actions, rollout_steps)
    b, t, d = z.shape
    starts = list(range(model.context - 1, t - rollout_steps))
    target = z.detach()
    errors = []
    for h in range(rollout_steps):
        tgt = torch.stack([target[:, i + h + 1] for i in starts], dim=1)
        errors.append(((preds[:, :, h] - tgt) ** 2).mean(dim=-1))
    return errors


def action_jepa_rollout_loss(model: ActionJEPA, frames: torch.Tensor,
                             actions: torch.Tensor, rollout_steps: int = 4,
                             rollout_weight: float = 0.3,
                             var_weight: float = 1.0):
    """v8-steady loss: the v8 one-step loss + the arm-C rollout dose
    (rollout_weight x mean K-step rollout MSE, conditioned on the
    clips' actual future actions) + variance hinge.
    Returns (total, pred_loss, rollout_loss, var_loss)."""
    z = _encode_with_grad(model, frames)
    pred_loss = _one_step_pred_loss(model, z, actions)
    step_errors = action_rollout_step_errors(model, z, actions,
                                             rollout_steps)
    rollout_loss = torch.stack([e.mean() for e in step_errors]).mean()
    var_loss = _variance_hinge(z)
    total = pred_loss + rollout_weight * rollout_loss \
        + var_weight * var_loss
    return total, pred_loss, rollout_loss, var_loss


@torch.no_grad()
def one_step_errors(model: ActionJEPA, frames: torch.Tensor,
                    actions: torch.Tensor) -> torch.Tensor:
    """Teacher-forced one-step embedding MSE per transition:
    (B, T-context), transition j predicts frame j+context. For the
    blind model the actions are passed but ignored by its
    predictor, which is exactly the control's handicap."""
    z = model.encode_sequence(frames)
    b, t, d = z.shape
    ctx = context_windows(z, model.context)
    a = transition_actions(actions, model.context)
    pred = model.predict_next(ctx.reshape(-1, ctx.shape[-1]),
                              a.reshape(-1))
    pred = pred.reshape(b, t - model.context, d)
    return ((pred - z[:, model.context:]) ** 2).mean(dim=-1)
