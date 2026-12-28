import torch

from src.model import JEPA, count_parameters, jepa_loss, pixel_surprise


def _frames(b=4, t=6):
    torch.manual_seed(0)
    return torch.rand(b, t, 1, 32, 32)


def test_encoder_and_predictor_shapes():
    model = JEPA()
    z = model.encode(torch.rand(3, 1, 32, 32))
    assert z.shape == (3, 64)
    assert model.predict_next(z).shape == (3, 64)


def test_surprise_shape_and_nonnegative():
    model = JEPA()
    s = model.surprise(_frames())
    assert s.shape == (4,)
    assert (s >= 0).all()


def test_loss_is_finite_and_backpropagates():
    model = JEPA()
    loss, pred_loss, var_loss = jepa_loss(model, _frames())
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_param_count_reasonable():
    n = count_parameters(JEPA())
    assert 50_000 < n < 2_000_000  # tiny, by design


def test_pixel_surprise_zero_for_static_video():
    frames = torch.ones(2, 5, 1, 32, 32)
    assert torch.allclose(pixel_surprise(frames), torch.zeros(2))


def test_training_loss_goes_down_on_tiny_run():
    from src.data import make_sequences
    frames_np, _ = make_sequences("possible", 32, seed=42)
    frames = torch.from_numpy(frames_np)
    model = JEPA()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(15):
        loss, _, _ = jepa_loss(model, frames)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]
