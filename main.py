from jefm.distributions import construct_gaussian_mixture, ProductOfMarginals
from jefm.plotting import visualize_gmm, visualize_two_sets
from jefm.models import (
    MLP,
    FourierFeatureMap,
    SinusoidalScalarEncoding,
    ResidualBlock,
    SinusoidalMLP,
)
import torch
import torch.nn as nn

import torch
from jefm.models import MLP, SinusoidalMLP


def _device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def test_mlp_learning():
    device = _device()

    # simple dataset: y = x1 + x2
    N = 512
    x = torch.randn(N, 2, device=device)
    t = torch.zeros(N, 1, device=device)  # arbitrary time input
    y = (x[:, 0] + x[:, 1]).unsqueeze(-1)

    model = MLP(input_dim=2, hidden_num=64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # measure initial loss
    with torch.no_grad():
        y_pred = model(x, t)
        initial_loss = ((y_pred - y) ** 2).mean().item()

    # train a little
    for _ in range(300):
        opt.zero_grad()
        y_pred = model(x, t)
        loss = ((y_pred - y) ** 2).mean()
        loss.backward()
        opt.step()

    final_loss = loss.item()

    print(f"MLP initial loss: {initial_loss:.4f}, final loss: {final_loss:.4f}")
    assert final_loss < initial_loss, "MLP did not learn the simple function!"

def test_sinusoidal_mlp_learning_with_time():
    device = _device()

    N = 512
    x = torch.randn(N, 2, device=device)
    t = torch.rand(N, 1, device=device)  # random times
    y = (x[:, 0] + x[:, 1]).unsqueeze(-1)

    model = SinusoidalMLP(
        d_x=2,
        d_out=1,
        width=64,
        depth=3,
        fourier_features=8,
        t_embed_dim=16,
        use_time=True
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    with torch.no_grad():
        initial_loss = ((model(x, t) - y)**2).mean().item()

    for _ in range(300):
        opt.zero_grad()
        pred = model(x, t)
        loss = ((pred - y)**2).mean()
        loss.backward()
        opt.step()

    final_loss = loss.item()
    print(f"SinMLP (time=True) initial: {initial_loss:.4f}, final: {final_loss:.4f}")
    assert final_loss < initial_loss, "SinusoidalMLP (use_time=True) failed to learn!"


def test_mlp_basic():
    """
    Sanity-check MLP:
    - accepts (x, t)
    - output has same shape as x
    - runs on CPU or GPU depending on availability
    """
    device = _device()
    batch_size = 32
    d_x = 2

    x = torch.randn(batch_size, d_x, device=device)
    t = torch.rand(batch_size, 1, device=device)  # scalar time per sample

    model = MLP(input_dim=d_x, hidden_num=64).to(device)
    out = model(x, t)

    assert out.shape == x.shape, f"MLP output shape {out.shape} != input {x.shape}"
    print(out.device, device)
    assert out.device == device
    print("[OK] MLP: shape/device test passed.")


def test_sinusoidal_mlp_with_time():
    """
    SinusoidalMLP(use_time=True):
    - uses time embedding
    - output has correct (B, d_out) shape
    """
    device = _device()
    batch_size = 32
    d_x = 2
    d_out = 2

    x = torch.randn(batch_size, d_x, device=device)
    t = torch.rand(batch_size, 1, device=device)

    model = SinusoidalMLP(
        d_x=d_x,
        d_out=d_out,
        width=64,
        depth=3,
        fourier_features=8,
        t_embed_dim=16,
        use_time=True,
    ).to(device)

    out = model(x, t)
    assert out.shape == (batch_size, d_out)
    assert out.device == device
    print("[OK] SinusoidalMLP (use_time=True): shape/device test passed.")


def test_sinusoidal_mlp_without_time():
    """
    SinusoidalMLP(use_time=False):
    - ignores t
    - still produces correct shape
    """
    device = _device()
    batch_size = 32
    d_x = 2
    d_out = 3

    x = torch.randn(batch_size, d_x, device=device)

    model = SinusoidalMLP(
        d_x=d_x,
        d_out=d_out,
        width=64,
        depth=3,
        fourier_features=8,
        t_embed_dim=16,
        use_time=False,
    ).to(device)

    out = model(x, t=None)
    assert out.shape == (batch_size, d_out)
    assert out.device == device
    print("[OK] SinusoidalMLP (use_time=False): shape/device test passed.")


def run_all():
    print("Running model tests on device:", _device())
    test_mlp_basic()
    test_sinusoidal_mlp_with_time()
    test_sinusoidal_mlp_without_time()
    print("All model tests passed.")


if __name__ == "__main__":
    run_all()
    test_mlp_learning()
    test_sinusoidal_mlp_learning_with_time()
