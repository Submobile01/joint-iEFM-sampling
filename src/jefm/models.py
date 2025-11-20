import math
import torch
import torch.nn as nn
from typing import Optional

class MLP(nn.Module):
    def __init__(self, input_dim=2, hidden_num=100):
        super().__init__()
        self.fc1 = nn.Linear(input_dim + 1, hidden_num, bias=True)
        self.fc2 = nn.Linear(hidden_num, hidden_num, bias=True)
        self.fc3 = nn.Linear(hidden_num, input_dim, bias=True)
        self.act = torch.tanh

        self.init_std = 1e-2
        self._init_weights_kaiming()

    def _init_weights(self):
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.normal_(layer.weight, mean=0.0, std=self.init_std)
            nn.init.zeros_(layer.bias)
        # last layer: zero → flow starts as identity

    def _init_weights_kaiming(self):
        for m in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
            nn.init.zeros_(m.bias)

    def forward(self, x_input, t):
        inputs = torch.cat([x_input, t], dim=-1)
        x = self.act(self.fc1(inputs))
        x = self.act(self.fc2(x))
        x = self.fc3(x)
        return x

class FourierFeatureMap(nn.Module):
    """
    Maps x:[B,d] -> phi(x):[B, 2*d*F] using random Fourier features:
        gamma(x) = [sin(Bx), cos(Bx)]  (elementwise)
    If learnable=False we sample a fixed Gaussian matrix B at init.
    """
    def __init__(self, in_dim: int, num_frequencies: int = 16,
                 sigma: float = 1.0, learnable: bool = False):
        super().__init__()
        B = torch.randn(in_dim, num_frequencies) * sigma
        if learnable:
            self.B = nn.Parameter(B)
        else:
            self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, d]
        proj = x @ self.B                       # [B, F]
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)  # [B, 2F]

class SinusoidalScalarEncoding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Accept shapes [..., 1] or [...]; produce [..., dim]
        if t.dim() == 0:
            t = t.view(1, 1)
        elif t.shape[-1] != 1:
            t = t.unsqueeze(-1)  # if you passed scalar without last dim
        *lead, _, = t.shape      # t: [..., 1]
        # angles: [..., dim/2]
        angles = t * self.inv_freq.view(*([1]*len(lead)), -1)
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        enc = torch.zeros(*lead, self.dim, device=t.device, dtype=t.dtype)
        enc[..., 0::2] = sin
        enc[..., 1::2] = cos
        return enc


class ResidualBlock(nn.Module):
    def __init__(self, width: int, activation=nn.SiLU(), use_layernorm: bool = False):
        super().__init__()
        self.lin1 = nn.Linear(width, width)
        self.lin2 = nn.Linear(width, width)
        self.act  = activation
        self.norm = nn.LayerNorm(width) if use_layernorm else nn.Identity()

    def forward(self, x):
        h = self.lin1(self.act(self.norm(x)))
        h = self.lin2(self.act(h))
        return x + h  # residual

class SinusoidalMLP(nn.Module):
    """
    General MLP with:
      - raw input x (d_x)
      - random Fourier features of x
      - optional scalar time/condition t with sinusoidal encoding
      - residual blocks
    Output dimension d_out (e.g. velocity field, score, etc.)
    """
    def __init__(self, d_x: int, d_out: int,
                 width: int = 256,
                 depth: int = 5,
                 fourier_features: int = 16,
                 t_embed_dim: int = 32,
                 use_time: bool = True,
                 activation=nn.SiLU(),
                 use_layernorm: bool = False):
        super().__init__()

        self.use_time = use_time
        self.ff_map   = FourierFeatureMap(d_x, num_frequencies=fourier_features)
        in_feat_dim   = d_x + 2 * fourier_features  # raw + (sin,cos)
        if use_time:
            self.t_enc = SinusoidalScalarEncoding(t_embed_dim)
            in_feat_dim += t_embed_dim

        self.input_layer = nn.Linear(in_feat_dim, width)
        self.blocks = nn.ModuleList([
            ResidualBlock(width, activation=activation, use_layernorm=use_layernorm)
            for _ in range(depth)
        ])
        self.out = nn.Linear(width, d_out)

    def forward(self, x, t=None):
      # x: [..., d_x], t: [..., 1] or [...]
      if self.use_time:
          t_enc = self.t_enc(t)             # [..., t_dim]
      ff = self.ff_map(x.view(-1, x.shape[-1]))   # flatten for feature map
      ff = ff.view(*x.shape[:-1], ff.shape[-1])   # restore shape
      feats = [x, ff]
      if self.use_time:
          feats.append(t_enc)
      h = torch.cat(feats, dim=-1)          # [..., in_feat]
      h_flat = h.view(-1, h.shape[-1])
      h_flat = self.input_layer(h_flat)
      for blk in self.blocks:
          h_flat = blk(h_flat)
      out = self.out(h_flat).view(*x.shape[:-1], -1)
      return out