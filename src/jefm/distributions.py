import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from torch.distributions import (
    Categorical,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Distribution,
    constraints
)


class ProductOfMarginals(Distribution):
    """
    Product measure of per‑coordinate marginals of a D‑dimensional GMM,
    guaranteed to live on the same device & dtype as the original mixture.
    """
    arg_constraints = {}
    has_rsample = False
 
    def __init__(self, mixture_dist: MixtureSameFamily):
        comp: MultivariateNormal = mixture_dist.component_distribution
        D = comp.event_shape[0]                # dimensionality

        # infer device & dtype from the MVN means
        device = comp.mean.device
        dtype  = comp.mean.dtype

        # mixture weights π_k
        pi = mixture_dist.mixture_distribution.probs.to(device=device, dtype=dtype)  # [K]
        mu = comp.mean.to(device=device, dtype=dtype)                                # [K, D]
        cov = comp.covariance_matrix.to(device=device, dtype=dtype)                  # [K, D, D]

        # build one 1‑D GMM per coordinate
        self.marginals = []
        for d in range(D):
            self.marginals.append(
                MixtureSameFamily(
                    Categorical(probs=pi),
                    Normal(
                        loc=mu[:, d],
                        scale=cov[:, d, d].clamp(min=1e-6).sqrt()
                    )
                )
            )

        # set up Distribution metadata
        batch_shape = mixture_dist.batch_shape
        event_shape = (D,)
        super().__init__(batch_shape, event_shape)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        # ensure x is on the right device
        x = x.to(self.marginals[0].component_distribution.loc.device)
        total = 0
        for d, m in enumerate(self.marginals):
            total = total + m.log_prob(x[..., d])
        return total

    def sample(self, sample_shape=torch.Size()) -> torch.Tensor:
        # each marginal.sample is on the correct device already
        samples = [m.sample(sample_shape) for m in self.marginals]
        # stack into shape sample_shape + batch_shape + (D,)
        return torch.stack(samples, dim=-1)
    
    
    def visualize2d(self, n=200, nsig=4.0):
        """
        Visualize the product of marginals q(x) = ∏ q_d(x_d).
        Bounds (xlim, ylim) are chosen adaptively from the mixture means & scales.

        nsig : float
            Number of standard deviations for the visualization range.
        """

        # device / dtype
        device = self.marginals[0].component_distribution.loc.device
        dtype  = self.marginals[0].component_distribution.loc.dtype

        # --------------------------------------------
        # 1. Compute adaptive bounds for each dimension
        # --------------------------------------------
        # Each marginal is MixtureSameFamily(Categorical, Normal)
        # So we can access its base distribution.
        m0 = self.marginals[0].component_distribution  # Normal(loc: [K], scale: [K])
        m1 = self.marginals[1].component_distribution

        # For dim 0:
        loc0  = m0.loc            # shape [K]
        scale0 = m0.scale         # shape [K]
        x0_min = (loc0 - nsig * scale0).min().item()
        x0_max = (loc0 + nsig * scale0).max().item()

        # For dim 1:
        loc1  = m1.loc
        scale1 = m1.scale
        x1_min = (loc1 - nsig * scale1).min().item()
        x1_max = (loc1 + nsig * scale1).max().item()

        # ------------------------------------------------
        # 2. Build meshgrid on the correct device / dtype
        # ------------------------------------------------
        xs = torch.linspace(x0_min, x0_max, n, device=device, dtype=dtype)
        ys = torch.linspace(x1_min, x1_max, n, device=device, dtype=dtype)
        X, Y = torch.meshgrid(xs, ys, indexing='xy')
        pts = torch.stack([X.ravel(), Y.ravel()], dim=-1)

        # --------------------------------------------
        # 3. Evaluate log_prob on the whole grid
        # --------------------------------------------
        with torch.no_grad():
            Z = self.log_prob(pts).exp()

        Z = Z.reshape(n, n).cpu().numpy()
        X_np = X.cpu().numpy()
        Y_np = Y.cpu().numpy()



        plt.figure()
        plt.contourf(X_np, Y_np, Z, levels=50)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title(f'Product of Marginals Density (±{nsig}σ adaptive)')
        plt.colorbar(label='q(x, y)')
        plt.show()


def construct_gaussian_mixture(
    dim: int,
    num_modes: int,
    var_size: float = 0.1,
    loc_var: float = 1.0,
    loc_mean: torch.Tensor = None,
    *,
    weights: torch.Tensor = None,
    means: torch.Tensor = None,
    covariances: torch.Tensor = None,
    device: torch.device = 'cpu',
    dtype: torch.dtype = torch.get_default_dtype()
):
    if loc_mean is None:
        loc_mean = torch.zeros(dim, device=device, dtype=dtype)
    # 1) build / move parameters
    if weights is None:
        weights = torch.ones(num_modes, device=device, dtype=dtype) / num_modes
    else:
        weights = weights.to(device=device, dtype=dtype)

    if means is None:
        means = torch.randn(num_modes, dim, device=device, dtype=dtype) * loc_var + loc_mean
    else:
        means = means.to(device=device, dtype=dtype)

    if covariances is None:
        covariances = torch.stack([
            torch.eye(dim, device=device, dtype=dtype) * var_size
            for _ in range(num_modes)
        ], dim=0)
    else:
        covariances = covariances.to(device=device, dtype=dtype)

    # 2) assemble the D‑dimensional GMM
    mixture_dist = MixtureSameFamily(
        mixture_distribution=Categorical(probs=weights),
        component_distribution=MultivariateNormal(
            loc=means,
            covariance_matrix=covariances
        )
    )
    log_density = mixture_dist.log_prob

    # 3) build the product‑of‑marginals distribution (same device & dtype)
    product_dist = ProductOfMarginals(mixture_dist)

    return mixture_dist





def inspect_gmm(mixture_dist):
    cat = mixture_dist.mixture_distribution
    mvn = mixture_dist.component_distribution

    K = cat.probs.shape[-1]
    D = mvn.event_shape[0]

    means = mvn.loc                     # [K, D] on device
    try:
        covs = mvn.covariance_matrix    # [K, D, D]
    except AttributeError:
        L    = mvn.scale_tril           # [K, D, D]
        covs = L @ L.transpose(-1, -2)

    return K, means, covs

