from jefm.distributions import construct_gaussian_mixture, ProductOfMarginals
from jefm.plotting import visualize_gmm, visualize_m_samples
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


def main():
    gm = construct_gaussian_mixture(3,5)
    gm_mf = ProductOfMarginals(gm)
    samples1 = gm.sample([100])
    samples2 = gm_mf.sample([100])
    visualize_m_samples([samples1,samples2, samples2], ["GMM", "GMM_MF", "GMM_MF_copy"], "GMM vs MF approx")


if __name__ == "__main__":
    main()
