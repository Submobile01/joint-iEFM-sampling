import torch
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

def visualize_two_sets(
    prior_samples,
    simulated_samples,
    prior_label="Target",
    sim_label="Simulated",
    title_prefix="Target vs Simulated Samples",
    figsize=(4, 4),          # size per subplot
    prior_kwargs=None,
    sim_kwargs=None,
):
    """
    Visualize 2D projections of two n-dim sample sets on consecutive pairs
    of dimensions: (0,1), (1,2), ..., (d-2, d-1).

    prior_samples:     (N, d) torch.Tensor or np.ndarray
    simulated_samples: (N, d) torch.Tensor or np.ndarray
    """

    # ---- defaults for scatter styles ----
    prior_kwargs = prior_kwargs or dict(s=15, alpha=0.6, edgecolors="none")
    sim_kwargs   = sim_kwargs   or dict(s=15, alpha=0.6, edgecolors="none")

    def to_np(x):
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return x

    prior_np = to_np(prior_samples)
    sim_np   = to_np(simulated_samples)

    if prior_np.shape != sim_np.shape:
        raise ValueError(
            f"Shape mismatch: prior {prior_np.shape}, simulated {sim_np.shape}"
        )

    if prior_np.ndim != 2:
        raise ValueError(f"Expected (N, d) arrays; got shape {prior_np.shape}")

    N, d = prior_np.shape


    num_plots = d - 1

    # ---- set up figure with one row of (d-1) subplots ----
    fig, axes = plt.subplots(
        1,
        num_plots,
        figsize=(figsize[0] * num_plots, figsize[1]),
        squeeze=False,
    )
    axes = axes[0]  # since we created 1 row

    for k in range(num_plots):
        i, j = k, k + 1
        ax = axes[k]

        prior_x, prior_y = prior_np[:, i], prior_np[:, j]
        sim_x,   sim_y   = sim_np[:, i],   sim_np[:, j]

        ax.scatter(prior_x, prior_y, label=prior_label, **prior_kwargs)
        ax.scatter(sim_x,   sim_y,   label=sim_label,   **sim_kwargs)

        ax.set_xlabel(f"dim {i}")
        ax.set_ylabel(f"dim {j}")
        ax.set_title(f"{title_prefix} (dims {i}, {j})")
        ax.axis("equal")
        ax.grid(True)

        # only put legend on the first subplot to avoid clutter
        if k == 0:
            ax.legend()

    plt.tight_layout()
    plt.show()


def plot_paths_to_targets(
    traj_list,          # list of length T+1, each [B, d]
    x1_buf,             # [B, d] target samples
    connect_last=True,  # draw a segment from last traj point to x1_buf[i]
    stride_time=1,      # plot every stride_time step to declutter
    cmap_traj="tab20",  # colormap for different trajectories
    alpha_traj=0.6,
    s_start=20, s_end=30, s_target=40,  # scatter sizes
    proj_idx=None,      # NEW: tuple (i, j) to project if d>2 or force projection
):
    """
    Plot trajectories in 2D. If d>2, you MUST provide proj_idx=(i, j).
    If d==2 and proj_idx is None, it uses the native dims.
    Returns: fig, ax
    """
    traj = torch.stack(traj_list, dim=0)      # [T+1, B, d]
    traj = traj[:, :200, :].detach().cpu()
    x1_buf = x1_buf[:200, :].detach().cpu()
    Tp1, B, d = traj.shape

    # Handle projection
    if d == 2 and proj_idx is None:
        i, j = 0, 1
    else:
        if proj_idx is None:
            raise ValueError("For d>2, provide proj_idx=(i, j) to plot a 2D projection.")
        i, j = proj_idx

    # Downsample in time if needed
    traj_ds = traj[::stride_time]            # [T', B, d]
    Tprime = traj_ds.shape[0]

    # Build polylines
    segs, colors = [], []
    for b in range(B):
        pi = traj_ds[:, b, :][:, [i, j]]     # [T', 2]
        segs.append(pi.numpy())
        colors.append(b)

    fig, ax = plt.subplots(figsize=(6, 5))
    lc = LineCollection(segs, cmap=cmap_traj, array=torch.tensor(colors).numpy(),
                        linewidths=1.5, alpha=alpha_traj)
    ax.add_collection(lc)

    # Start / end points of model trajectories
    ax.scatter(traj[0,  :, i], traj[0,  :, j], s=s_start, c="black", label="z0")
    ax.scatter(traj[-1, :, i], traj[-1, :, j], s=s_end,   c="gray",  label="zT (model)")

    # Target buffer points
    ax.scatter(x1_buf[:, i], x1_buf[:, j], s=s_target, c="red", marker="x", label="target buffer")

    # Optional: connect last model point → target buffer
    if connect_last:
        for b in range(B):
            x_last = traj[-1, b, [i, j]]
            x_tar  = x1_buf[b, [i, j]]
            ax.plot([x_last[0], x_tar[0]], [x_last[1], x_tar[1]], color="red", alpha=0.4, linewidth=0.8)

    ax.set_aspect("equal")
    ax.set_xlabel(f"x_{i}")
    ax.set_ylabel(f"x_{j}")
    ax.set_title(f"Trajectories → targets (proj: {i}, {j})")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()
    return fig, ax

def visualize_gmm(mixture_dist, n_samples=1000):
    """
    Visualize 1D or 2D mixtures; automatically figures out what device
    the distribution is on and moves all computations there.
    """
    device = mixture_dist.component_distribution.loc.device
    dtype  = mixture_dist.component_distribution.loc.dtype
    dim    = mixture_dist.event_shape[0]
    if dim > 2:
        raise ValueError("Can only visualize mixtures of dimension 1 or 2")

    # ── draw samples directly on the right device
    x = mixture_dist.sample((n_samples,))        # [n_samples, dim]
    x_np = x.detach().cpu().numpy()

    if dim == 1:
        fig, ax = plt.subplots()
        ax.hist(x_np.squeeze(), bins=50, density=True, alpha=0.5)

        # build evaluation points on the right device
        x_min, x_max = x_np.min(), x_np.max()
        xs = torch.linspace(x_min, x_max, 500, device=device, dtype=dtype).unsqueeze(-1)
        pdf = mixture_dist.log_prob(xs).exp().detach().cpu().numpy()

        ax.plot(xs.cpu().numpy(), pdf, linewidth=2)
        ax.set_xlabel("x"); ax.set_ylabel("density")
        ax.set_title("1D Gaussian Mixture")
        plt.show()

    else:
        fig, ax = plt.subplots()
        ax.scatter(x_np[:, 0], x_np[:, 1], s=10, alpha=0.5)

        # build grid on the correct device
        x0_min, x0_max = x_np[:,0].min(), x_np[:,0].max()
        x1_min, x1_max = x_np[:,1].min(), x_np[:,1].max()
        x0 = torch.linspace(x0_min, x0_max, 100, device=device, dtype=dtype)
        x1 = torch.linspace(x1_min, x1_max, 100, device=device, dtype=dtype)
        X0, X1 = torch.meshgrid(x0, x1, indexing='xy')
        pts = torch.stack([X0.ravel(), X1.ravel()], dim=-1)  # [10000,2]

        Z = mixture_dist.log_prob(pts).exp()                # on device
        Z = Z.reshape(100, 100).detach().cpu().numpy()

        ax.contour(X0.cpu(), X1.cpu(), Z, levels=10)
        ax.set_xlabel("x₁"); ax.set_ylabel("x₂")
        ax.set_title("2D Gaussian Mixture")
        ax.axis('equal')
        plt.show()