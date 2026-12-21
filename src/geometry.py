from __future__ import annotations
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn


class ReLUMLP(nn.Module):
    """Fully connected ReLU MLP for 2D binary classification (single scalar logit)."""

    def __init__(self, hidden_widths: list[int], in_dim: int = 2):
        super().__init__()
        self.hidden_widths = list(hidden_widths)
        layers = []
        prev = in_dim
        for w in self.hidden_widths:
            layers.append(nn.Linear(prev, w))
            prev = w
        self.hidden_layers = nn.ModuleList(layers)
        self.out_layer = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.hidden_layers:
            h = torch.relu(layer(h))
        return self.out_layer(h).squeeze(-1)

    @torch.no_grad()
    def forward_with_patterns(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """
        Return:
            logits:   (N,) float64 array of raw network outputs
            patterns: (N, total_hidden_units) bool array of ReLU activation states (pre_act > 0)
        """
        self.eval()
        h = x
        masks = []
        for layer in self.hidden_layers:
            pre = layer(h)
            masks.append((pre > 0).cpu().numpy())
            h = torch.relu(pre)
        logits = self.out_layer(h).squeeze(-1).cpu().numpy()
        patterns = np.concatenate(masks, axis=1)
        return logits, patterns


def load_moons_data(seed: int = 3010, n_samples: int = 1000, noise: float = 0.2):
    """Generate make_moons with exact variant seed and an 80/20 stratified split."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    X = X.astype(np.float64)
    y = y.astype(np.float64)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    return X, y, X_tr, X_va, y_tr, y_va


def make_grid(X: np.ndarray, resolution: int = 400, margin: float = 0.5):
    """Create a 400 x 400 grid covering the make_moons plane."""
    x1_min, x1_max = float(X[:, 0].min() - margin), float(X[:, 0].max() + margin)
    x2_min, x2_max = float(X[:, 1].min() - margin), float(X[:, 1].max() + margin)
    xs = np.linspace(x1_min, x1_max, resolution, dtype=np.float64)
    ys = np.linspace(x2_min, x2_max, resolution, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    extent = (x1_min, x1_max, x2_min, x2_max)
    return xx, yy, grid_points, extent


def count_regions_on_grid(
    model: ReLUMLP,
    grid_points: np.ndarray,
    resolution: int = 400,
) -> dict:
    """
    Evaluate model on the 400 x 400 grid, bit-pack activation patterns, and count unique linear regions.
    """
    x_t = torch.from_numpy(grid_points)
    logits, patterns_bool = model.forward_with_patterns(x_t)

    # Bit-pack boolean patterns so np.unique runs in milliseconds even for width 128
    packed = np.packbits(patterns_bool, axis=1)
    packed_c = np.ascontiguousarray(packed)
    row_view = packed_c.view(np.dtype((np.void, packed_c.shape[1]))).ravel()

    _, first_idx, inverse, counts = np.unique(
        row_view, return_index=True, return_inverse=True, return_counts=True
    )
    return {
        "n_regions": int(len(first_idx)),
        "region_map": inverse.reshape(resolution, resolution),
        "logits_grid": logits.reshape(resolution, resolution),
        "first_idx": first_idx,
        "counts": counts,
        "patterns_bool": patterns_bool,
    }


def theoretical_region_bound_2d(hidden_widths: list[int]) -> int:
    """
    Exact Zaslavsky upper bound for 1 hidden layer in R^2: 1 + W + W(W-1)/2.
    Montufar et al. (2014) lower bound on max regions for L>=2 layers in R^2:
        prod_{l=1}^{L-1} floor(W_l / 2)^2 * (1 + W_L + W_L(W_L-1)/2).
    """
    if len(hidden_widths) == 1:
        w = hidden_widths[0]
        return 1 + w + w * (w - 1) // 2
    factor = 1
    for w in hidden_widths[:-1]:
        factor *= (w // 2) ** 2
    w_last = hidden_widths[-1]
    return factor * (1 + w_last + w_last * (w_last - 1) // 2)


def train_and_track_regions(
    hidden_widths: list[int],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    grid_points: np.ndarray,
    epochs: int = 200,
    lr: float = 1e-2,
    batch_size: int = 64,
    track_epochs: tuple[int, ...] = (0, 1, 5, 20, 200),
    seed: int = 3010,
    resolution: int = 400,
) -> dict:
    """Train a float64 ReLU MLP on make_moons and record linear region counts at checkpoint epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = ReLUMLP(hidden_widths).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    X_va_t = torch.from_numpy(X_va)
    y_va_t = torch.from_numpy(y_va)

    track_set = set(track_epochs) | {epochs}
    region_counts: dict[int, int] = {}
    val_accs: dict[int, float] = {}

    def record(ep: int):
        info = count_regions_on_grid(model, grid_points, resolution=resolution)
        region_counts[ep] = info["n_regions"]
        with torch.no_grad():
            model.eval()
            va_preds = (model(X_va_t) > 0).double()
            val_accs[ep] = float((va_preds == y_va_t).double().mean().item())
        return info

    t0 = time.perf_counter()
    if 0 in track_set:
        record(0)

    n = len(X_tr)
    final_info = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()

        if ep in track_set:
            info = record(ep)
            if ep == epochs:
                final_info = info

    train_time = time.perf_counter() - t0
    with torch.no_grad():
        model.eval()
        train_acc = float(((model(X_tr_t) > 0).double() == y_tr_t).double().mean().item())
        val_acc = val_accs[epochs]

    n_params = sum(p.numel() for p in model.parameters())
    return {
        "name": "x".join(map(str, hidden_widths)) if len(hidden_widths) > 1 else f"1x{hidden_widths[0]}",
        "hidden_widths": hidden_widths,
        "model": model,
        "n_params": n_params,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "train_time_sec": train_time,
        "region_counts": region_counts,
        "val_accs": val_accs,
        "final_grid_info": final_info,
    }


def compute_affine_map(model: ReLUMLP, pattern_bool: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Analytically compute the exact affine map f(x) = a^T x + c for a fixed hidden activation pattern.
    """
    A = np.eye(2, dtype=np.float64)
    c = np.zeros(2, dtype=np.float64)

    offset = 0
    for layer, width in zip(model.hidden_layers, model.hidden_widths):
        W = layer.weight.detach().cpu().numpy().astype(np.float64)  # (width, prev)
        b = layer.bias.detach().cpu().numpy().astype(np.float64)    # (width,)
        mask = pattern_bool[offset:offset + width].astype(np.float64)
        offset += width

        A = (mask[:, None]) * (W @ A)
        c = mask * (W @ c + b)

    W_out = model.out_layer.weight.detach().cpu().numpy().astype(np.float64)  # (1, prev)
    b_out = float(model.out_layer.bias.detach().cpu().numpy().astype(np.float64)[0])

    a = (W_out @ A).ravel()
    c_out = float((W_out @ c)[0] + b_out)
    return a, c_out


def verify_one_region_affine_map(
    model: ReLUMLP,
    grid_points: np.ndarray,
    grid_info: dict,
    min_pixels: int = 200,
) -> dict:
    """
    Pick a well-populated non-flat interior region, derive its affine map f(x) = a^T x + c from
    the weights and activation pattern, and verify against the network output on every grid point in it.
    """
    region_map_flat = grid_info["region_map"].ravel()
    logits_flat = grid_info["logits_grid"].ravel()
    counts = grid_info["counts"]
    first_idx = grid_info["first_idx"]
    patterns_bool = grid_info["patterns_bool"]

    # Sort regions by size descending, preferring a non-flat region (||a|| > 1e-3) near the decision boundary
    order = np.argsort(counts)[::-1]
    chosen_id = None
    best_score = -1.0

    for rid in order:
        if counts[rid] < min_pixels and chosen_id is not None:
            break
        pat = patterns_bool[first_idx[rid]]
        a, c = compute_affine_map(model, pat)
        slope_norm = float(np.linalg.norm(a))
        if slope_norm < 1e-3:
            continue
        pts_mask = region_map_flat == rid
        # Prefer interior regions that straddle or sit near the decision boundary (|mean logit| small)
        mean_abs_logit = float(np.mean(np.abs(logits_flat[pts_mask])))
        score = float(counts[rid]) / (1.0 + mean_abs_logit)
        if score > best_score:
            best_score = score
            chosen_id = int(rid)

    assert chosen_id is not None, "Could not find a non-flat region."
    pts_mask = region_map_flat == chosen_id
    pts = grid_points[pts_mask]
    net_out = logits_flat[pts_mask]

    pattern = patterns_bool[first_idx[chosen_id]]
    a, c = compute_affine_map(model, pattern)
    affine_out = pts @ a + c
    max_abs_err = float(np.max(np.abs(affine_out - net_out)))

    return {
        "region_id": chosen_id,
        "n_grid_points": int(pts.shape[0]),
        "active_units": int(pattern.sum()),
        "total_units": int(pattern.size),
        "pattern_str": "".join("1" if bit else "0" for bit in pattern),
        "a": a,
        "c": c,
        "max_abs_err": max_abs_err,
        "sample_points": pts[:5],
        "sample_net_out": net_out[:5],
        "sample_affine_out": affine_out[:5],
    }


def _region_edges(region_map: np.ndarray) -> np.ndarray:
    """Boolean mask of pixel borders where neighboring grid cells have different activation patterns."""
    edges = np.zeros(region_map.shape, dtype=bool)
    edges[:-1, :] |= region_map[:-1, :] != region_map[1:, :]
    edges[:, :-1] |= region_map[:, :-1] != region_map[:, 1:]
    return edges


def plot_region_partitions(
    results: list[dict],
    X: np.ndarray,
    y: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    extent: tuple[float, float, float, float],
    seed: int = 3010,
) -> None:
    """Plot a 2x2 figure coloring the 400x400 plane by linear region with decision boundary & data."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))

    for ax, res in zip(axes.ravel(), results):
        info = res["final_grid_info"]
        rmap = info["region_map"]
        n_reg = info["n_regions"]

        # Permute region IDs so adjacent polytopes get distinct colors
        perm = rng.permutation(n_reg)
        colored = perm[rmap]

        ax.imshow(
            colored,
            origin="lower",
            extent=extent,
            cmap="tab20" if n_reg <= 20 else "turbo",
            alpha=0.55,
            interpolation="nearest",
            aspect="auto",
        )

        # Draw crisp region boundary lines
        edges = _region_edges(rmap)
        edge_rgba = np.zeros((*edges.shape, 4), dtype=np.float32)
        edge_rgba[edges] = [0.1, 0.1, 0.1, 0.45]
        ax.imshow(edge_rgba, origin="lower", extent=extent, interpolation="nearest", aspect="auto")

        # Decision boundary (logit = 0)
        ax.contour(xx, yy, info["logits_grid"], levels=[0.0], colors="black", linewidths=2.0)

        # Subsample points slightly for clarity
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, c="#1f77b4", edgecolors="white", linewidths=0.3, label="Class 0")
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, c="#d62728", edgecolors="white", linewidths=0.3, label="Class 1")

        label_arch = f"1 hidden layer (W={res['hidden_widths'][0]})" if len(res["hidden_widths"]) == 1 else f"2 hidden layers ({res['hidden_widths'][0]}→{res['hidden_widths'][1]})"
        ax.set_title(
            f"{label_arch} | {n_reg} regions | Val Acc = {res['val_acc']*100:.1f}%",
            fontsize=11,
        )
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    fig.suptitle("Part B4: Linear Regions on 400×400 Grid (make_moons, s=3010)", fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_region_evolution(
    results: list[dict],
    track_epochs: tuple[int, ...] = (0, 1, 5, 20, 200),
) -> pd.DataFrame:
    """Plot linear region counts at checkpoint epochs (linear & log scale) and return summary table."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x_pos = np.arange(len(track_epochs))
    x_labels = [str(e) for e in track_epochs]

    rows = []
    for res in results:
        counts = [res["region_counts"][e] for e in track_epochs]
        arch = f"1×{res['hidden_widths'][0]}" if len(res["hidden_widths"]) == 1 else f"2×{res['hidden_widths'][0]} (16→16)"
        axes[0].plot(x_pos, counts, marker="o", linewidth=2, label=f"{arch} ({res['n_params']} params)")
        axes[1].plot(x_pos, counts, marker="o", linewidth=2, label=f"{arch} ({res['n_params']} params)")

        row = {
            "Architecture": arch,
            "Hidden Units": sum(res["hidden_widths"]),
            "Params": res["n_params"],
            "Val Acc (%)": round(res["val_acc"] * 100, 2),
            "2D Theory Bound": theoretical_region_bound_2d(res["hidden_widths"]),
        }
        for e in track_epochs:
            row[f"Ep {e}"] = res["region_counts"][e]
        rows.append(row)

    for ax, scale, title in [
        (axes[0], "linear", "Linear Regions During Training (Linear Scale)"),
        (axes[1], "log", "Linear Regions During Training (Log Scale)"),
    ]:
        ax.set_yscale(scale)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Training Epoch")
        ax.set_ylabel("Number of Linear Regions (400×400 Grid)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend()

    plt.tight_layout()
    plt.show()
    return pd.DataFrame(rows)


def plot_verified_region(
    res: dict,
    verification: dict,
    X: np.ndarray,
    y: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    extent: tuple[float, float, float, float],
) -> None:
    """Highlight the chosen linear region polytope and display its verified affine map."""
    info = res["final_grid_info"]
    rmap = info["region_map"]
    edges = _region_edges(rmap)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    bg = np.zeros((*rmap.shape, 4), dtype=np.float32)
    bg[edges] = [0.2, 0.2, 0.2, 0.35]
    bg[rmap == verification["region_id"]] = [1.0, 0.82, 0.15, 0.85]  # highlight chosen polytope in gold

    ax.imshow(bg, origin="lower", extent=extent, interpolation="nearest", aspect="auto")
    ax.contour(xx, yy, info["logits_grid"], levels=[0.0], colors="black", linewidths=1.8)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, c="#1f77b4", alpha=0.65, label="Class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, c="#d62728", alpha=0.65, label="Class 1")

    a, c = verification["a"], verification["c"]
    ax.set_title(
        f"Verified Region #{verification['region_id']} ({res['name']} MLP, {verification['n_grid_points']} grid pts)\n"
        f"$f(x) = {a[0]:+.4f}x_1 {a[1]:+.4f}x_2 {c:+.4f}$ | max |diff| = {verification['max_abs_err']:.2e}",
        fontsize=10.5,
    )
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()