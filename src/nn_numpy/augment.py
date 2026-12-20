import numpy as np


def random_shift(
    xb: np.ndarray,
    max_shift: int = 2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Vectorized random translation by up to +/- max_shift pixels with edge padding."""
    if max_shift <= 0:
        return xb
    rng = rng if rng is not None else np.random.default_rng()
    n, _, h, w = xb.shape
    p = max_shift

    x_pad = np.pad(xb, ((0, 0), (0, 0), (p, p), (p, p)), mode="edge")
    x_pad_nhwc = x_pad.transpose(0, 2, 3, 1)

    dy = rng.integers(0, 2 * p + 1, size=n)
    dx = rng.integers(0, 2 * p + 1, size=n)

    b_idx = np.arange(n)[:, None, None]
    rows = dy[:, None, None] + np.arange(h)[None, :, None]
    cols = dx[:, None, None] + np.arange(w)[None, None, :]

    shifted = x_pad_nhwc[b_idx, rows, cols]
    return np.ascontiguousarray(shifted.transpose(0, 3, 1, 2))


def random_channel_jitter(
    xb: np.ndarray,
    scale_range: tuple[float, float] = (0.85, 1.15),
    shift_range: tuple[float, float] = (-0.12, 0.12),
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Per-sample, per-channel brightness/contrast jitter."""
    rng = rng if rng is not None else np.random.default_rng()
    n, c = xb.shape[0], xb.shape[1]
    scale = rng.uniform(scale_range[0], scale_range[1], size=(n, c, 1, 1)).astype(xb.dtype)
    shift = rng.uniform(shift_range[0], shift_range[1], size=(n, c, 1, 1)).astype(xb.dtype)
    return xb * scale + shift


def random_cutout(
    xb: np.ndarray,
    patch_size: int = 5,
    p: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Vectorized random square occlusion set to 0 in normalized space."""
    rng = rng if rng is not None else np.random.default_rng()
    n, _, h, w = xb.shape
    apply = (rng.random(n) < p)[:, None, None]

    y0 = rng.integers(0, h - patch_size + 1, size=n)[:, None, None]
    x0 = rng.integers(0, w - patch_size + 1, size=n)[:, None, None]

    ys = np.arange(h)[None, :, None]
    xs = np.arange(w)[None, None, :]
    mask = apply & (ys >= y0) & (ys < y0 + patch_size) & (xs >= x0) & (xs < x0 + patch_size)

    out = xb.copy()
    out[np.broadcast_to(mask[:, None, :, :], xb.shape)] = 0.0
    return out


def augment_gtsrb_batch(
    xb: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.04,
) -> np.ndarray:
    """Fast NumPy augmentation pipeline for (N, 3, 32, 32) batches."""
    out = random_shift(xb, max_shift=2, rng=rng)
    out = random_channel_jitter(out, rng=rng)
    out = random_cutout(out, patch_size=5, p=0.4, rng=rng)
    if noise_std > 0.0:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(out.dtype)
    return out