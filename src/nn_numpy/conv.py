from __future__ import annotations
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .param import Param
from .layers import Layer


def _to_pair(v: int | tuple[int, int]) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else v


def im2col(
    x: np.ndarray,
    kh: int,
    kw: int,
    stride: int = 1,
    padding: int = 0,
) -> tuple[np.ndarray, int, int]:
    """
    Vectorized im2col for NCHW input x of shape (N, C, H, W).
    Returns:
        cols: (N * H_out * W_out, C * kh * kw)
        h_out, w_out: spatial dimensions of the convolution output
    """
    n, c, h, w = x.shape
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1

    if padding > 0:
        x_pad = np.pad(
            x,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        x_pad = x

    # Strided view of all patches: (N, C, H_p - kh + 1, W_p - kw + 1, kh, kw)
    windows = sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    windows = windows[:, :, ::stride, ::stride, :, :]  # (N, C, H_out, W_out, kh, kw)

    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c * kh * kw)
    return cols, h_out, w_out


def col2im(
    d_cols: np.ndarray,
    x_shape: tuple[int, int, int, int],
    kh: int,
    kw: int,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """
    Inverse of im2col: scatters patch gradients back to NCHW tensor of shape x_shape.
    Loops only over the small kernel grid (kh x kw), never over pixels or batch.
    """
    n, c, h, w = x_shape
    h_p = h + 2 * padding
    w_p = w + 2 * padding
    h_out = (h_p - kh) // stride + 1
    w_out = (w_p - kw) // stride + 1

    d_patches = d_cols.reshape(n, h_out, w_out, c, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    dx_pad = np.zeros((n, c, h_p, w_p), dtype=d_cols.dtype)

    for ky in range(kh):
        y_end = ky + stride * h_out
        for kx in range(kw):
            x_end = kx + stride * w_out
            dx_pad[:, :, ky:y_end:stride, kx:x_end:stride] += d_patches[:, :, :, :, ky, kx]

    if padding > 0:
        return dx_pad[:, :, padding:-padding, padding:-padding]
    return dx_pad


class Conv2d(Layer):
    """2D Convolution (cross-correlation, matching PyTorch) on NCHW tensors."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        rng: np.random.Generator | None = None,
        dtype=np.float64,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = _to_pair(kernel_size)
        self.stride = stride
        self.padding = padding

        rng = rng if rng is not None else np.random.default_rng()
        fan_in = in_channels * self.kh * self.kw
        scale = np.sqrt(2.0 / fan_in)  # He initialization for ReLU

        self.W = Param(
            rng.normal(0.0, scale, size=(out_channels, in_channels, self.kh, self.kw)).astype(dtype),
            name="W",
            weight_decay=True,
        )
        self.b = Param(
            np.zeros(out_channels, dtype=dtype),
            name="b",
            weight_decay=False,
        )
        self._cache: tuple[np.ndarray, tuple[int, int, int, int]] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        cols, h_out, w_out = im2col(x, self.kh, self.kw, self.stride, self.padding)
        w_col = self.W.value.reshape(self.out_channels, -1)  # (C_out, C_in * kh * kw)

        out_2d = cols @ w_col.T + self.b.value  # (N * H_out * W_out, C_out)
        out = out_2d.reshape(n, h_out, w_out, self.out_channels).transpose(0, 3, 1, 2)

        self._cache = (cols, x.shape)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        cols, x_shape = self._cache

        self.b.grad += np.sum(d_out, axis=(0, 2, 3))

        d_out_2d = d_out.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
        dW_col = d_out_2d.T @ cols
        self.W.grad += dW_col.reshape(self.W.value.shape)

        w_col = self.W.value.reshape(self.out_channels, -1)
        d_cols = d_out_2d @ w_col

        return col2im(d_cols, x_shape, self.kh, self.kw, self.stride, self.padding)

    def params(self) -> list[Param]:
        return [self.W, self.b]


class MaxPool2d(Layer):
    """2D Max Pooling on NCHW tensors with fast non-overlapping path and general fallback."""

    def __init__(self, kernel_size: int = 2, stride: int | None = None):
        super().__init__()
        self.kh, self.kw = _to_pair(kernel_size)
        self.stride = self.kh if stride is None else stride
        self._cache: tuple | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        fast_path = (
            self.kh == self.kw == self.stride
            and h % self.kh == 0
            and w % self.kw == 0
        )

        if fast_path:
            h_out, w_out = h // self.kh, w // self.kw
            blocks = (
                x.reshape(n, c, h_out, self.kh, w_out, self.kw)
                .transpose(0, 1, 2, 4, 3, 5)
                .reshape(n, c, h_out, w_out, self.kh * self.kw)
            )
            argmax = np.argmax(blocks, axis=-1)
            out = np.take_along_axis(blocks, argmax[..., None], axis=-1)[..., 0]
            self._cache = (True, x.shape, argmax)
            return out

        h_out = (h - self.kh) // self.stride + 1
        w_out = (w - self.kw) // self.stride + 1
        windows = sliding_window_view(x, (self.kh, self.kw), axis=(2, 3))
        windows = windows[:, :, ::self.stride, ::self.stride, :, :]
        flat_win = windows.reshape(n, c, h_out, w_out, self.kh * self.kw)

        argmax = np.argmax(flat_win, axis=-1)
        out = np.take_along_axis(flat_win, argmax[..., None], axis=-1)[..., 0]
        self._cache = (False, x.shape, argmax)
        return out

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        fast_path, x_shape, argmax = self._cache
        n, c, h, w = x_shape
        h_out, w_out = d_out.shape[2], d_out.shape[3]

        d_flat = np.zeros((n, c, h_out, w_out, self.kh * self.kw), dtype=d_out.dtype)
        np.put_along_axis(d_flat, argmax[..., None], d_out[..., None], axis=-1)

        if fast_path:
            return (
                d_flat.reshape(n, c, h_out, w_out, self.kh, self.kw)
                .transpose(0, 1, 2, 4, 3, 5)
                .reshape(n, c, h, w)
            )

        d_patches = d_flat.reshape(n, c, h_out, w_out, self.kh, self.kw)
        dx = np.zeros(x_shape, dtype=d_out.dtype)
        s = self.stride
        for ky in range(self.kh):
            y_end = ky + s * h_out
            for kx in range(self.kw):
                x_end = kx + s * w_out
                dx[:, :, ky:y_end:s, kx:x_end:s] += d_patches[:, :, :, :, ky, kx]
        return dx


class BatchNorm2d(Layer):
    """2D Batch Normalization over (N, H, W) per channel C, matching PyTorch conventions."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        dtype=np.float64,
    ):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = Param(np.ones(num_features, dtype=dtype), name="gamma", weight_decay=False)
        self.beta = Param(np.zeros(num_features, dtype=dtype), name="beta", weight_decay=False)

        self.running_mean = np.zeros(num_features, dtype=dtype)
        self.running_var = np.ones(num_features, dtype=dtype)
        self.track_running_stats = True
        self._cache: tuple[np.ndarray, np.ndarray] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        gamma = self.gamma.value.reshape(1, -1, 1, 1)
        beta = self.beta.value.reshape(1, -1, 1, 1)

        if self.training:
            m_elem = x.shape[0] * x.shape[2] * x.shape[3]
            mean = np.mean(x, axis=(0, 2, 3), keepdims=True)
            x_centered = x - mean
            var = np.mean(x_centered ** 2, axis=(0, 2, 3), keepdims=True)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = x_centered * inv_std
            out = gamma * x_hat + beta

            if self.track_running_stats:
                unbiased_var = var * (m_elem / (m_elem - 1)) if m_elem > 1 else var
                mom = self.momentum
                self.running_mean = (1.0 - mom) * self.running_mean + mom * mean.reshape(-1)
                self.running_var = (1.0 - mom) * self.running_var + mom * unbiased_var.reshape(-1)

            self._cache = (x_hat, inv_std)
            return out
        else:
            r_mean = self.running_mean.reshape(1, -1, 1, 1)
            r_var = self.running_var.reshape(1, -1, 1, 1)
            inv_std = 1.0 / np.sqrt(r_var + self.eps)
            x_hat = (x - r_mean) * inv_std
            self._cache = (x_hat, inv_std)
            return gamma * x_hat + beta

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std = self._cache
        gamma = self.gamma.value.reshape(1, -1, 1, 1)

        self.gamma.grad += np.sum(d_out * x_hat, axis=(0, 2, 3))
        self.beta.grad += np.sum(d_out, axis=(0, 2, 3))

        dx_hat = d_out * gamma
        if not self.training:
            return dx_hat * inv_std

        m_elem = d_out.shape[0] * d_out.shape[2] * d_out.shape[3]
        sum_dx_hat = np.sum(dx_hat, axis=(0, 2, 3), keepdims=True)
        sum_dx_hat_x_hat = np.sum(dx_hat * x_hat, axis=(0, 2, 3), keepdims=True)
        return (inv_std / m_elem) * (m_elem * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_x_hat)

    def params(self) -> list[Param]:
        return [self.gamma, self.beta]


class Flatten(Layer):
    """Flattens (N, C, H, W) -> (N, C*H*W) and restores shape on backward."""

    def __init__(self):
        super().__init__()
        self._orig_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._orig_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._orig_shape is not None
        return d_out.reshape(self._orig_shape)