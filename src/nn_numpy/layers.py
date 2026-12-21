from __future__ import annotations
import numpy as np
from .param import Param


class Layer:
    def __init__(self):
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params(self) -> list[Param]:
        return []

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class FullyConnected(Layer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
        dtype=np.float64,
    ):
        super().__init__()
        rng = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / in_features)  # He initialization for ReLU
        self.W = Param(
            rng.normal(0.0, scale, size=(in_features, out_features)).astype(dtype),
            name="W",
            weight_decay=True,
        )
        self.b = Param(
            np.zeros(out_features, dtype=dtype),
            name="b",
            weight_decay=False,
        )
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W.value + self.b.value

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._x is not None
        self.W.grad += self._x.T @ d_out
        self.b.grad += np.sum(d_out, axis=0)
        return d_out @ self.W.value.T

    def params(self) -> list[Param]:
        return [self.W, self.b]


class ReLU(Layer):
    def __init__(self):
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.where(self._mask, x, x.dtype.type(0.0))

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._mask is not None
        return np.where(self._mask, d_out, d_out.dtype.type(0.0))


class Dropout(Layer):
    """Inverted dropout. p is the probability of zeroing an element (matches PyTorch)."""

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None):
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"Dropout probability p must be in [0, 1), got {p}")
        self.p = p
        self.rng = rng if rng is not None else np.random.default_rng()
        self.fixed_mask: np.ndarray | None = None  # Set for deterministic gradcheck / parity
        self._scale_mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._scale_mask = None
            return x
        if self.fixed_mask is not None:
            mask = self.fixed_mask.astype(x.dtype)
        else:
            mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype)
        self._scale_mask = mask / (1.0 - self.p)
        return x * self._scale_mask

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            return d_out
        assert self._scale_mask is not None
        return d_out * self._scale_mask


class BatchNorm1d(Layer):
    """1D Batch Normalization matching PyTorch's training/eval statistics conventions."""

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
        if self.training:
            n = x.shape[0]
            mean = np.mean(x, axis=0)
            x_centered = x - mean
            var = np.mean(x_centered ** 2, axis=0)  # biased variance, matches PyTorch
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = x_centered * inv_std
            out = self.gamma.value * x_hat + self.beta.value

            if self.track_running_stats:
                unbiased_var = var * (n / (n - 1)) if n > 1 else var
                m = self.momentum
                self.running_mean = (1.0 - m) * self.running_mean + m * mean
                self.running_var = (1.0 - m) * self.running_var + m * unbiased_var

            self._cache = (x_hat, inv_std)
            return out
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean) * inv_std
            self._cache = (x_hat, inv_std)
            return self.gamma.value * x_hat + self.beta.value

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std = self._cache

        self.gamma.grad += np.sum(d_out * x_hat, axis=0)
        self.beta.grad += np.sum(d_out, axis=0)

        dx_hat = d_out * self.gamma.value
        if not self.training:
            return dx_hat * inv_std

        n = d_out.shape[0]
        sum_dx_hat = np.sum(dx_hat, axis=0)
        sum_dx_hat_x_hat = np.sum(dx_hat * x_hat, axis=0)
        dx = (inv_std / n) * (n * dx_hat - sum_dx_hat - x_hat * sum_dx_hat_x_hat)
        return dx

    def params(self) -> list[Param]:
        return [self.gamma, self.beta]


class Sequential:
    """Ordered container of layers with unified train/eval/zero_grad helpers."""

    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
        return d_out

    def params(self) -> list[Param]:
        all_params: list[Param] = []
        for layer in self.layers:
            all_params.extend(layer.params())
        return all_params

    def named_params(self) -> list[tuple[str, Param]]:
        named: list[tuple[str, Param]] = []
        for i, layer in enumerate(self.layers):
            lname = f"{i}_{layer.__class__.__name__}"
            for p in layer.params():
                named.append((f"{lname}.{p.name}", p))
        return named

    def zero_grad(self) -> None:
        for p in self.params():
            p.zero_grad()

    def train(self) -> None:
        for layer in self.layers:
            layer.train()

    def eval(self) -> None:
        for layer in self.layers:
            layer.eval()