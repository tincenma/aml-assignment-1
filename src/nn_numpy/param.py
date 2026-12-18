import numpy as np


class Param:
    """Holds a learnable parameter array and its accumulated gradient."""

    def __init__(self, value: np.ndarray, name: str = "", weight_decay: bool = False):
        self.value = np.asarray(value, dtype=np.float64)
        self.grad = np.zeros_like(self.value)
        self.name = name
        self.weight_decay = weight_decay  # True for weights, False for biases / BN affine params

    def zero_grad(self) -> None:
        self.grad.fill(0.0)