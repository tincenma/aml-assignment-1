import numpy as np


class Param:
    """Holds a learnable parameter array and its accumulated gradient."""

    def __init__(self, value: np.ndarray, name: str = "", weight_decay: bool = False):
        arr = np.asarray(value)
        if not np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float64)
        self.value = arr
        self.grad = np.zeros_like(self.value)
        self.name = name
        self.weight_decay = weight_decay

    def zero_grad(self) -> None:
        self.grad.fill(0.0)