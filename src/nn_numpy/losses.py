import numpy as np
from .param import Param


def softmax_with_cross_entropy(
    logits: np.ndarray, targets: np.ndarray
) -> tuple[float, np.ndarray]:
    """
    Numerically stable softmax + mean cross-entropy loss.
    logits:  (N, C)
    targets: (N,) integer class indices in [0, C-1]
    Returns: (scalar_loss, d_logits)
    """
    n = logits.shape[0]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    sum_exp = np.sum(exp_scores, axis=1, keepdims=True)

    log_probs = shifted - np.log(sum_exp)
    probs = exp_scores / sum_exp

    loss = float(-np.mean(log_probs[np.arange(n), targets]))

    d_logits = probs.copy()
    d_logits[np.arange(n), targets] -= 1.0
    d_logits /= n
    return loss, d_logits


def l2_regularization(params: list[Param], reg_strength: float) -> float:
    """
    Adds 0.5 * reg_strength * ||W||_2^2 to the loss and accumulates
    reg_strength * W into W.grad for all params with weight_decay=True.
    """
    if reg_strength == 0.0:
        return 0.0
    reg_loss = 0.0
    for p in params:
        if p.weight_decay:
            reg_loss += 0.5 * reg_strength * float(np.sum(p.value ** 2))
            p.grad += reg_strength * p.value
    return reg_loss