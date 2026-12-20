import time
import numpy as np
from .layers import FullyConnected, BatchNorm1d, ReLU, Dropout, Sequential
from .conv import Conv2d, MaxPool2d, BatchNorm2d, Flatten
from .losses import softmax_with_cross_entropy, l2_regularization


def flatten_and_scale(
    X: np.ndarray,
    per_image_norm: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """Flatten (N, 32, 32, 3) uint8 images to (N, 3072) floats with optional per-image norm."""
    Xf = X.reshape(X.shape[0], -1).astype(dtype) / dtype(255.0)
    if per_image_norm:
        img_mean = Xf.mean(axis=1, keepdims=True)
        img_std = Xf.std(axis=1, keepdims=True) + dtype(1e-6)
        Xf = (Xf - img_mean) / img_std
    return Xf


def images_to_nchw(
    X: np.ndarray,
    per_image_norm: bool = True,
    dtype=np.float32,
) -> np.ndarray:
    """Convert (N, 32, 32, 3) uint8 images to (N, 3, 32, 32) floats."""
    X_nchw = np.ascontiguousarray(X.transpose(0, 3, 1, 2)).astype(dtype) / dtype(255.0)
    if per_image_norm:
        mean = X_nchw.mean(axis=(1, 2, 3), keepdims=True)
        std = X_nchw.std(axis=(1, 2, 3), keepdims=True) + dtype(1e-6)
        X_nchw = (X_nchw - mean) / std
    return X_nchw


def fit_standardizer(X_train_flat: np.ndarray, eps: float = 1e-6):
    """Compute per-feature mean and std strictly on the training split."""
    mean = X_train_flat.mean(axis=0, keepdims=True)
    std = X_train_flat.std(axis=0, keepdims=True) + X_train_flat.dtype.type(eps)
    return mean, std


def fit_channel_standardizer(X_train_nchw: np.ndarray, eps: float = 1e-6):
    """Compute per-channel mean and std strictly on the training split: shape (1, C, 1, 1)."""
    mean = X_train_nchw.mean(axis=(0, 2, 3), keepdims=True)
    std = X_train_nchw.std(axis=(0, 2, 3), keepdims=True) + X_train_nchw.dtype.type(eps)
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def build_b1_mlp(
    in_dim: int = 3072,
    hidden_size: int = 100,
    num_classes: int = 43,
    dropout_p: float = 0.15,
    seed: int = 3010,
    dtype=np.float32,
) -> Sequential:
    """FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)."""
    rng = np.random.default_rng(seed)
    return Sequential([
        FullyConnected(in_dim, hidden_size, rng=rng, dtype=dtype),
        BatchNorm1d(hidden_size, dtype=dtype),
        ReLU(),
        Dropout(p=dropout_p, rng=rng),
        FullyConnected(hidden_size, hidden_size, rng=rng, dtype=dtype),
        BatchNorm1d(hidden_size, dtype=dtype),
        ReLU(),
        FullyConnected(hidden_size, num_classes, rng=rng, dtype=dtype),
    ])


def build_b2_cnn(
    num_classes: int = 43,
    seed: int = 3010,
    dtype=np.float32,
) -> Sequential:
    """3-block vectorized NumPy CNN for 32x32 RGB images."""
    rng = np.random.default_rng(seed)
    return Sequential([
        Conv2d(3, 16, kernel_size=3, stride=1, padding=1, rng=rng, dtype=dtype),
        BatchNorm2d(16, dtype=dtype),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),

        Conv2d(16, 32, kernel_size=3, stride=1, padding=1, rng=rng, dtype=dtype),
        BatchNorm2d(32, dtype=dtype),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),

        Conv2d(32, 64, kernel_size=3, stride=1, padding=1, rng=rng, dtype=dtype),
        BatchNorm2d(64, dtype=dtype),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),

        Flatten(),
        Dropout(p=0.25, rng=rng),
        FullyConnected(64 * 4 * 4, 128, rng=rng, dtype=dtype),
        BatchNorm1d(128, dtype=dtype),
        ReLU(),
        Dropout(p=0.20, rng=rng),
        FullyConnected(128, num_classes, rng=rng, dtype=dtype),
    ])


def get_model_state(model: Sequential) -> dict:
    """Snapshot all learnable weights and BatchNorm1d/BatchNorm2d running statistics."""
    state = {
        "params": [p.value.copy() for p in model.params()],
        "bn_stats": [],
    }
    for layer in model.layers:
        if isinstance(layer, (BatchNorm1d, BatchNorm2d)):
            state["bn_stats"].append((
                layer.running_mean.copy(),
                layer.running_var.copy(),
            ))
    return state


def load_model_state(model: Sequential, state: dict) -> None:
    """Restore learnable weights and BatchNorm1d/BatchNorm2d running statistics."""
    for p, val in zip(model.params(), state["params"]):
        p.value[:] = val
    bn_iter = iter(state["bn_stats"])
    for layer in model.layers:
        if isinstance(layer, (BatchNorm1d, BatchNorm2d)):
            r_mean, r_var = next(bn_iter)
            layer.running_mean[:] = r_mean
            layer.running_var[:] = r_var


def evaluate(
    model: Sequential,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Compute average cross-entropy loss and accuracy in eval mode."""
    model.eval()
    n = X.shape[0]
    total_loss = 0.0
    total_correct = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X[start:end]
        yb = y[start:end]
        logits = model.forward(xb)
        loss, _ = softmax_with_cross_entropy(logits, yb)
        total_loss += loss * (end - start)
        total_correct += int(np.sum(np.argmax(logits, axis=1) == yb))

    return total_loss / n, total_correct / n


def train_model(
    model: Sequential,
    optimizer,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 40,
    batch_size: int = 128,
    reg_strength: float = 1e-4,
    scheduler=None,
    seed: int = 3010,
    augment_fn=None,
    verbose: bool = True,
    print_every: int = 5,
) -> dict:
    """Mini-batch training loop with deterministic shuffling, augmentation, and best-val checkpointing."""
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_sec": [],
    }
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n)
        epoch_loss = 0.0
        epoch_correct = 0
        seen = 0

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            if len(idx) == 1:
                continue
            xb = X_train[idx]
            yb = y_train[idx]
            if augment_fn is not None:
                xb = augment_fn(xb, rng)

            model.zero_grad()
            logits = model.forward(xb)
            data_loss, d_logits = softmax_with_cross_entropy(logits, yb)
            reg_loss = l2_regularization(model.params(), reg_strength)
            model.backward(d_logits)
            optimizer.step()

            bs = len(idx)
            epoch_loss += (data_loss + reg_loss) * bs
            epoch_correct += int(np.sum(np.argmax(logits, axis=1) == yb))
            seen += bs

        train_loss = epoch_loss / seen
        train_acc = epoch_correct / seen
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["lr"].append(optimizer.lr)

        msg = f"Epoch {epoch:02d}/{epochs} | lr={optimizer.lr:.5f} | train_loss={train_loss:.4f} acc={train_acc:.4f}"
        if X_val is not None and y_val is not None:
            val_loss, val_acc = evaluate(model, X_val, y_val)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            msg += f" | val_loss={val_loss:.4f} acc={val_acc:.4f}"
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = get_model_state(model)

        ep_sec = time.perf_counter() - ep_t0
        history["epoch_time_sec"].append(ep_sec)
        msg += f" | {ep_sec:.1f}s"

        if scheduler is not None:
            scheduler.step()

        if verbose and (epoch == 1 or epoch % print_every == 0 or epoch == epochs):
            print(msg)

    train_time_sec = time.perf_counter() - t0
    if best_state is not None:
        load_model_state(model, best_state)

    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "train_time_sec": train_time_sec,
    }