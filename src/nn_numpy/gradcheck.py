import numpy as np
from .layers import Layer, Sequential, BatchNorm1d
from .conv import BatchNorm2d
from .losses import softmax_with_cross_entropy, l2_regularization


def relative_error(
    analytic: np.ndarray,
    numeric: np.ndarray,
    zero_thresh: float = 1e-7,
) -> tuple[float, float]:
    """
    Returns (max_rel_err_nonzero, max_abs_err).
    Relative error is computed only where max(|analytic|, |numeric|) > zero_thresh.
    """
    abs_diff = np.abs(analytic - numeric)
    max_abs = float(np.max(abs_diff))
    denom = np.maximum(np.abs(analytic), np.abs(numeric))
    mask = denom > zero_thresh
    if not np.any(mask):
        return 0.0, max_abs
    rel = abs_diff[mask] / (np.abs(analytic[mask]) + np.abs(numeric[mask]))
    return float(np.max(rel)), max_abs


def numerical_gradient_array(fn, arr: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference gradient of scalar function fn() w.r.t. every entry of arr."""
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = arr[idx]

        arr[idx] = orig + h
        f_pos = float(fn())

        arr[idx] = orig - h
        f_neg = float(fn())

        arr[idx] = orig
        grad[idx] = (f_pos - f_neg) / (2.0 * h)
        it.iternext()
    return grad


def check_layer(
    layer: Layer,
    x: np.ndarray,
    rng: np.random.Generator,
    h: float = 1e-6,
    tol: float = 1e-5,
) -> dict[str, tuple[float, float]]:
    """Gradient-check a single layer w.r.t. its input x and all its Params."""
    x = x.astype(np.float64, copy=True)
    if isinstance(layer, (BatchNorm1d, BatchNorm2d)):
        layer.track_running_stats = False

    # Analytic pass
    for p in layer.params():
        p.zero_grad()
    out = layer.forward(x)
    d_out = rng.normal(size=out.shape).astype(np.float64)
    dx_analytic = layer.backward(d_out)
    param_grads_analytic = {p.name: p.grad.copy() for p in layer.params()}

    def scalar_loss():
        return np.sum(layer.forward(x) * d_out)

    results = {}
    dx_num = numerical_gradient_array(scalar_loss, x, h=h)
    results["input"] = relative_error(dx_analytic, dx_num)

    for p in layer.params():
        dp_num = numerical_gradient_array(scalar_loss, p.value, h=h)
        results[p.name] = relative_error(param_grads_analytic[p.name], dp_num)

    if isinstance(layer, (BatchNorm1d, BatchNorm2d)):
        layer.track_running_stats = True

    for name, (rel_err, abs_err) in results.items():
        assert rel_err < tol, f"{layer.__class__.__name__}.{name} failed: rel_err={rel_err:.2e}"
    return results


def check_model(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
    reg_strength: float = 1e-3,
    h: float = 1e-6,
    tol: float = 1e-5,
) -> dict[str, dict[str, float]]:
    """Gradient-check every parameter of a full Sequential model + softmax CE + L2."""
    x = x.astype(np.float64, copy=True)

    # Freeze running stats during finite-difference perturbations
    bn_layers = [l for l in model.layers if isinstance(l, (BatchNorm1d, BatchNorm2d))]
    for bn in bn_layers:
        bn.track_running_stats = False

    model.zero_grad()
    logits = model.forward(x)
    loss, d_logits = softmax_with_cross_entropy(logits, y)
    loss += l2_regularization(model.params(), reg_strength)
    model.backward(d_logits)
    analytic_grads = {name: p.grad.copy() for name, p in model.named_params()}

    def total_loss():
        out = model.forward(x)
        data_loss, _ = softmax_with_cross_entropy(out, y)
        reg = 0.5 * reg_strength * sum(
            float(np.sum(p.value ** 2)) for p in model.params() if p.weight_decay
        )
        return data_loss + reg

    report = {}
    for name, p in model.named_params():
        num_grad = numerical_gradient_array(total_loss, p.value, h=h)
        rel_err, abs_err = relative_error(analytic_grads[name], num_grad)
        grad_max = float(np.max(np.abs(analytic_grads[name])))
        report[name] = {
            "rel_err": rel_err,
            "abs_err": abs_err,
            "max_abs_grad": grad_max,
        }
        assert rel_err < tol, f"Model param {name} failed: rel_err={rel_err:.2e}"

    for bn in bn_layers:
        bn.track_running_stats = True

    return report

def run_b1_gradchecks(seed: int = 3010) -> None:
    from .layers import FullyConnected, ReLU, Dropout, BatchNorm1d, Sequential

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(6, 8))
    x_relu = np.where(np.abs(x) < 0.1, np.sign(x + 1e-9) * 0.2, x)

    print("FC:", check_layer(FullyConnected(8, 5, rng=rng), x, rng))
    print("ReLU:", check_layer(ReLU(), x_relu, rng))

    drop = Dropout(p=0.3, rng=rng)
    drop.fixed_mask = (rng.random(x.shape) >= 0.3).astype(np.float64)
    print("Dropout:", check_layer(drop, x, rng))

    print("BN1d (train):", check_layer(BatchNorm1d(8), x, rng))

    # Softmax + Cross-Entropy
    logits = rng.normal(size=(6, 5))
    targets = rng.integers(0, 5, size=(6,))
    _, d_logits = softmax_with_cross_entropy(logits, targets)
    num_dl = numerical_gradient_array(
        lambda: softmax_with_cross_entropy(logits, targets)[0], logits
    )
    rel_ce, abs_ce = relative_error(d_logits, num_dl)
    assert rel_ce < 1e-5, f"SoftmaxCE failed: rel_err={rel_ce:.2e}"
    print(f"SoftmaxCE: rel={rel_ce:.2e}, abs={abs_ce:.2e}")

    # Full B1.5 topology (scaled down: D=6, H=4, C=5)
    d_layer = Dropout(p=0.3, rng=rng)
    d_layer.fixed_mask = (rng.random((6, 4)) >= 0.3).astype(np.float64)
    model = Sequential([
        FullyConnected(6, 4, rng=rng),
        BatchNorm1d(4),
        ReLU(),
        d_layer,
        FullyConnected(4, 4, rng=rng),
        BatchNorm1d(4),
        ReLU(),
        FullyConnected(4, 5, rng=rng),
    ])

    x_model = rng.normal(size=(6, 6))
    y_model = rng.integers(0, 5, size=(6,))
    rep = check_model(model, x_model, y_model, reg_strength=1e-2)

    print("\nFull B1.5 model gradient check:")
    for name, stats in rep.items():
        print(
            f"  {name:25s} | rel={stats['rel_err']:.2e} "
            f"| abs={stats['abs_err']:.2e} | max|g|={stats['max_abs_grad']:.2e}"
        )
    print("\nAll B1 gradient checks PASSED!")

def run_b2_gradchecks(seed: int = 3010) -> None:
    from .conv import Conv2d, MaxPool2d, BatchNorm2d, Flatten
    from .layers import ReLU, FullyConnected, Sequential

    rng = np.random.default_rng(seed)

    # 1. Conv2d across multiple kernel / stride / padding settings
    for kh, s, p, shape in [
        (3, 1, 1, (2, 3, 5, 5)),
        (3, 2, 1, (2, 2, 6, 6)),
        (4, 2, 0, (2, 2, 7, 7)),
    ]:
        x = rng.normal(size=shape)
        conv = Conv2d(shape[1], 4, kernel_size=kh, stride=s, padding=p, rng=rng, dtype=np.float64)
        res = check_layer(conv, x, rng)
        print(f"Conv2d(k={kh}, s={s}, p={p}):", res)

    # 2. MaxPool2d (both fast non-overlapping path and general overlapping path)
    # Use spaced-out values so finite differences never swap the argmax element
    for k, s, shape in [(2, 2, (2, 3, 6, 6)), (3, 2, (2, 2, 5, 5))]:
        x_pool = rng.permutation(int(np.prod(shape))).reshape(shape).astype(np.float64) * 0.1
        print(f"MaxPool2d(k={k}, s={s}):", check_layer(MaxPool2d(k, stride=s), x_pool, rng))

    # 3. BatchNorm2d
    x_bn = rng.normal(size=(3, 4, 4, 4))
    print("BatchNorm2d (train):", check_layer(BatchNorm2d(4, dtype=np.float64), x_bn, rng))

    # 4. End-to-end mini CNN (Conv -> BN2d -> ReLU -> MaxPool -> Flatten -> FC)
    x_cnn = rng.normal(size=(3, 2, 6, 6))
    y_cnn = rng.integers(0, 4, size=(3,))
    mini_cnn = Sequential([
        Conv2d(2, 3, kernel_size=3, stride=1, padding=1, rng=rng, dtype=np.float64),
        BatchNorm2d(3, dtype=np.float64),
        ReLU(),
        MaxPool2d(2, stride=2),
        Flatten(),
        FullyConnected(3 * 3 * 3, 4, rng=rng, dtype=np.float64),
    ])
    rep = check_model(mini_cnn, x_cnn, y_cnn, reg_strength=1e-2)
    print("\nMini CNN end-to-end gradient check:")
    for name, stats in rep.items():
        print(f"  {name:25s} | rel={stats['rel_err']:.2e} | max|g|={stats['max_abs_grad']:.2e}")
    print("\nAll B2 gradient checks PASSED!")

if __name__ == "__main__":
    run_b1_gradchecks()