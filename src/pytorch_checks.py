import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.nn_numpy import Conv2d, softmax_with_cross_entropy
from src.nn_numpy.trainer import build_b1_mlp


def check_conv2d_vs_pytorch(seed: int = 3010, tol: float = 1e-6) -> None:
    rng = np.random.default_rng(seed)
    configs = [
        {"in_c": 3, "out_c": 8, "k": 3, "s": 1, "p": 1, "hw": (10, 10)},
        {"in_c": 4, "out_c": 6, "k": 3, "s": 2, "p": 1, "hw": (11, 11)},
        {"in_c": 3, "out_c": 5, "k": 5, "s": 2, "p": 2, "hw": (12, 9)},
    ]

    for cfg in configs:
        h, w = cfg["hw"]
        x_np = rng.normal(size=(4, cfg["in_c"], h, w)).astype(np.float64)
        conv = Conv2d(
            cfg["in_c"], cfg["out_c"],
            kernel_size=cfg["k"], stride=cfg["s"], padding=cfg["p"],
            rng=rng, dtype=np.float64,
        )
        conv.b.value[:] = rng.normal(size=conv.b.value.shape)

        # NumPy forward + backward
        out_np = conv.forward(x_np)
        d_out_np = rng.normal(size=out_np.shape).astype(np.float64)
        dx_np = conv.backward(d_out_np)

        # PyTorch forward + backward with identical float64 weights
        x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        w_t = torch.tensor(conv.W.value, dtype=torch.float64, requires_grad=True)
        b_t = torch.tensor(conv.b.value, dtype=torch.float64, requires_grad=True)

        out_t = F.conv2d(x_t, w_t, b_t, stride=cfg["s"], padding=cfg["p"])
        loss_t = torch.sum(out_t * torch.tensor(d_out_np, dtype=torch.float64))
        loss_t.backward()

        err_out = float(np.max(np.abs(out_np - out_t.detach().numpy())))
        err_dx = float(np.max(np.abs(dx_np - x_t.grad.numpy())))
        err_dw = float(np.max(np.abs(conv.W.grad - w_t.grad.numpy())))
        err_db = float(np.max(np.abs(conv.b.grad - b_t.grad.numpy())))

        print(
            f"k={cfg['k']} s={cfg['s']} p={cfg['p']} | "
            f"out={err_out:.2e} dx={err_dx:.2e} dW={err_dw:.2e} db={err_db:.2e}"
        )
        assert max(err_out, err_dx, err_dw, err_db) < tol

    print("Conv2d vs torch.nn.functional.conv2d PASSED (< 1e-6)!")


class FixedMaskDropout(nn.Module):
    """Inverted dropout using an externally supplied mask for exact parity tests."""

    def __init__(self, p: float = 0.15):
        super().__init__()
        self.p = p
        self.fixed_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        if self.fixed_mask is not None:
            mask = self.fixed_mask.to(dtype=x.dtype, device=x.device)
            return x * (mask / (1.0 - self.p))
        return F.dropout(x, p=self.p, training=True)


class B1MLP_PyTorch(nn.Module):
    """Exact PyTorch mirror of FC(H)->BN->ReLU->Dropout->FC(H)->BN->ReLU->FC(43)."""

    def __init__(self, in_dim: int = 3072, hidden_size: int = 100, num_classes: int = 43, dropout_p: float = 0.15):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size, eps=1e-5, momentum=0.1)
        self.relu1 = nn.ReLU()
        self.drop1 = FixedMaskDropout(p=dropout_p)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.bn2 = nn.BatchNorm1d(hidden_size, eps=1e-5, momentum=0.1)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.relu1(self.bn1(self.fc1(x))))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.fc3(x)


def check_b1_mlp_vs_pytorch(
    in_dim: int = 3072,
    hidden_size: int = 100,
    num_classes: int = 43,
    batch_size: int = 16,
    dropout_p: float = 0.15,
    seed: int = 3010,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Copy NumPy B1 MLP weights into PyTorch (float64, train-mode BN, same dropout mask) and verify < 1e-6."""
    rng = np.random.default_rng(seed)
    x_np = rng.normal(size=(batch_size, in_dim)).astype(np.float64)
    y_np = rng.integers(0, num_classes, size=(batch_size,))
    mask_np = (rng.random((batch_size, hidden_size)) >= dropout_p).astype(np.float64)

    # 1. Build NumPy B1 MLP in float64 with fixed dropout mask
    np_model = build_b1_mlp(
        in_dim=in_dim, hidden_size=hidden_size, num_classes=num_classes,
        dropout_p=dropout_p, seed=seed, dtype=np.float64,
    )
    np_model.layers[3].fixed_mask = mask_np
    np_model.train()

    # 2. Build PyTorch mirror in float64 and copy exact weights/biases/BN affine params
    pt_model = B1MLP_PyTorch(in_dim, hidden_size, num_classes, dropout_p).double()
    pt_model.drop1.fixed_mask = torch.from_numpy(mask_np)
    pt_model.train()

    with torch.no_grad():
        pt_model.fc1.weight.copy_(torch.from_numpy(np_model.layers[0].W.value.T))
        pt_model.fc1.bias.copy_(torch.from_numpy(np_model.layers[0].b.value))
        pt_model.bn1.weight.copy_(torch.from_numpy(np_model.layers[1].gamma.value))
        pt_model.bn1.bias.copy_(torch.from_numpy(np_model.layers[1].beta.value))

        pt_model.fc2.weight.copy_(torch.from_numpy(np_model.layers[4].W.value.T))
        pt_model.fc2.bias.copy_(torch.from_numpy(np_model.layers[4].b.value))
        pt_model.bn2.weight.copy_(torch.from_numpy(np_model.layers[5].gamma.value))
        pt_model.bn2.bias.copy_(torch.from_numpy(np_model.layers[5].beta.value))

        pt_model.fc3.weight.copy_(torch.from_numpy(np_model.layers[7].W.value.T))
        pt_model.fc3.bias.copy_(torch.from_numpy(np_model.layers[7].b.value))

    # 3. Forward + backward in NumPy
    np_model.zero_grad()
    logits_np = np_model.forward(x_np)
    loss_np, d_logits_np = softmax_with_cross_entropy(logits_np, y_np)
    dx_np = np_model.backward(d_logits_np)

    # 4. Forward + backward in PyTorch
    x_pt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    y_pt = torch.tensor(y_np, dtype=torch.long)
    pt_model.zero_grad()
    logits_pt = pt_model(x_pt)
    loss_pt = F.cross_entropy(logits_pt, y_pt)
    loss_pt.backward()

    # 5. Compare outputs, loss, input grad, and every parameter grad
    diffs = {
        "logits": float(np.max(np.abs(logits_np - logits_pt.detach().numpy()))),
        "loss": abs(loss_np - float(loss_pt.item())),
        "d_input": float(np.max(np.abs(dx_np - x_pt.grad.numpy()))),
        "fc1.W": float(np.max(np.abs(np_model.layers[0].W.grad - pt_model.fc1.weight.grad.numpy().T))),
        "fc1.b": float(np.max(np.abs(np_model.layers[0].b.grad - pt_model.fc1.bias.grad.numpy()))),
        "bn1.gamma": float(np.max(np.abs(np_model.layers[1].gamma.grad - pt_model.bn1.weight.grad.numpy()))),
        "bn1.beta": float(np.max(np.abs(np_model.layers[1].beta.grad - pt_model.bn1.bias.grad.numpy()))),
        "fc2.W": float(np.max(np.abs(np_model.layers[4].W.grad - pt_model.fc2.weight.grad.numpy().T))),
        "fc2.b": float(np.max(np.abs(np_model.layers[4].b.grad - pt_model.fc2.bias.grad.numpy()))),
        "bn2.gamma": float(np.max(np.abs(np_model.layers[5].gamma.grad - pt_model.bn2.weight.grad.numpy()))),
        "bn2.beta": float(np.max(np.abs(np_model.layers[5].beta.grad - pt_model.bn2.bias.grad.numpy()))),
        "fc3.W": float(np.max(np.abs(np_model.layers[7].W.grad - pt_model.fc3.weight.grad.numpy().T))),
        "fc3.b": float(np.max(np.abs(np_model.layers[7].b.grad - pt_model.fc3.bias.grad.numpy()))),
    }

    for k, err in diffs.items():
        print(f"  {k:12s} | max_abs_diff = {err:.2e}")
        assert err < tol, f"B3.1 parity failed on {k}: {err:.2e} >= {tol}"

    print("\nB3.1 NumPy vs PyTorch MLP parity PASSED (< 1e-6)!")
    return diffs


if __name__ == "__main__":
    check_conv2d_vs_pytorch()
    check_b1_mlp_vs_pytorch()