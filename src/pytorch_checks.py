import numpy as np
import torch
import torch.nn.functional as F
from src.nn_numpy import Conv2d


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


if __name__ == "__main__":
    check_conv2d_vs_pytorch()