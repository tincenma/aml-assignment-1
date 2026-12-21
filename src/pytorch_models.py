from __future__ import annotations
import copy
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2


def set_torch_seed(seed: int = 3010) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset & Label-Preserving GTSRB Augmentation Pipeline
# ---------------------------------------------------------------------------

def compute_train_channel_stats(
    X_train_uint8: np.ndarray,
    per_image_norm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (3,) mean and std strictly on the training split."""
    x = X_train_uint8.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    if per_image_norm:
        m = x.mean(axis=(1, 2, 3), keepdims=True)
        s = x.std(axis=(1, 2, 3), keepdims=True) + 1e-6
        x = (x - m) / s
    mean = x.mean(axis=(0, 2, 3)).astype(np.float32)
    std = (x.std(axis=(0, 2, 3)) + 1e-6).astype(np.float32)
    return mean, std


class GTSRBDataset(Dataset):
    """In-memory 32x32 RGB GTSRB dataset with optional label-preserving augmentations."""

    def __init__(
        self,
        images_uint8: np.ndarray,
        labels: np.ndarray,
        ch_mean: np.ndarray,
        ch_std: np.ndarray,
        per_image_norm: bool = True,
        augment: bool = False,
        strong_aug: bool = False,
    ):
        self.images = torch.from_numpy(
            np.ascontiguousarray(images_uint8.transpose(0, 3, 1, 2))
        )  # (N, 3, 32, 32) uint8
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.ch_mean = torch.tensor(ch_mean, dtype=torch.float32).view(3, 1, 1)
        self.ch_std = torch.tensor(ch_std, dtype=torch.float32).view(3, 1, 1)
        self.per_image_norm = per_image_norm
        self.augment = augment

        if augment:
            if strong_aug:
                self.pre_norm_tf = v2.Compose([
                    v2.RandomAffine(
                        degrees=15,
                        translate=(0.10, 0.10),
                        scale=(0.85, 1.15),
                        shear=8,
                    ),
                    v2.RandomPerspective(distortion_scale=0.18, p=0.35),
                    v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.04),
                ])
                self.post_norm_tf = v2.RandomErasing(p=0.25, scale=(0.02, 0.12), value=0.0)
            else:
                self.pre_norm_tf = v2.Compose([
                    v2.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                    v2.ColorJitter(brightness=0.2, contrast=0.2),
                ])
                self.post_norm_tf = None
        else:
            self.pre_norm_tf = None
            self.post_norm_tf = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx].float() / 255.0  # [0, 1]
        if self.pre_norm_tf is not None:
            img = self.pre_norm_tf(img)
        if self.per_image_norm:
            img = (img - img.mean()) / (img.std(unbiased=False) + 1e-6)
        img = (img - self.ch_mean) / self.ch_std
        if self.post_norm_tf is not None:
            img = self.post_norm_tf(img)
        return img, self.labels[idx]


# ---------------------------------------------------------------------------
# Architectures (All Trained Strictly From Scratch)
# ---------------------------------------------------------------------------

class BaselineCNN_PyTorch(nn.Module):
    """PyTorch mirror of the B2.3 3-block CNN for Experiment 1 baseline."""

    def __init__(self, num_classes: int = 43):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 4 * 4, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SpatialTransformer(nn.Module):
    """Lightweight STN front-end initialized to identity to rectify tilted/off-center signs."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(16, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),  # 4x4
        )
        self.fc_loc = nn.Sequential(
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6),
        )
        # Initialize to exact identity transform
        nn.init.zeros_(self.fc_loc[2].weight)
        self.fc_loc[2].bias.data.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = self.localization(x).flatten(1)
        theta = self.fc_loc(xs).float().view(-1, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x.float(), grid, align_corners=False, padding_mode="border")


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class SEResBlock(nn.Module):
    """Residual block with BatchNorm, SiLU, and Squeeze-and-Excitation."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c) if use_se else nn.Identity()

        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


class GTSRBResNet(nn.Module):
    """
    32x32-native SE-ResNet with optional Spatial Transformer Network (STN).
    Preserves full 32x32 resolution in Stage 1 so fine speed-limit digits stay sharp.
    """

    def __init__(
        self,
        num_classes: int = 43,
        base_channels: int = 64,
        use_stn: bool = True,
        use_se: bool = True,
        dropout_p: float = 0.25,
    ):
        super().__init__()
        c = base_channels
        self.stn = SpatialTransformer(3) if use_stn else nn.Identity()
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            SEResBlock(c, c, stride=1, use_se=use_se),
            SEResBlock(c, c, stride=1, use_se=use_se),
        )
        self.stage2 = nn.Sequential(
            SEResBlock(c, 2 * c, stride=2, use_se=use_se),
            SEResBlock(2 * c, 2 * c, stride=1, use_se=use_se),
        )
        self.stage3 = nn.Sequential(
            SEResBlock(2 * c, 4 * c, stride=2, use_se=use_se),
            SEResBlock(4 * c, 4 * c, stride=1, use_se=use_se),
        )
        # Multi-scale pooling (stage2 + stage3) helps small icons & outer sign shapes simultaneously
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(2 * c + 4 * c, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stn(x)
        x = self.stem(x)
        x = self.stage1(x)
        f2 = self.stage2(x)
        f3 = self.stage3(f2)
        feat = torch.cat([self.pool(f2).flatten(1), self.pool(f3).flatten(1)], dim=1)
        return self.head(feat)


# ---------------------------------------------------------------------------
# Training, Evaluation, Ensemble & Mild Shift-TTA Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits, targets) on a loader. Optional TTA averages 5 tiny +/-1px shifts."""
    model.eval()
    all_logits, all_targets = [], []
    shifts = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] if use_tta else [(0, 0)]

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        batch_logits = 0.0
        for dy, dx in shifts:
            if dy == 0 and dx == 0:
                x_in = xb
            else:
                x_pad = F.pad(xb, (1, 1, 1, 1), mode="replicate")
                x_in = x_pad[:, :, 1 + dy: 1 + dy + xb.shape[2], 1 + dx: 1 + dx + xb.shape[3]]
            batch_logits = batch_logits + model(x_in)
        batch_logits = batch_logits / len(shifts)
        all_logits.append(batch_logits.cpu().numpy())
        all_targets.append(yb.numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


@torch.no_grad()
def evaluate_pytorch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = False,
) -> tuple[float, float]:
    logits, targets = predict_logits(model, loader, device, use_tta=use_tta)
    loss = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(targets)).item())
    acc = float(np.mean(np.argmax(logits, axis=1) == targets))
    return loss, acc


def train_pytorch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 40,
    max_lr: float = 2e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.05,
    class_weights: torch.Tensor | None = None,
    seed: int = 3010,
    verbose: bool = True,
    print_every: int = 5,
) -> dict:
    """Train a PyTorch model with AdamW + OneCycleLR and restore best-val weights."""
    set_torch_seed(seed)
    model = model.to(device)

    weight_t = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_epoch = -1
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss, ep_correct, seen = 0.0, 0, 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = yb.size(0)
            ep_loss += float(loss.item()) * bs
            ep_correct += int((logits.argmax(dim=1) == yb).sum().item())
            seen += bs

        train_loss = ep_loss / seen
        train_acc = ep_correct / seen
        val_loss, val_acc = evaluate_pytorch(model, val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % print_every == 0 or epoch == epochs):
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} "
                f"| val_loss={val_loss:.4f} acc={val_acc:.4f}"
            )

    train_time_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "train_time_sec": train_time_sec,
    }


@torch.no_grad()
def evaluate_ensemble(
    models: list[nn.Module],
    loader: DataLoader,
    device: torch.device,
    use_tta: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Average softmax probabilities across a committee of models (with optional TTA)."""
    probs_sum = None
    targets_ref = None
    for m in models:
        logits, targets = predict_logits(m, loader, device, use_tta=use_tta)
        probs = F.softmax(torch.from_numpy(logits), dim=1).numpy()
        probs_sum = probs if probs_sum is None else probs_sum + probs
        targets_ref = targets

    avg_probs = probs_sum / len(models)
    preds = np.argmax(avg_probs, axis=1)
    acc = float(np.mean(preds == targets_ref))
    return acc, preds, targets_ref