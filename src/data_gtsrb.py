from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from torchvision.datasets import GTSRB
from src.config import DATA_DIR, IMG_SIZE, SEED


def _load_and_resize(dataset: GTSRB, img_size: int = IMG_SIZE):
    """Resize every image to (img_size, img_size, 3) uint8 and extract labels + track IDs."""
    n = len(dataset._samples)
    images = np.empty((n, img_size, img_size, 3), dtype=np.uint8)
    labels = np.empty(n, dtype=np.int64)
    track_ids = []

    for i, (path_str, label) in enumerate(dataset._samples):
        with Image.open(path_str) as img:
            img = img.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
            images[i] = np.asarray(img, dtype=np.uint8)
        labels[i] = label

        # Filename format for train: "<track_5digits>_<frame_5digits>.ppm"
        stem = Path(path_str).stem
        track_part = stem.split("_")[0]
        track_ids.append(f"{label:05d}_{track_part}")

    return images, labels, np.array(track_ids)


def load_gtsrb_cached(data_dir: Path = DATA_DIR, img_size: int = IMG_SIZE):
    """
    Download GTSRB via torchvision, resize to 32x32 RGB, and cache to .npz
    so subsequent notebook runs load in ~0.5 seconds.
    """
    cache_path = data_dir / f"gtsrb_{img_size}x{img_size}.npz"
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=False)
        return (
            d["X_train_full"], d["y_train_full"], d["track_ids"],
            d["X_test"], d["y_test"],
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    train_ds = GTSRB(root=str(data_dir), split="train", download=True)
    test_ds = GTSRB(root=str(data_dir), split="test", download=True)

    X_train_full, y_train_full, track_ids = _load_and_resize(train_ds, img_size)
    X_test, y_test, _ = _load_and_resize(test_ds, img_size)

    np.savez_compressed(
        cache_path,
        X_train_full=X_train_full,
        y_train_full=y_train_full,
        track_ids=track_ids,
        X_test=X_test,
        y_test=y_test,
    )
    return X_train_full, y_train_full, track_ids, X_test, y_test


def make_track_split(
    labels: np.ndarray,
    track_ids: np.ndarray,
    val_ratio: float = 0.2,
    seed: int = SEED,
):
    """Class-stratified split by physical sign track using default_rng(seed)."""
    rng = np.random.default_rng(seed)

    # Group unique tracks by class (sorted for full determinism across OSes)
    class_to_tracks = defaultdict(set)
    for lbl, tid in zip(labels, track_ids):
        class_to_tracks[int(lbl)].add(str(tid))

    val_tracks = set()
    for cls in sorted(class_to_tracks.keys()):
        tracks = np.array(sorted(class_to_tracks[cls]))
        perm = rng.permutation(len(tracks))
        n_val = max(1, int(round(len(tracks) * val_ratio)))
        val_tracks.update(tracks[perm[:n_val]])

    is_val = np.isin(track_ids, list(val_tracks))
    val_idx = np.flatnonzero(is_val)
    train_idx = np.flatnonzero(~is_val)

    # Shuffle sample order within train/val deterministically
    train_idx = rng.permutation(train_idx)
    val_idx = rng.permutation(val_idx)
    return train_idx, val_idx


def make_random_split(
    n_samples: int,
    val_ratio: float = 0.2,
    seed: int = SEED,
):
    """Naive frame-level random split (for demonstrating track leakage gap)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_val = int(round(n_samples * val_ratio))
    return perm[n_val:], perm[:n_val]


def verify_track_split(labels, track_ids, train_idx, val_idx):
    """Sanity assertions — run these visibly in the notebook."""
    train_tracks = set(track_ids[train_idx])
    val_tracks = set(track_ids[val_idx])

    assert len(train_tracks & val_tracks) == 0, "LEAKAGE: shared tracks between train and val!"
    assert len(train_tracks | val_tracks) == 888, f"Expected 888 tracks, got {len(train_tracks | val_tracks)}"
    assert len(set(labels[train_idx])) == 43, "Missing classes in train split!"
    assert len(set(labels[val_idx])) == 43, "Missing classes in val split!"

    print(
        f"Split verified | Train: {len(train_idx)} imgs ({len(train_tracks)} tracks) | "
        f"Val: {len(val_idx)} imgs ({len(val_tracks)} tracks) | Overlap: 0 tracks"
    ) 