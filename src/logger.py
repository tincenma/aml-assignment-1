import csv
from datetime import datetime
from pathlib import Path
from src.config import LOG_PATH

FIELDNAMES = [
    "timestamp", "task", "model_name", "split_type",
    "hyperparams", "val_acc", "test_acc", "train_time_sec", "notes"
]

def log_experiment(
    task: str,
    model_name: str,
    split_type: str,
    hyperparams: dict,
    val_acc: float,
    train_time_sec: float,
    test_acc: float | None = None,
    notes: str = "",
    log_path: Path = LOG_PATH,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists() and log_path.stat().st_size > 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "task": task,
            "model_name": model_name,
            "split_type": split_type,
            "hyperparams": str(hyperparams),
            "val_acc": round(float(val_acc), 6),
            "test_acc": "" if test_acc is None else round(float(test_acc), 6),
            "train_time_sec": round(float(train_time_sec), 2),
            "notes": notes,
        })