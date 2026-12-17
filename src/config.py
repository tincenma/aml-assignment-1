from pathlib import Path

# Student variant parameters
A, B, C, D = 3, 0, 1, 0
SEED = 3010
HIDDEN_SIZE = 100 + 10 * D  # 100
NUM_CLASSES = 43
IMG_SIZE = 32

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
LOG_PATH = ROOT_DIR / "logs" / "experiments.csv"