# Advanced Machine Learning — Take-Home Assignment 1 (Part B)

## Student Variant
- **Digits (`a, b, c, d`):** `3, 0, 1, 0`
- **Random Seed (`s = abcd`):** `3010`
- **MLP Hidden Width (`H = 100 + 10·d`):** `100`

## Summary of Results
| Task | Model / Description | Split | Val Acc | Test Acc | Target |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **B1.5** | From-scratch NumPy MLP (`FC(100)→BN→ReLU→Drop→FC(100)→BN→ReLU→FC(43)`) | Track | `84.24%` | **`85.09%`** | `≥ 82.00%` |
| **B2.3** | Vectorized `im2col` NumPy CNN (`16→32→64→FC(128)→FC(43)`, `40.2s/ep` CPU) | Track | `93.05%` | **`94.11%`** | `≥ 90.00%` |
| **B3.2** | From-scratch PyTorch `3× STN + SE-ResNet` committee + 5-shift TTA | Track | `99.81%` | **`99.59%`** | `≥ 98.85%` |
| **B4** | ReLU MLPs (`1×8`, `1×32`, `1×128`, `2×16`) on `make_moons` + exact affine check | Stratified 80/20 | `97.50%` | — | `max \|diff\| = 9.77e-15` |

## Repository Structure
```text
├── assignment1.ipynb        # Main report notebook (code, plots, tables, and written analysis)
├── logs/
│   └── experiments.csv      # Append-only CSV log written automatically by training runs
├── requirements.txt         # Pinned Python dependencies (numpy>=2.0, torch, torchvision, etc.)
└── src/
    ├── config.py            # Variant constants (A, B, C, D, SEED=3010, HIDDEN_SIZE=100) & paths
    ├── data_gtsrb.py        # GTSRB 32x32 RGB loader (.npz cache), track-level & random splits
    ├── logger.py            # CSV experiment logger
    ├── nn_numpy/            # Pure-NumPy neural network & convolution library (no autograd/PyTorch)
    │   ├── param.py         # Param container (value + accumulated gradient)
    │   ├── layers.py        # Layer, FullyConnected, ReLU, inverted Dropout, BatchNorm1d, Sequential
    │   ├── conv.py          # Vectorized im2col/col2im, Conv2d, MaxPool2d, BatchNorm2d, Flatten
    │   ├── losses.py        # Numerically stable softmax_with_cross_entropy & L2 regularization
    │   ├── optim.py         # SGD (with momentum), Adam (bias-corrected), StepLR, CosineAnnealingLR
    │   ├── augment.py       # Vectorized label-preserving NumPy augmentations for GTSRB
    │   ├── gradcheck.py     # Central-difference gradient checks for B1 and B2 layers/models
    │   └── trainer.py       # Standardizers, model builders, training loop, best-val checkpointing
    ├── pytorch_checks.py    # Float64 forward/backward parity checks vs. PyTorch (< 1e-6)
    ├── pytorch_models.py    # From-scratch BaselineCNN, SpatialTransformer, SE-ResNet, OneCycleLR trainer
    ├── b3_analysis.py       # Class-imbalance metrics, confusion matrix, and top-2 confusion grids
    └── geometry.py          # B4 make_moons ReLU MLPs, 400x400 bit-packed region counter, affine verifier
```

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(For CUDA GPU acceleration on Windows/Linux, install the matching CUDA wheel of `torch` and `torchvision` from https://pytorch.org.)*

## Fast Verification Suite (< 5 seconds)
Run all central-difference gradient checks (`B1.3`, `B2.1`) and `float64` PyTorch forward/backward parity checks (`B2.2`, `B3.1`) without triggering full training:

```powershell
.\.venv\Scripts\python.exe -B -c "from src.nn_numpy.gradcheck import run_b1_gradchecks, run_b2_gradchecks; from src.pytorch_checks import check_conv2d_vs_pytorch, check_b1_mlp_vs_pytorch; run_b1_gradchecks(); run_b2_gradchecks(); check_conv2d_vs_pytorch(); check_b1_mlp_vs_pytorch()"
```
