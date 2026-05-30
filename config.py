"""
Configuration for AD/MCI edge-based classification experiments.

The experiment reads CAT12 mwp1 gray-matter images from DATA_DIR and labels
from LABEL_XLSX. The entry point is run_experiment.py.
"""

from pathlib import Path


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
DATA_DIR = Path("GM")
LABEL_XLSX = Path("vbm_data.xlsx")
SUBJECT_COL = "subject"
LABEL_COL = "label"
NIFTI_EXTENSIONS = (".nii", ".nii.gz")

# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------
OUTPUT_ROOT = Path("edge_results")
TIME_TAG_FORMAT = "%Y%m%d_%H%M%S"
PERFORMANCE_FILENAME = "performance.xlsx"
SPLIT_JSON_FILENAME = "train_val_test.json"

# -----------------------------------------------------------------------------
# Splits
# -----------------------------------------------------------------------------
SEEDS = [2024, 2025, 2026]
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# -----------------------------------------------------------------------------
# Image processing
# -----------------------------------------------------------------------------
IMAGE_DTYPE = "float32"
BRAIN_MASK_THRESHOLD = 0.05
SOBEL_MODE = "reflect"
CORR_EDGE_SOURCE = "absolute"  # "absolute" or "signed"
CROP_TO_BRAIN_BBOX = True
CROP_MARGIN = 4

FEATURE_TYPES = [
    "a_direct_edge",
    "b_mean_edge",
    "c_corr_edge",
]

# -----------------------------------------------------------------------------
# Hyperparameter tuples
# Each tuple is evaluated as a fixed unit. No Cartesian product is generated.
# -----------------------------------------------------------------------------
SVM_TUPLES = [
    {"top_k": 10000, "pca_components": 128, "C": 0.1},
    {"top_k": 30000, "pca_components": 256, "C": 1.0},
    {"top_k": 50000, "pca_components": 512, "C": 1.0},
]

LOGREG_TUPLES = [
    {"top_k": 10000, "pca_components": 128, "C": 0.1},
    {"top_k": 30000, "pca_components": 256, "C": 1.0},
    {"top_k": 50000, "pca_components": 512, "C": 1.0},
]

CNN_TUPLES = [
    {"top_k": 10000, "base_channels": 8, "lr": 1e-3, "weight_decay": 1e-4},
    {"top_k": 30000, "base_channels": 8, "lr": 3e-4, "weight_decay": 1e-4},
    {"top_k": 50000, "base_channels": 16, "lr": 3e-4, "weight_decay": 1e-4},
]

# -----------------------------------------------------------------------------
# Traditional machine learning
# -----------------------------------------------------------------------------
PCA_RANDOM_STATE = 0
PCA_SVD_SOLVER = "randomized"
SVM_MAX_ITER = 20000
LOGREG_MAX_ITER = 5000
CLASS_WEIGHT = "balanced"

# -----------------------------------------------------------------------------
# CNN training
# -----------------------------------------------------------------------------
CNN_EPOCHS = 80
CNN_PATIENCE = 10
CNN_BATCH_SIZE = 4
CNN_NUM_WORKERS = 4
CNN_DROPOUT = 0.25
CNN_USE_AMP = True
CNN_THRESHOLD = 0.5

# -----------------------------------------------------------------------------
# Parallel execution
# CPU_N_JOBS controls image-level CPU work.
# ML_PARALLEL_JOBS controls independent SVM/LR tasks.
# GPU_IDS lists usable CUDA device indices. Empty list uses CPU for CNN.
# GPU_PARALLEL_JOBS should usually equal the number of available GPUs.
# -----------------------------------------------------------------------------
CPU_N_JOBS = 72
ML_PARALLEL_JOBS = 12
GPU_IDS = [0, 1, 2]
GPU_PARALLEL_JOBS = 3

# -----------------------------------------------------------------------------
# Runtime
# -----------------------------------------------------------------------------
RANDOM_TORCH_DETERMINISTIC = False
VERBOSE = True
LOG_CNN_EPOCHS = True
LOG_CNN_EVERY_N_EPOCHS = 1
BLAS_NUM_THREADS = 1
