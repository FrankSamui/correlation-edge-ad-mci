"""
Configuration for supplementary AD/MCI sMRI classification experiments.

The entry point is run_experiment_2_1.py. The program uses fixed configuration
values from this file and does not use command-line arguments.
"""

from pathlib import Path


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
GM_DIR = Path("GM")
T1_DIR = Path("T1")
LABEL_XLSX = Path("vbm_data.xlsx")
SUBJECT_COL = "subject"
LABEL_COL = "label"
NIFTI_EXTENSIONS = (".nii", ".nii.gz")

# -----------------------------------------------------------------------------
# Output
# -----------------------------------------------------------------------------
OUTPUT_ROOT = Path("edge_results_2_1")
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

# Set this to the train_val_test.json from the previous run to reuse exactly
# the same subject splits. Leave it as an empty string to regenerate splits
# from SEEDS, TRAIN_SIZE, VAL_SIZE and TEST_SIZE.
EXISTING_SPLIT_JSON = ""

# -----------------------------------------------------------------------------
# Feature definitions
# -----------------------------------------------------------------------------
# The first three mwp1 routes were already completed in the previous run.
# This supplementary run only evaluates the two additional baselines.
FEATURE_TYPES = [
    "d_whole_gm_pca",
    "e_corr_topk_no_edge",
]

RUN_TRADITIONAL_FEATURE_TYPES = FEATURE_TYPES
RUN_CNN_FEATURE_TYPES = FEATURE_TYPES

TOPK_FEATURE_TYPES = [
    "e_corr_topk_no_edge",
]
WHOLE_GM_FEATURE_TYPES = ["d_whole_gm_pca"]

# -----------------------------------------------------------------------------
# Image processing
# -----------------------------------------------------------------------------
IMAGE_DTYPE = "float32"
SOBEL_MODE = "reflect"
GM_BRAIN_MASK_THRESHOLD = 0.05
CORR_SOURCE = "absolute"  # "absolute" or "signed"
CROP_TO_MASK_BBOX = True
CROP_MARGIN = 4

# -----------------------------------------------------------------------------
# Hyperparameter tuples
# Each item is evaluated as a fixed unit. No Cartesian product is generated.
# -----------------------------------------------------------------------------
SVM_TUPLES_TOPK = [
    {"top_k": 10000, "pca_components": 128, "C": 0.1},
    {"top_k": 30000, "pca_components": 256, "C": 1.0},
    {"top_k": 50000, "pca_components": 512, "C": 1.0},
]

LOGREG_TUPLES_TOPK = [
    {"top_k": 10000, "pca_components": 128, "C": 0.1},
    {"top_k": 30000, "pca_components": 256, "C": 1.0},
    {"top_k": 50000, "pca_components": 512, "C": 1.0},
]

CNN_TUPLES_TOPK = [
    {"top_k": 10000, "base_channels": 8, "lr": 1e-3, "weight_decay": 1e-4},
    {"top_k": 30000, "base_channels": 8, "lr": 3e-4, "weight_decay": 1e-4},
    {"top_k": 50000, "base_channels": 16, "lr": 3e-4, "weight_decay": 1e-4},
]

SVM_TUPLES_WHOLE_GM = [
    {"pca_components": 128, "C": 0.1},
    {"pca_components": 256, "C": 1.0},
    {"pca_components": 512, "C": 1.0},
]

LOGREG_TUPLES_WHOLE_GM = [
    {"pca_components": 128, "C": 0.1},
    {"pca_components": 256, "C": 1.0},
    {"pca_components": 512, "C": 1.0},
]

CNN_TUPLES_WHOLE_GM = [
    {"base_channels": 8, "lr": 1e-3, "weight_decay": 1e-4},
    {"base_channels": 8, "lr": 3e-4, "weight_decay": 1e-4},
    {"base_channels": 16, "lr": 3e-4, "weight_decay": 1e-4},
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
