"""
AD/MCI supplementary classification with two CAT12 mwp1 baseline routes.

The program is configured through config_2_1.py and writes one performance
workbook and one train/validation/test split JSON file under edge_results_2_1/<tag>/.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import config_2_1 as config

_blas_threads = max(1, int(config.BLAS_NUM_THREADS))
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = str(_blas_threads)

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class SubjectRecord:
    subject: str
    label: int
    gm_path: Path
    t1_path: Optional[Path]


@dataclass
class SeedContext:
    seed: int
    train: List[SubjectRecord]
    val: List[SubjectRecord]
    test: List[SubjectRecord]
    gm_shape: Tuple[int, int, int]
    t1_shape: Optional[Tuple[int, int, int]]
    gm_mask: np.ndarray
    t1_mask: Optional[np.ndarray]
    masks: Dict[str, Dict[str, np.ndarray]]
    crop_slices: Dict[str, Tuple[slice, slice, slice]]


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def log(message: str) -> None:
    if config.VERBOSE:
        now = datetime.now().strftime("%H:%M:%S")
        print(f"[{now}] {message}", flush=True)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if config.RANDOM_TORCH_DETERMINISTIC:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def as_subject_name(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def resolve_nifti_path(directory: Path, subject: str, required: bool = True) -> Optional[Path]:
    candidate = directory / subject
    if candidate.exists():
        return candidate

    for ext in config.NIFTI_EXTENSIONS:
        candidate = directory / f"{subject}{ext}"
        if candidate.exists():
            return candidate

    if required:
        raise FileNotFoundError(f"Cannot find NIfTI image for subject {subject} in {directory}")
    return None


def load_image(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3D image, got shape {arr.shape}: {path}")
    return arr


def load_affine(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).affine, dtype=np.float64)


def requires_t1() -> bool:
    return (
        "f_direct_edge_t1" in config.FEATURE_TYPES
        or "f_direct_edge_t1" in config.RUN_TRADITIONAL_FEATURE_TYPES
        or "f_direct_edge_t1" in config.RUN_CNN_FEATURE_TYPES
    )


def verify_same_shape(records: Sequence[SubjectRecord], image_kind: str) -> Tuple[int, int, int]:
    if not records:
        raise ValueError("No records are available for shape verification.")

    first_path = get_path(records[0], image_kind)
    reference_shape = load_image(first_path).shape
    reference_affine = load_affine(first_path)

    max_affine_diff = 0.0
    for rec in records[1:]:
        path = get_path(rec, image_kind)
        shape = load_image(path).shape
        if shape != reference_shape:
            raise ValueError(
                f"{image_kind.upper()} image shape mismatch: {rec.subject} has {shape}, "
                f"expected {reference_shape}."
            )
        if image_kind == "t1":
            affine = load_affine(path)
            max_affine_diff = max(max_affine_diff, float(np.max(np.abs(affine - reference_affine))))

    if image_kind == "t1" and max_affine_diff > float(config.T1_AFFINE_ATOL):
        message = (
            f"T1 affine matrices differ across subjects; maximum absolute difference "
            f"is {max_affine_diff:.6g}."
        )
        if bool(config.T1_CHECK_AFFINE):
            raise ValueError(message)
        log(f"Warning: {message}")

    return reference_shape


def get_path(rec: SubjectRecord, image_kind: str) -> Path:
    if image_kind == "gm":
        return rec.gm_path
    if image_kind == "t1":
        if rec.t1_path is None:
            raise FileNotFoundError(f"Missing T1 path for subject {rec.subject}")
        return rec.t1_path
    raise ValueError(f"Unsupported image kind: {image_kind}")



def t1_preprocessing_mode() -> str:
    mode = str(config.T1_PREPROCESSING_MODE).strip().lower()
    valid_modes = {"require_same_shape", "resize_to_gm_shape", "resample_to_gm_grid"}
    if mode not in valid_modes:
        raise ValueError(
            f"Unsupported T1_PREPROCESSING_MODE={config.T1_PREPROCESSING_MODE!r}. "
            f"Valid options are {sorted(valid_modes)}."
        )
    return mode


def collect_t1_shape_counts(records: Sequence[SubjectRecord]) -> Dict[Tuple[int, int, int], int]:
    counts: Dict[Tuple[int, int, int], int] = {}
    for rec in records:
        shape = tuple(int(x) for x in load_image(get_path(rec, "t1")).shape)
        counts[shape] = counts.get(shape, 0) + 1
    return counts


def log_t1_shape_summary(records: Sequence[SubjectRecord]) -> None:
    counts = collect_t1_shape_counts(records)
    sorted_items = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    shown = sorted_items[: int(config.T1_SHAPE_LOG_LIMIT)]
    text = ", ".join([f"{shape}: {count}" for shape, count in shown])
    suffix = "" if len(sorted_items) <= len(shown) else f", ... total_unique={len(sorted_items)}"
    log(f"T1 native shape summary: {text}{suffix}.")


def prepare_t1_geometry(records: Sequence[SubjectRecord], gm_shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
    mode = t1_preprocessing_mode()
    if mode == "require_same_shape":
        return verify_same_shape(records, "t1")

    log_t1_shape_summary(records)
    if mode == "resize_to_gm_shape":
        log(
            "T1 preprocessing mode is resize_to_gm_shape: each T1 volume will be resized "
            "to the CAT12 mwp1 grid shape before z-score normalization and Sobel extraction."
        )
        return tuple(int(x) for x in gm_shape)

    log(
        "T1 preprocessing mode is resample_to_gm_grid: each T1 image will be affine-resampled "
        "to its paired CAT12 mwp1 grid before z-score normalization and Sobel extraction."
    )
    return tuple(int(x) for x in gm_shape)


def resize_volume_to_shape(volume: np.ndarray, target_shape: Tuple[int, int, int], order: int) -> np.ndarray:
    source_shape = tuple(int(x) for x in volume.shape)
    target_shape = tuple(int(x) for x in target_shape)
    if source_shape == target_shape:
        return np.asarray(volume, dtype=np.float32)
    factors = [target_shape[i] / float(source_shape[i]) for i in range(3)]
    resized = ndi.zoom(volume, zoom=factors, order=int(order), mode="nearest", prefilter=bool(order > 1))
    out = np.zeros(target_shape, dtype=np.float32)
    common = tuple(slice(0, min(out.shape[i], resized.shape[i])) for i in range(3))
    out[common] = resized[common]
    return out


def load_t1_processed_image(rec: SubjectRecord) -> np.ndarray:
    mode = t1_preprocessing_mode()
    if mode == "require_same_shape":
        return normalize_t1(load_image(get_path(rec, "t1")))

    gm_img = nib.load(str(rec.gm_path))
    target_shape = tuple(int(x) for x in gm_img.shape[:3])

    if mode == "resize_to_gm_shape":
        data = load_image(get_path(rec, "t1"))
        data = resize_volume_to_shape(data, target_shape, int(config.T1_RESIZE_ORDER))
        return normalize_t1(data)

    t1_img = nib.load(str(get_path(rec, "t1")))
    resampled = resample_from_to(
        t1_img,
        (target_shape, gm_img.affine),
        order=int(config.T1_RESAMPLE_ORDER),
        mode="nearest",
        cval=0.0,
    )
    data = np.asarray(resampled.get_fdata(dtype=np.float32), dtype=np.float32)
    return normalize_t1(data)

def sobel_magnitude(volume: np.ndarray) -> np.ndarray:
    data = np.asarray(volume, dtype=np.float32)
    gx = ndi.sobel(data, axis=0, mode=config.SOBEL_MODE)
    gy = ndi.sobel(data, axis=1, mode=config.SOBEL_MODE)
    gz = ndi.sobel(data, axis=2, mode=config.SOBEL_MODE)
    mag = np.sqrt(gx * gx + gy * gy + gz * gz)
    return np.asarray(mag, dtype=np.float32)


def normalize_t1(volume: np.ndarray) -> np.ndarray:
    data = np.asarray(volume, dtype=np.float32)
    if not bool(config.T1_ZSCORE_WITHIN_NONZERO):
        return data

    valid = np.abs(data) > float(config.T1_NONZERO_THRESHOLD)
    if int(valid.sum()) < 10:
        return data

    values = data[valid].astype(np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if std <= 1e-8:
        return data - mean

    out = np.zeros_like(data, dtype=np.float32)
    out[valid] = (data[valid] - mean) / std
    return out


def finite_score_map(score: np.ndarray) -> np.ndarray:
    clean = np.asarray(score, dtype=np.float32).copy()
    clean[~np.isfinite(clean)] = -np.inf
    return clean


def make_topk_mask(score: np.ndarray, valid_mask: np.ndarray, top_k: int) -> np.ndarray:
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if score.shape != valid_mask.shape:
        raise ValueError("Score map and valid mask have different shapes.")

    clean = finite_score_map(score)
    mask_flat = valid_mask.ravel()
    valid_indices = np.flatnonzero(mask_flat)
    if valid_indices.size == 0:
        raise ValueError("Valid mask is empty.")

    values = clean.ravel()[valid_indices]
    values[~np.isfinite(values)] = -np.inf
    k = min(int(top_k), int(valid_indices.size))
    selected_local = np.argpartition(values, -k)[-k:]
    selected_global = valid_indices[selected_local]
    out = np.zeros(mask_flat.size, dtype=bool)
    out[selected_global] = True
    return out.reshape(valid_mask.shape)


def compute_crop_slices(mask: np.ndarray) -> Tuple[slice, slice, slice]:
    if not config.CROP_TO_MASK_BBOX:
        return tuple(slice(0, dim) for dim in mask.shape)  # type: ignore[return-value]

    coords = np.argwhere(mask)
    if coords.size == 0:
        return tuple(slice(0, dim) for dim in mask.shape)  # type: ignore[return-value]

    margin = int(config.CROP_MARGIN)
    starts = np.maximum(coords.min(axis=0) - margin, 0)
    stops = np.minimum(coords.max(axis=0) + margin + 1, np.asarray(mask.shape))
    return tuple(slice(int(s), int(e)) for s, e in zip(starts, stops))  # type: ignore[return-value]


# -----------------------------------------------------------------------------
# Image summaries
# -----------------------------------------------------------------------------


def load_processed_image(rec: SubjectRecord, image_kind: str) -> np.ndarray:
    if image_kind == "t1":
        return load_t1_processed_image(rec)
    return load_image(get_path(rec, image_kind))


def compute_mean_image(records: Sequence[SubjectRecord], image_kind: str) -> np.ndarray:
    first = load_processed_image(records[0], image_kind)
    acc = np.zeros(first.shape, dtype=np.float64)
    acc += first.astype(np.float64)
    for rec in records[1:]:
        acc += load_processed_image(rec, image_kind).astype(np.float64)
    return (acc / float(len(records))).astype(np.float32)


def compute_mean_subject_sobel(records: Sequence[SubjectRecord], image_kind: str) -> np.ndarray:
    first_edge = sobel_magnitude(load_processed_image(records[0], image_kind))
    acc = np.zeros(first_edge.shape, dtype=np.float64)
    acc += first_edge.astype(np.float64)
    for rec in records[1:]:
        edge = sobel_magnitude(load_processed_image(rec, image_kind))
        acc += edge.astype(np.float64)
    return (acc / float(len(records))).astype(np.float32)


def compute_t1_common_mask(records: Sequence[SubjectRecord]) -> np.ndarray:
    first = load_processed_image(records[0], "t1")
    count = np.zeros(first.shape, dtype=np.float32)
    for rec in records:
        img = load_processed_image(rec, "t1")
        count += (np.abs(img) > float(config.T1_NONZERO_THRESHOLD)).astype(np.float32)
    fraction = count / float(len(records))
    return fraction >= float(config.T1_MASK_MIN_FRACTION)


def compute_correlation_map(records: Sequence[SubjectRecord], gm_mask: np.ndarray) -> np.ndarray:
    labels = np.asarray([rec.label for rec in records], dtype=np.float64)
    n = labels.size
    sum_y = labels.sum()
    sum_y2 = np.square(labels).sum()
    denom_y = n * sum_y2 - sum_y * sum_y
    if denom_y <= 0:
        raise ValueError("Training labels contain only one class.")

    mask_flat = gm_mask.ravel()
    n_voxels = int(mask_flat.sum())
    sum_x = np.zeros(n_voxels, dtype=np.float64)
    sum_x2 = np.zeros(n_voxels, dtype=np.float64)
    sum_xy = np.zeros(n_voxels, dtype=np.float64)

    for rec, y in zip(records, labels):
        x = load_processed_image(rec, "gm").ravel()[mask_flat].astype(np.float64)
        sum_x += x
        sum_x2 += x * x
        sum_xy += x * y

    numerator = n * sum_xy - sum_x * sum_y
    denom_x = n * sum_x2 - sum_x * sum_x
    denom = np.sqrt(np.maximum(denom_x, 0.0) * denom_y)

    corr = np.zeros(n_voxels, dtype=np.float32)
    valid = denom > 0
    corr[valid] = (numerator[valid] / denom[valid]).astype(np.float32)
    corr[~np.isfinite(corr)] = 0.0

    corr_map = np.zeros(gm_mask.shape, dtype=np.float32)
    corr_map.ravel()[mask_flat] = corr
    return corr_map


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------


def load_records() -> List[SubjectRecord]:
    df = pd.read_excel(config.LABEL_XLSX)
    for col in [config.SUBJECT_COL, config.LABEL_COL]:
        if col not in df.columns:
            raise ValueError(f"Missing required column in label file: {col}")

    need_t1 = requires_t1()
    records: List[SubjectRecord] = []
    for _, row in df.iterrows():
        subject = as_subject_name(row[config.SUBJECT_COL])
        label = int(row[config.LABEL_COL])
        if label not in (0, 1):
            raise ValueError(f"Label must be 0 or 1 for subject {subject}; got {label}")
        gm_path = resolve_nifti_path(config.GM_DIR, subject, required=True)
        t1_path = resolve_nifti_path(config.T1_DIR, subject, required=need_t1)
        records.append(SubjectRecord(subject=subject, label=label, gm_path=gm_path, t1_path=t1_path))

    if len(records) == 0:
        raise ValueError("No valid subjects were found.")
    return records


def split_records(records: Sequence[SubjectRecord], seed: int) -> Tuple[List[SubjectRecord], List[SubjectRecord], List[SubjectRecord]]:
    labels = np.asarray([rec.label for rec in records], dtype=int)
    indices = np.arange(len(records))

    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=config.TEST_SIZE,
        random_state=seed,
        stratify=labels,
    )

    train_val_labels = labels[train_val_idx]
    val_fraction = config.VAL_SIZE / (config.TRAIN_SIZE + config.VAL_SIZE)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction,
        random_state=seed,
        stratify=train_val_labels,
    )

    return [records[i] for i in train_idx], [records[i] for i in val_idx], [records[i] for i in test_idx]


def save_split_json(output_dir: Path, split_map: Dict[int, Tuple[List[SubjectRecord], List[SubjectRecord], List[SubjectRecord]]]) -> None:
    payload: Dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "train_size": config.TRAIN_SIZE,
        "val_size": config.VAL_SIZE,
        "test_size": config.TEST_SIZE,
        "label_definition": {"1": "AD", "0": "MCI"},
        "feature_types": list(config.FEATURE_TYPES),
        "seeds": {},
    }

    for seed, (train, val, test) in split_map.items():
        payload["seeds"][str(seed)] = {
            "train": [rec.subject for rec in train],
            "val": [rec.subject for rec in val],
            "test": [rec.subject for rec in test],
        }

    with open(output_dir / config.SPLIT_JSON_FILENAME, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_split_json(records: Sequence[SubjectRecord]) -> Dict[int, Tuple[List[SubjectRecord], List[SubjectRecord], List[SubjectRecord]]]:
    split_path_text = str(getattr(config, "EXISTING_SPLIT_JSON", "")).strip()
    if not split_path_text:
        raise ValueError("EXISTING_SPLIT_JSON is empty.")
    split_path = Path(split_path_text).expanduser()
    if not split_path.exists():
        raise FileNotFoundError(f"EXISTING_SPLIT_JSON does not exist: {split_path}")

    with open(split_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if "seeds" not in payload or not isinstance(payload["seeds"], dict):
        raise ValueError("Split JSON must contain a 'seeds' dictionary.")

    record_by_subject = {rec.subject: rec for rec in records}

    def collect_subjects(seed_payload: Dict[str, Any], split_name: str, seed: int) -> List[SubjectRecord]:
        names = seed_payload.get(split_name)
        if not isinstance(names, list):
            raise ValueError(f"Split JSON seed {seed} is missing list field '{split_name}'.")
        split_records: List[SubjectRecord] = []
        missing: List[str] = []
        for name in names:
            subject = str(name)
            rec = record_by_subject.get(subject)
            if rec is None:
                missing.append(subject)
            else:
                split_records.append(rec)
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(f"Split JSON seed {seed}, field {split_name}, contains unknown subjects: {preview}")
        return split_records

    split_map: Dict[int, Tuple[List[SubjectRecord], List[SubjectRecord], List[SubjectRecord]]] = {}
    for seed in config.SEEDS:
        seed_key = str(int(seed))
        if seed_key not in payload["seeds"]:
            raise ValueError(f"Split JSON does not contain seed {seed_key}.")
        seed_payload = payload["seeds"][seed_key]
        train = collect_subjects(seed_payload, "train", int(seed))
        val = collect_subjects(seed_payload, "val", int(seed))
        test = collect_subjects(seed_payload, "test", int(seed))
        seen = [rec.subject for rec in train + val + test]
        if len(seen) != len(set(seen)):
            raise ValueError(f"Split JSON seed {seed_key} contains duplicate subjects across train/val/test.")
        split_map[int(seed)] = (train, val, test)
    return split_map


def unique_topk_values() -> List[int]:
    values = set()
    for item in config.SVM_TUPLES_TOPK + config.LOGREG_TUPLES_TOPK + config.CNN_TUPLES_TOPK:
        values.add(int(item["top_k"]))
    return sorted(values)


def topk_key(top_k: int) -> str:
    return f"top_{int(top_k)}"


def whole_key() -> str:
    return "whole"


def corr_source_map(corr_map: np.ndarray) -> np.ndarray:
    if config.CORR_SOURCE == "absolute":
        return np.abs(corr_map)
    if config.CORR_SOURCE == "signed":
        return corr_map
    raise ValueError("CORR_SOURCE must be 'absolute' or 'signed'.")


def build_seed_context(seed: int, train: List[SubjectRecord], val: List[SubjectRecord], test: List[SubjectRecord]) -> SeedContext:
    all_split_records = train + val + test
    log(f"Seed {seed}: verifying GM image shapes.")
    gm_shape = verify_same_shape(all_split_records, "gm")

    has_t1_feature = "f_direct_edge_t1" in config.FEATURE_TYPES
    t1_shape: Optional[Tuple[int, int, int]] = None
    if has_t1_feature:
        log(f"Seed {seed}: preparing T1 geometry.")
        t1_shape = prepare_t1_geometry(all_split_records, gm_shape)

    log(f"Seed {seed}: computing training mean GM image.")
    mean_gm = compute_mean_image(train, "gm")
    gm_mask = mean_gm > float(config.GM_BRAIN_MASK_THRESHOLD)
    if int(gm_mask.sum()) == 0:
        raise ValueError("GM mask is empty. Lower GM_BRAIN_MASK_THRESHOLD in config_2_1.py.")

    log(f"Seed {seed}: computing required GM score maps.")
    requested_features = set(config.FEATURE_TYPES)
    score_maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    if "a_direct_edge_mwp1" in requested_features:
        score_maps["a_direct_edge_mwp1"] = (compute_mean_subject_sobel(train, "gm"), gm_mask)

    if "b_mean_edge_mwp1" in requested_features:
        score_maps["b_mean_edge_mwp1"] = (sobel_magnitude(mean_gm), gm_mask)

    if "c_corr_edge_mwp1" in requested_features or "e_corr_topk_no_edge" in requested_features:
        corr_map = compute_correlation_map(train, gm_mask)
        corr_base = corr_source_map(corr_map).astype(np.float32)
        if "c_corr_edge_mwp1" in requested_features:
            score_maps["c_corr_edge_mwp1"] = (sobel_magnitude(corr_base), gm_mask)
        if "e_corr_topk_no_edge" in requested_features:
            score_maps["e_corr_topk_no_edge"] = (corr_base, gm_mask)

    t1_mask: Optional[np.ndarray] = None
    t1_edge_score: Optional[np.ndarray] = None
    if has_t1_feature:
        log(f"Seed {seed}: computing T1 common mask and T1 edge score map.")
        t1_mask = compute_t1_common_mask(train)
        if int(t1_mask.sum()) == 0:
            raise ValueError("T1 common mask is empty. Lower T1_MASK_MIN_FRACTION or T1_NONZERO_THRESHOLD.")
        t1_edge_score = compute_mean_subject_sobel(train, "t1")
        score_maps["f_direct_edge_t1"] = (t1_edge_score, t1_mask)

    topk_values = unique_topk_values()
    masks: Dict[str, Dict[str, np.ndarray]] = {feature: {} for feature in config.FEATURE_TYPES}

    for feature in config.FEATURE_TYPES:
        if feature == "d_whole_gm_pca":
            masks[feature][whole_key()] = gm_mask.copy()
            continue
        if feature not in score_maps:
            raise ValueError(f"Unsupported feature type: {feature}")
        score, valid = score_maps[feature]
        for top_k in topk_values:
            masks[feature][topk_key(top_k)] = make_topk_mask(score, valid, top_k)

    gm_crop = compute_crop_slices(gm_mask)
    crop_slices: Dict[str, Tuple[slice, slice, slice]] = {}
    for feature in config.FEATURE_TYPES:
        if feature == "f_direct_edge_t1":
            if t1_mask is None:
                raise ValueError("T1 mask is unavailable for f_direct_edge_t1.")
            crop_slices[feature] = compute_crop_slices(t1_mask)
        else:
            crop_slices[feature] = gm_crop

    return SeedContext(
        seed=seed,
        train=train,
        val=val,
        test=test,
        gm_shape=gm_shape,
        t1_shape=t1_shape,
        gm_mask=gm_mask,
        t1_mask=t1_mask,
        masks=masks,
        crop_slices=crop_slices,
    )


# -----------------------------------------------------------------------------
# Feature extraction and metrics
# -----------------------------------------------------------------------------


def feature_requires_topk(feature_type: str) -> bool:
    return feature_type in config.TOPK_FEATURE_TYPES


def get_mask(ctx: SeedContext, feature_type: str, params: Dict[str, Any]) -> Tuple[np.ndarray, float]:
    if feature_type == "d_whole_gm_pca":
        return ctx.masks[feature_type][whole_key()], float("nan")
    top_k = int(params["top_k"])
    return ctx.masks[feature_type][topk_key(top_k)], float(top_k)


def make_feature_volume(rec: SubjectRecord, feature_type: str) -> np.ndarray:
    if feature_type == "a_direct_edge_mwp1":
        return sobel_magnitude(load_processed_image(rec, "gm"))
    if feature_type in ("b_mean_edge_mwp1", "c_corr_edge_mwp1", "d_whole_gm_pca", "e_corr_topk_no_edge"):
        return load_processed_image(rec, "gm")
    if feature_type == "f_direct_edge_t1":
        return sobel_magnitude(load_processed_image(rec, "t1"))
    raise ValueError(f"Unsupported feature type: {feature_type}")


def extract_feature_vector(rec: SubjectRecord, feature_type: str, mask: np.ndarray) -> np.ndarray:
    volume = make_feature_volume(rec, feature_type)
    vec = volume[mask]
    return np.asarray(vec, dtype=np.float32)


def extract_feature_matrix(records: Sequence[SubjectRecord], feature_type: str, mask: np.ndarray, n_jobs: int) -> np.ndarray:
    if n_jobs <= 1:
        rows = [extract_feature_vector(rec, feature_type, mask) for rec in records]
    else:
        rows = Parallel(n_jobs=n_jobs, prefer="threads", require="sharedmem")(
            delayed(extract_feature_vector)(rec, feature_type, mask) for rec in records
        )
    return np.vstack(rows).astype(np.float32, copy=False)


def labels_array(records: Sequence[SubjectRecord]) -> np.ndarray:
    return np.asarray([rec.label for rec in records], dtype=np.int64)


def safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, score))
    except ValueError:
        return float("nan")


def compute_metrics(y_true: np.ndarray, score: np.ndarray, pred: np.ndarray, prefix: str) -> Dict[str, float]:
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        f"{prefix}_auc": safe_auc(y_true, score),
        f"{prefix}_acc": float(accuracy_score(y_true, pred)),
        f"{prefix}_bacc": float(balanced_accuracy_score(y_true, pred)),
        f"{prefix}_sensitivity": float(sensitivity),
        f"{prefix}_specificity": float(specificity),
        f"{prefix}_f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def best_selected_flags(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[int, str, str], List[int]] = {}
    for idx, rec in enumerate(records):
        key = (int(rec["seed"]), str(rec["feature_type"]), str(rec["model"]))
        grouped.setdefault(key, []).append(idx)

    for rec in records:
        rec["selected_by_val_auc"] = False

    for _, indices in grouped.items():
        best_idx = max(
            indices,
            key=lambda i: -np.inf if pd.isna(records[i].get("val_auc", np.nan)) else float(records[i]["val_auc"]),
        )
        records[best_idx]["selected_by_val_auc"] = True
    return records


# -----------------------------------------------------------------------------
# Traditional machine learning
# -----------------------------------------------------------------------------


def model_tuples_for_feature(model_name: str, feature_type: str) -> List[Dict[str, Any]]:
    if feature_type == "d_whole_gm_pca":
        if model_name == "pca_linear_svm":
            return [dict(x) for x in config.SVM_TUPLES_WHOLE_GM]
        if model_name == "pca_logistic_regression":
            return [dict(x) for x in config.LOGREG_TUPLES_WHOLE_GM]
    else:
        if model_name == "pca_linear_svm":
            return [dict(x) for x in config.SVM_TUPLES_TOPK]
        if model_name == "pca_logistic_regression":
            return [dict(x) for x in config.LOGREG_TUPLES_TOPK]
    raise ValueError(f"Unsupported model/feature combination: {model_name}, {feature_type}")


def train_eval_traditional_one(
    seed: int,
    feature_type: str,
    model_name: str,
    tuple_index: int,
    params: Dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    set_global_seed(seed)

    n_components = int(params["pca_components"])
    n_components = min(n_components, x_train.shape[0] - 1, x_train.shape[1])
    if n_components < 1:
        raise ValueError("PCA component count is less than 1.")

    scaler = StandardScaler(copy=True)
    x_train_s = scaler.fit_transform(x_train)
    x_val_s = scaler.transform(x_val)
    x_test_s = scaler.transform(x_test)

    pca = PCA(
        n_components=n_components,
        svd_solver=config.PCA_SVD_SOLVER,
        random_state=config.PCA_RANDOM_STATE,
    )
    x_train_p = pca.fit_transform(x_train_s)
    x_val_p = pca.transform(x_val_s)
    x_test_p = pca.transform(x_test_s)

    if model_name == "pca_linear_svm":
        clf = LinearSVC(
            C=float(params["C"]),
            class_weight=config.CLASS_WEIGHT,
            max_iter=int(config.SVM_MAX_ITER),
            random_state=seed,
        )
        clf.fit(x_train_p, y_train)
        val_score = clf.decision_function(x_val_p)
        test_score = clf.decision_function(x_test_p)
        val_pred = (val_score >= 0).astype(int)
        test_pred = (test_score >= 0).astype(int)
    elif model_name == "pca_logistic_regression":
        clf = LogisticRegression(
            C=float(params["C"]),
            penalty="l2",
            solver="lbfgs",
            class_weight=config.CLASS_WEIGHT,
            max_iter=int(config.LOGREG_MAX_ITER),
            random_state=seed,
        )
        clf.fit(x_train_p, y_train)
        val_score = clf.predict_proba(x_val_p)[:, 1]
        test_score = clf.predict_proba(x_test_p)[:, 1]
        val_pred = (val_score >= 0.5).astype(int)
        test_pred = (test_score >= 0.5).astype(int)
    else:
        raise ValueError(f"Unsupported traditional model: {model_name}")

    top_k_value = params.get("top_k", np.nan)
    record: Dict[str, Any] = {
        "seed": seed,
        "feature_type": feature_type,
        "model": model_name,
        "tuple_index": tuple_index,
        "top_k": top_k_value,
        "pca_components": int(params["pca_components"]),
        "params": json.dumps(params, sort_keys=True),
        "gpu_id": np.nan,
        "epochs_ran": np.nan,
        "best_val_auc_during_training": np.nan,
    }
    record.update(compute_metrics(y_val, val_score, val_pred, "val"))
    record.update(compute_metrics(y_test, test_score, test_pred, "test"))
    return record


def run_traditional_for_seed(ctx: SeedContext) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    y_train = labels_array(ctx.train)
    y_val = labels_array(ctx.val)
    y_test = labels_array(ctx.test)
    model_names = ["pca_linear_svm", "pca_logistic_regression"]
    feature_jobs = max(1, int(config.CPU_N_JOBS))

    for feature_type in config.RUN_TRADITIONAL_FEATURE_TYPES:
        if feature_type == "d_whole_gm_pca":
            extraction_keys = [whole_key()]
        else:
            extraction_keys = [topk_key(k) for k in unique_topk_values()]

        for key in extraction_keys:
            mask = ctx.masks[feature_type][key]
            key_text = "whole" if key == whole_key() else key.replace("top_", "top_k=")
            log(f"Seed {ctx.seed}: extracting ML features for {feature_type}, {key_text}.")
            x_train = extract_feature_matrix(ctx.train, feature_type, mask, feature_jobs)
            x_val = extract_feature_matrix(ctx.val, feature_type, mask, feature_jobs)
            x_test = extract_feature_matrix(ctx.test, feature_type, mask, feature_jobs)

            tasks: List[Tuple[str, int, Dict[str, Any]]] = []
            for model_name in model_names:
                for tuple_index, params in enumerate(model_tuples_for_feature(model_name, feature_type)):
                    if feature_type == "d_whole_gm_pca" or topk_key(int(params["top_k"])) == key:
                        tasks.append((model_name, tuple_index, dict(params)))

            log(f"Seed {ctx.seed}: fitting {len(tasks)} ML task(s) for {feature_type}, {key_text}.")
            if int(config.ML_PARALLEL_JOBS) > 1 and len(tasks) > 1:
                new_records = Parallel(n_jobs=int(config.ML_PARALLEL_JOBS), prefer="threads", require="sharedmem")(
                    delayed(train_eval_traditional_one)(
                        ctx.seed,
                        feature_type,
                        model_name,
                        tuple_index,
                        params,
                        x_train,
                        y_train,
                        x_val,
                        y_val,
                        x_test,
                        y_test,
                    )
                    for model_name, tuple_index, params in tasks
                )
            else:
                new_records = [
                    train_eval_traditional_one(
                        ctx.seed,
                        feature_type,
                        model_name,
                        tuple_index,
                        params,
                        x_train,
                        y_train,
                        x_val,
                        y_val,
                        x_test,
                        y_test,
                    )
                    for model_name, tuple_index, params in tasks
                ]

            records.extend(new_records)
            log(f"Seed {ctx.seed}: finished ML tasks for {feature_type}, {key_text}.")
            del x_train, x_val, x_test
            gc.collect()

    return records


# -----------------------------------------------------------------------------
# CNN
# -----------------------------------------------------------------------------


class EdgeVolumeDataset(Dataset):
    def __init__(
        self,
        records: Sequence[SubjectRecord],
        feature_type: str,
        mask: np.ndarray,
        crop_slices: Tuple[slice, slice, slice],
        value_mean: float,
        value_std: float,
    ) -> None:
        self.records = list(records)
        self.feature_type = feature_type
        self.mask = np.asarray(mask, dtype=bool)
        self.crop_slices = crop_slices
        self.value_mean = float(value_mean)
        self.value_std = float(value_std) if value_std > 0 else 1.0

    def __len__(self) -> int:
        return len(self.records)

    def _make_volume(self, rec: SubjectRecord) -> np.ndarray:
        volume = make_feature_volume(rec, self.feature_type)
        sparse = np.zeros_like(volume, dtype=np.float32)
        sparse[self.mask] = (volume[self.mask] - self.value_mean) / self.value_std
        crop = sparse[self.crop_slices]
        return np.asarray(crop, dtype=np.float32)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[index]
        volume = self._make_volume(rec)
        x = torch.from_numpy(volume[None, ...])
        y = torch.tensor(float(rec.label), dtype=torch.float32)
        return x, y


class Small3DCNN(nn.Module):
    def __init__(self, base_channels: int, dropout: float) -> None:
        super().__init__()
        c = int(base_channels)
        self.net = nn.Sequential(
            nn.Conv3d(1, c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(c, c * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(2),
            nn.Conv3d(c * 2, c * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(c * 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def compute_cnn_value_stats(records: Sequence[SubjectRecord], feature_type: str, mask: np.ndarray) -> Tuple[float, float]:
    count = 0
    total = 0.0
    total2 = 0.0

    for rec in records:
        values = make_feature_volume(rec, feature_type)[mask]
        values64 = values.astype(np.float64)
        count += int(values64.size)
        total += float(values64.sum())
        total2 += float(np.square(values64).sum())

    mean = total / max(count, 1)
    variance = total2 / max(count, 1) - mean * mean
    std = math.sqrt(max(variance, 1e-12))
    return float(mean), float(std)


def make_loader(dataset: Dataset, train: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(0)
    return DataLoader(
        dataset,
        batch_size=int(config.CNN_BATCH_SIZE),
        shuffle=train,
        num_workers=int(config.CNN_NUM_WORKERS),
        pin_memory=torch.cuda.is_available(),
        generator=generator if train else None,
    )


def predict_cnn(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: List[np.ndarray] = []
    scores: List[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            scores.append(prob)
            labels.append(y.numpy())
    y_true = np.concatenate(labels).astype(int)
    y_score = np.concatenate(scores).astype(np.float64)
    return y_true, y_score


def cnn_tuples_for_feature(feature_type: str) -> List[Dict[str, Any]]:
    if feature_type == "d_whole_gm_pca":
        return [dict(x) for x in config.CNN_TUPLES_WHOLE_GM]
    return [dict(x) for x in config.CNN_TUPLES_TOPK]


def amp_autocast(device: torch.device):
    return torch.amp.autocast(device.type, enabled=bool(config.CNN_USE_AMP) and device.type == "cuda")


def make_grad_scaler(device: torch.device):
    return torch.amp.GradScaler(device.type, enabled=bool(config.CNN_USE_AMP) and device.type == "cuda")


def run_cnn_one(
    ctx: SeedContext,
    feature_type: str,
    tuple_index: int,
    params: Dict[str, Any],
    gpu_id: Optional[int],
) -> Dict[str, Any]:
    seed = ctx.seed + tuple_index * 101
    set_global_seed(seed)

    mask, top_k_value = get_mask(ctx, feature_type, params)
    top_k_text = "whole" if pd.isna(top_k_value) else f"top_k={int(top_k_value)}"
    gpu_text = "CPU" if gpu_id is None else f"GPU {gpu_id}"
    task_text = f"Seed {ctx.seed}: CNN {feature_type}, tuple={tuple_index}, {top_k_text}, device={gpu_text}"
    log(f"{task_text}: starting.")

    value_mean, value_std = compute_cnn_value_stats(ctx.train, feature_type, mask)
    crop_slices = ctx.crop_slices[feature_type]

    train_ds = EdgeVolumeDataset(ctx.train, feature_type, mask, crop_slices, value_mean, value_std)
    val_ds = EdgeVolumeDataset(ctx.val, feature_type, mask, crop_slices, value_mean, value_std)
    test_ds = EdgeVolumeDataset(ctx.test, feature_type, mask, crop_slices, value_mean, value_std)

    train_loader = make_loader(train_ds, train=True)
    val_loader = make_loader(val_ds, train=False)
    test_loader = make_loader(test_ds, train=False)

    if torch.cuda.is_available() and gpu_id is not None:
        torch.cuda.set_device(int(gpu_id))
        device = torch.device(f"cuda:{int(gpu_id)}")
    else:
        device = torch.device("cpu")

    model = Small3DCNN(
        base_channels=int(params["base_channels"]),
        dropout=float(config.CNN_DROPOUT),
    ).to(device)

    y_train = labels_array(ctx.train)
    positives = float((y_train == 1).sum())
    negatives = float((y_train == 0).sum())
    pos_weight_value = negatives / max(positives, 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_value], device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    scaler = make_grad_scaler(device)

    best_auc = -np.inf
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_epochs = 0
    epochs_ran = 0

    for epoch in range(1, int(config.CNN_EPOCHS) + 1):
        epochs_ran = epoch
        model.train()
        loss_sum = 0.0
        batch_count = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu())
            batch_count += 1

        y_val, val_score = predict_cnn(model, val_loader, device)
        val_auc = safe_auc(y_val, val_score)
        score_for_selection = -np.inf if pd.isna(val_auc) else val_auc
        improved = score_for_selection > best_auc
        if improved:
            best_auc = score_for_selection
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        should_log_epoch = (
            bool(config.LOG_CNN_EPOCHS)
            and (epoch == 1 or epoch % int(config.LOG_CNN_EVERY_N_EPOCHS) == 0 or bad_epochs >= int(config.CNN_PATIENCE))
        )
        if should_log_epoch:
            mean_loss = loss_sum / max(batch_count, 1)
            best_text = "nan" if best_auc == -np.inf else f"{best_auc:.4f}"
            val_text = "nan" if pd.isna(val_auc) else f"{val_auc:.4f}"
            log(
                f"{task_text}: epoch {epoch:03d}/{int(config.CNN_EPOCHS)}, "
                f"loss={mean_loss:.4f}, val_auc={val_text}, "
                f"best={best_text}, patience={bad_epochs}/{int(config.CNN_PATIENCE)}."
            )

        if bad_epochs >= int(config.CNN_PATIENCE):
            log(f"{task_text}: early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    y_val, val_score = predict_cnn(model, val_loader, device)
    y_test, test_score = predict_cnn(model, test_loader, device)
    val_pred = (val_score >= float(config.CNN_THRESHOLD)).astype(int)
    test_pred = (test_score >= float(config.CNN_THRESHOLD)).astype(int)

    record: Dict[str, Any] = {
        "seed": ctx.seed,
        "feature_type": feature_type,
        "model": "small_3d_cnn",
        "tuple_index": tuple_index,
        "top_k": top_k_value,
        "pca_components": np.nan,
        "params": json.dumps(params, sort_keys=True),
        "gpu_id": np.nan if gpu_id is None else int(gpu_id),
        "epochs_ran": int(epochs_ran),
        "best_val_auc_during_training": float(best_auc) if best_auc != -np.inf else np.nan,
    }
    record.update(compute_metrics(y_val, val_score, val_pred, "val"))
    record.update(compute_metrics(y_test, test_score, test_pred, "test"))

    log(f"{task_text}: finished, val_auc={record['val_auc']:.4f}, test_auc={record['test_auc']:.4f}.")

    del model, train_loader, val_loader, test_loader, train_ds, val_ds, test_ds
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return record


def run_cnn_for_seed(ctx: SeedContext, gpu_id: Optional[int]) -> List[Dict[str, Any]]:
    tasks: List[Tuple[str, int, Dict[str, Any]]] = []
    for feature_type in config.RUN_CNN_FEATURE_TYPES:
        for tuple_index, params in enumerate(cnn_tuples_for_feature(feature_type)):
            tasks.append((feature_type, tuple_index, dict(params)))

    gpu_text = "CPU" if gpu_id is None else f"GPU {gpu_id}"
    log(f"Seed {ctx.seed}: running {len(tasks)} CNN task(s) on {gpu_text}.")
    records: List[Dict[str, Any]] = []
    for task_number, (feature_type, tuple_index, params) in enumerate(tasks, start=1):
        top_text = "whole" if feature_type == "d_whole_gm_pca" else f"top_k={params['top_k']}"
        log(f"Seed {ctx.seed}: CNN task {task_number}/{len(tasks)} on {gpu_text}: {feature_type}, tuple={tuple_index}, {top_text}.")
        records.append(run_cnn_one(ctx, feature_type, tuple_index, params, gpu_id))
    log(f"Seed {ctx.seed}: finished all CNN tasks on {gpu_text}.")
    return records


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------


def make_summary(df: pd.DataFrame) -> pd.DataFrame:
    selected = df[df["selected_by_val_auc"] == True].copy()
    metrics = [
        "test_auc",
        "test_acc",
        "test_bacc",
        "test_sensitivity",
        "test_specificity",
        "test_f1",
        "val_auc",
        "val_bacc",
    ]
    grouped = selected.groupby(["feature_type", "model"], dropna=False)
    rows: List[Dict[str, Any]] = []
    for (feature_type, model), group in grouped:
        row: Dict[str, Any] = {
            "feature_type": feature_type,
            "model": model,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in metrics:
            row[f"mean_{metric}"] = float(group[metric].mean())
            row[f"std_{metric}"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def write_performance(output_dir: Path, records: List[Dict[str, Any]]) -> None:
    records = best_selected_flags(records)
    df = pd.DataFrame(records)
    selected = df[df["selected_by_val_auc"] == True].copy()
    summary = make_summary(df)

    output_path = output_dir / config.PERFORMANCE_FILENAME
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="all_results", index=False)
        selected.to_excel(writer, sheet_name="selected_results", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)


# -----------------------------------------------------------------------------
# Main program
# -----------------------------------------------------------------------------


def main() -> None:
    set_global_seed(0)
    time_tag = datetime.now().strftime(config.TIME_TAG_FORMAT)
    output_dir = config.OUTPUT_ROOT / time_tag
    output_dir.mkdir(parents=True, exist_ok=False)

    log(f"Output directory: {output_dir}")
    log(
        "Runtime configuration: "
        f"CPU_N_JOBS={config.CPU_N_JOBS}, "
        f"ML_PARALLEL_JOBS={config.ML_PARALLEL_JOBS}, "
        f"GPU_IDS={config.GPU_IDS}, "
        f"GPU_PARALLEL_JOBS={config.GPU_PARALLEL_JOBS}."
    )
    log(f"Supplementary feature routes: {config.FEATURE_TYPES}.")

    log("Stage 1/5: loading metadata.")
    records = load_records()
    labels = np.asarray([rec.label for rec in records], dtype=int)
    log(f"Subjects: {len(records)}, AD: {int((labels == 1).sum())}, MCI: {int((labels == 0).sum())}.")

    existing_split_json = str(getattr(config, "EXISTING_SPLIT_JSON", "")).strip()
    if existing_split_json:
        log(f"Stage 2/5: loading train/val/test splits from {existing_split_json}.")
        split_map = load_split_json(records)
    else:
        log("Stage 2/5: creating train/val/test splits.")
        split_map: Dict[int, Tuple[List[SubjectRecord], List[SubjectRecord], List[SubjectRecord]]] = {}
        for seed in config.SEEDS:
            split_map[int(seed)] = split_records(records, int(seed))
    save_split_json(output_dir, split_map)
    log(f"Saved split JSON: {output_dir / config.SPLIT_JSON_FILENAME}")

    log("Stage 3/5: building train-only masks and running traditional ML.")
    all_records: List[Dict[str, Any]] = []
    contexts: List[SeedContext] = []
    for seed_number, seed in enumerate(config.SEEDS, start=1):
        train, val, test = split_map[int(seed)]
        log(f"Seed {seed} ({seed_number}/{len(config.SEEDS)}): train={len(train)}, val={len(val)}, test={len(test)}.")
        ctx = build_seed_context(int(seed), train, val, test)
        contexts.append(ctx)
        log(f"Seed {seed}: starting traditional ML block.")
        all_records.extend(run_traditional_for_seed(ctx))
        log(f"Seed {seed}: finished traditional ML block.")
        gc.collect()

    log("Stage 4/5: running CNN blocks with seed-level GPU parallelism.")
    if torch.cuda.is_available() and len(config.GPU_IDS) > 0:
        gpu_ids: List[Optional[int]] = [int(x) for x in config.GPU_IDS]
        n_gpu_jobs = min(int(config.GPU_PARALLEL_JOBS), len(gpu_ids), len(contexts))
        assignments = [(ctx, gpu_ids[i % len(gpu_ids)]) for i, ctx in enumerate(contexts)]
        log(f"CNN seed-level parallelism: {n_gpu_jobs} job(s), assignments={[(ctx.seed, gpu) for ctx, gpu in assignments]}.")
    else:
        n_gpu_jobs = 1
        assignments = [(ctx, None) for ctx in contexts]
        log("CUDA is not available or GPU_IDS is empty; CNN will run on CPU.")

    if n_gpu_jobs > 1 and len(assignments) > 1:
        cnn_record_groups = Parallel(n_jobs=n_gpu_jobs, prefer="threads", require="sharedmem")(
            delayed(run_cnn_for_seed)(ctx, gpu_id) for ctx, gpu_id in assignments
        )
        for group in cnn_record_groups:
            all_records.extend(group)
    else:
        for ctx, gpu_id in assignments:
            all_records.extend(run_cnn_for_seed(ctx, gpu_id))

    contexts.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("Stage 5/5: writing performance workbook.")
    write_performance(output_dir, all_records)
    log(f"Finished. Results written to: {output_dir}")


if __name__ == "__main__":
    main()
