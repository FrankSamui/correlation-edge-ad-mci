#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Explainability analysis v2 for correlation-edge sampling.

Expected project structure:
  vbm_data.xlsx
  GM/<subject>.nii

Outputs:
  explainable_results/explainability_stats.txt
  explainable_results/corr_edge_seed2024_topk30000.nii.gz
  explainable_results/corr_topk_no_edge_seed2024_topk30000.nii.gz
  explainable_results/mask_3d_seed2024_topk30000.png
  ... repeated for seeds 2025 and 2026
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split


METADATA_XLSX = "vbm_data.xlsx"
GM_DIR = "GM"
OUTPUT_DIR = "explainable_results"

SEEDS = [2024, 2025, 2026]
FINAL_TOP_K = 30000

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

GM_THRESHOLD = 0.05
NEIGHBOR_THRESHOLD = 10

MAX_PLOT_POINTS = 35000
PLOT_ELEVATION = 18
PLOT_AZIMUTH = 135

STATS_TXT = "explainability_stats.txt"


@dataclass
class MaskMetrics:
    seed: int
    method: str
    top_k: int
    voxel_count: int
    mean_neighbor_count: float
    median_neighbor_count: float
    proportion_neighbor_ge_threshold: float
    n_components: int
    largest_cluster_fraction: float
    top10_cluster_fraction: float
    median_cluster_size: float


@dataclass
class OverlapMetrics:
    seed: int
    top_k: int
    corr_edge_voxels: int
    corr_topk_voxels: int
    overlap_count: int
    dice: float
    jaccard: float
    non_edge_high_corr_ratio: float


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def load_metadata(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    required = {"subject", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata file is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["subject"] = df["subject"].astype(str)
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["subject"], keep="first").reset_index(drop=True)

    labels = set(df["label"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError("The label column must contain only 0 and 1.")

    return df


def resolve_image_path(subject: str) -> Path:
    base = Path(GM_DIR)
    candidates = [
        base / f"{subject}.nii",
        base / f"{subject}.nii.gz",
        base / subject,
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find GM image for subject {subject} under {GM_DIR}/")


def load_image_float32(subject: str) -> np.ndarray:
    img = nib.load(str(resolve_image_path(subject)))
    return np.asarray(img.dataobj, dtype=np.float32)


def load_reference_image(subject: str) -> nib.Nifti1Image:
    return nib.load(str(resolve_image_path(subject)))


def verify_geometry(subjects: Iterable[str]) -> Tuple[Tuple[int, int, int], str]:
    subjects = list(subjects)
    if not subjects:
        raise ValueError("No subjects are available for geometry verification.")

    reference_subject = subjects[0]
    ref_img = load_reference_image(reference_subject)
    ref_shape = tuple(ref_img.shape)
    ref_affine = ref_img.affine.copy()

    for idx, subject in enumerate(subjects, start=1):
        img = load_reference_image(subject)
        if tuple(img.shape) != ref_shape:
            raise ValueError(f"GM shape mismatch: {subject} has {tuple(img.shape)}, expected {ref_shape}")
        if not np.allclose(img.affine, ref_affine, atol=1e-4):
            raise ValueError(f"GM affine mismatch detected for subject {subject}.")
        if idx % 200 == 0:
            log(f"Verified geometry for {idx}/{len(subjects)} subjects.")

    return ref_shape, reference_subject


def create_splits(df: pd.DataFrame) -> Dict[int, Dict[str, List[str]]]:
    subjects = df["subject"].to_numpy()
    labels = df["label"].to_numpy()
    splits: Dict[int, Dict[str, List[str]]] = {}

    for seed in SEEDS:
        train_subjects, temp_subjects, _, temp_labels = train_test_split(
            subjects,
            labels,
            test_size=(1.0 - TRAIN_RATIO),
            random_state=int(seed),
            stratify=labels,
        )

        relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
        val_subjects, test_subjects, _, _ = train_test_split(
            temp_subjects,
            temp_labels,
            test_size=relative_test_size,
            random_state=int(seed),
            stratify=temp_labels,
        )

        splits[int(seed)] = {
            "train": [str(x) for x in train_subjects],
            "val": [str(x) for x in val_subjects],
            "test": [str(x) for x in test_subjects],
        }

    return splits


def get_labels_for_subjects(df: pd.DataFrame, subjects: List[str]) -> np.ndarray:
    label_map = dict(zip(df["subject"].astype(str), df["label"].astype(int)))
    missing = [subject for subject in subjects if subject not in label_map]
    if missing:
        raise ValueError(f"Some split subjects are missing from metadata, examples: {missing[:5]}")
    return np.asarray([label_map[subject] for subject in subjects], dtype=np.float64)


def compute_train_mean(train_subjects: List[str], shape: Tuple[int, int, int]) -> np.ndarray:
    acc = np.zeros(shape, dtype=np.float64)
    for idx, subject in enumerate(train_subjects, start=1):
        acc += load_image_float32(subject)
        if idx % 100 == 0:
            log(f"  Mean image: loaded {idx}/{len(train_subjects)} training subjects.")
    return (acc / float(len(train_subjects))).astype(np.float32)


def compute_corr_map_streaming(
    train_subjects: List[str],
    train_labels: np.ndarray,
    brain_mask: np.ndarray,
    shape: Tuple[int, int, int],
) -> np.ndarray:
    indices = np.flatnonzero(brain_mask.ravel())
    n_voxels = len(indices)
    n_subjects = len(train_subjects)

    if n_voxels == 0:
        raise ValueError("The GM search mask contains no voxels.")
    if n_subjects != len(train_labels):
        raise ValueError("The number of training subjects and labels does not match.")

    sum_x = np.zeros(n_voxels, dtype=np.float64)
    sum_x2 = np.zeros(n_voxels, dtype=np.float64)
    sum_xy = np.zeros(n_voxels, dtype=np.float64)

    for idx, (subject, label) in enumerate(zip(train_subjects, train_labels), start=1):
        values = load_image_float32(subject).ravel()[indices].astype(np.float64, copy=False)
        sum_x += values
        sum_x2 += values * values
        sum_xy += values * float(label)

        if idx % 100 == 0:
            log(f"  Correlation map: loaded {idx}/{len(train_subjects)} training subjects.")

    y = train_labels.astype(np.float64)
    n = float(n_subjects)
    sum_y = float(np.sum(y))
    sum_y2 = float(np.sum(y * y))

    numerator = sum_xy - (sum_x * sum_y / n)
    denom_x = sum_x2 - (sum_x * sum_x / n)
    denom_y = sum_y2 - (sum_y * sum_y / n)
    denominator = np.sqrt(np.maximum(denom_x, 0.0) * max(denom_y, 0.0))

    corr_values = np.zeros(n_voxels, dtype=np.float32)
    valid = denominator > 1e-12
    corr_values[valid] = (numerator[valid] / denominator[valid]).astype(np.float32)
    corr_values[~np.isfinite(corr_values)] = 0.0

    corr_flat = np.zeros(np.prod(shape), dtype=np.float32)
    corr_flat[indices] = corr_values
    return corr_flat.reshape(shape)


def sobel_magnitude(volume: np.ndarray) -> np.ndarray:
    volume = volume.astype(np.float32, copy=False)
    sx = ndimage.sobel(volume, axis=0, mode="constant")
    sy = ndimage.sobel(volume, axis=1, mode="constant")
    sz = ndimage.sobel(volume, axis=2, mode="constant")
    return np.sqrt(sx * sx + sy * sy + sz * sz).astype(np.float32)


def topk_mask(score_map: np.ndarray, valid_mask: np.ndarray, k: int) -> np.ndarray:
    flat_scores = score_map.ravel()
    valid_indices = np.flatnonzero(valid_mask.ravel())
    if len(valid_indices) == 0:
        raise ValueError("Valid mask contains no voxels.")

    k = min(int(k), len(valid_indices))
    scores = flat_scores[valid_indices]

    if k == len(valid_indices):
        selected = valid_indices
    else:
        kth = len(scores) - k
        selected_local = np.argpartition(scores, kth)[kth:]
        selected = valid_indices[selected_local]

    mask = np.zeros(flat_scores.shape, dtype=bool)
    mask[selected] = True
    return mask.reshape(score_map.shape)


def compute_mask_metrics(mask: np.ndarray, seed: int, method: str) -> MaskMetrics:
    mask = mask.astype(bool)
    voxel_count = int(mask.sum())

    if voxel_count == 0:
        return MaskMetrics(
            seed=int(seed),
            method=method,
            top_k=int(FINAL_TOP_K),
            voxel_count=0,
            mean_neighbor_count=math.nan,
            median_neighbor_count=math.nan,
            proportion_neighbor_ge_threshold=math.nan,
            n_components=0,
            largest_cluster_fraction=math.nan,
            top10_cluster_fraction=math.nan,
            median_cluster_size=math.nan,
        )

    kernel = np.ones((3, 3, 3), dtype=np.uint8)
    kernel[1, 1, 1] = 0
    neighbor_map = ndimage.convolve(mask.astype(np.uint8), kernel, mode="constant", cval=0)
    neighbor_values = neighbor_map[mask].astype(np.float64)

    structure = np.ones((3, 3, 3), dtype=np.uint8)
    labels, n_components = ndimage.label(mask, structure=structure)
    component_sizes = np.bincount(labels.ravel())[1:]

    if len(component_sizes) == 0:
        largest_fraction = math.nan
        top10_fraction = math.nan
        median_cluster_size = math.nan
    else:
        sizes_sorted = np.sort(component_sizes)[::-1]
        largest_fraction = float(sizes_sorted[0] / voxel_count)
        top10_fraction = float(sizes_sorted[:10].sum() / voxel_count)
        median_cluster_size = float(np.median(component_sizes))

    return MaskMetrics(
        seed=int(seed),
        method=str(method),
        top_k=int(FINAL_TOP_K),
        voxel_count=voxel_count,
        mean_neighbor_count=float(np.mean(neighbor_values)),
        median_neighbor_count=float(np.median(neighbor_values)),
        proportion_neighbor_ge_threshold=float(np.mean(neighbor_values >= NEIGHBOR_THRESHOLD)),
        n_components=int(n_components),
        largest_cluster_fraction=largest_fraction,
        top10_cluster_fraction=top10_fraction,
        median_cluster_size=median_cluster_size,
    )


def compute_overlap_metrics(mask_c: np.ndarray, mask_e: np.ndarray, seed: int) -> OverlapMetrics:
    c = mask_c.astype(bool)
    e = mask_e.astype(bool)

    c_count = int(c.sum())
    e_count = int(e.sum())
    overlap = int(np.logical_and(c, e).sum())
    union = int(np.logical_or(c, e).sum())

    dice = (2.0 * overlap / (c_count + e_count)) if (c_count + e_count) else math.nan
    jaccard = (overlap / union) if union else math.nan
    non_edge_ratio = (1.0 - overlap / e_count) if e_count else math.nan

    return OverlapMetrics(
        seed=int(seed),
        top_k=int(FINAL_TOP_K),
        corr_edge_voxels=c_count,
        corr_topk_voxels=e_count,
        overlap_count=overlap,
        dice=float(dice),
        jaccard=float(jaccard),
        non_edge_high_corr_ratio=float(non_edge_ratio),
    )


def save_nifti_mask(mask: np.ndarray, reference_subject: str, output_path: Path) -> None:
    ref = load_reference_image(reference_subject)
    out = nib.Nifti1Image(mask.astype(np.uint8), affine=ref.affine, header=ref.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, str(output_path))


def sample_points(mask: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    coords = np.argwhere(mask)
    if len(coords) > max_points:
        selected = rng.choice(len(coords), size=max_points, replace=False)
        coords = coords[selected]
    return coords


def save_seed_png(mask_c: np.ndarray, mask_e: np.ndarray, seed: int, output_path: Path) -> None:
    rng = np.random.default_rng(int(seed))
    c_points = sample_points(mask_c, MAX_PLOT_POINTS, rng)
    e_points = sample_points(mask_e, MAX_PLOT_POINTS, rng)

    fig = plt.figure(figsize=(14, 7))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    if len(c_points):
        ax1.scatter(c_points[:, 0], c_points[:, 1], c_points[:, 2], s=0.35, alpha=0.35)
    ax1.set_title(f"Correlation-edge\nseed={seed}, n={int(mask_c.sum())}")
    ax1.view_init(elev=PLOT_ELEVATION, azim=PLOT_AZIMUTH)
    ax1.set_axis_off()

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    if len(e_points):
        ax2.scatter(e_points[:, 0], e_points[:, 1], e_points[:, 2], s=0.35, alpha=0.35)
    ax2.set_title(f"Correlation top-k without edge\nseed={seed}, n={int(mask_e.sum())}")
    ax2.view_init(elev=PLOT_ELEVATION, azim=PLOT_AZIMUTH)
    ax2.set_axis_off()

    fig.suptitle(f"Mask 3D view, top-k={FINAL_TOP_K}", y=0.95)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def format_mean_sd(values: np.ndarray) -> str:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return "NA"
    if len(values) == 1:
        return f"{values.mean():.6f}"
    return f"{values.mean():.6f} ± {values.std(ddof=1):.6f}"


def paired_wilcoxon(metric_df: pd.DataFrame, metric_name: str) -> Tuple[float, float]:
    pivot = metric_df.pivot_table(index="seed", columns="method", values=metric_name)
    if "corr_edge" not in pivot.columns or "corr_topk_no_edge" not in pivot.columns:
        return math.nan, math.nan

    paired = pivot[["corr_edge", "corr_topk_no_edge"]].dropna()
    if len(paired) < 2:
        return math.nan, math.nan

    try:
        stat, p_value = wilcoxon(
            paired["corr_edge"],
            paired["corr_topk_no_edge"],
            zero_method="wilcox",
        )
        return float(stat), float(p_value)
    except ValueError:
        return math.nan, math.nan


def write_stats_txt(output_path: Path, metric_df: pd.DataFrame, overlap_df: pd.DataFrame) -> None:
    lines: List[str] = []
    lines.append("Explainability analysis: correlation-edge versus correlation top-k without edge")
    lines.append("=" * 92)
    lines.append("")
    lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Seeds: {SEEDS}")
    lines.append(f"Top-k: {FINAL_TOP_K}")
    lines.append(f"Neighbor threshold: >= {NEIGHBOR_THRESHOLD} selected voxels in the 26-neighborhood")
    lines.append("")
    lines.append("Hypothesis")
    lines.append("-" * 92)
    lines.append("Correlation top-k without edge is expected to show stronger voxel aggregation.")
    lines.append("Correlation-edge is expected to show lower local density and lower large-cluster concentration.")
    lines.append("A high non-edge high-correlation ratio indicates that many top-correlation voxels are not edge voxels.")
    lines.append("")

    metrics = [
        "mean_neighbor_count",
        "median_neighbor_count",
        "proportion_neighbor_ge_threshold",
        "n_components",
        "largest_cluster_fraction",
        "top10_cluster_fraction",
        "median_cluster_size",
    ]

    lines.append("Summary across three seeds")
    lines.append("-" * 92)
    for metric in metrics:
        lines.append(f"\n{metric}")
        for method in ["corr_edge", "corr_topk_no_edge"]:
            values = metric_df.loc[metric_df["method"] == method, metric].to_numpy()
            lines.append(f"  {method}: {format_mean_sd(values)}")
        stat, p_value = paired_wilcoxon(metric_df, metric)
        lines.append(f"  paired Wilcoxon: statistic={stat:.6g}, p={p_value:.6g}")

    lines.append("")
    lines.append("Overlap between corr-topK and corr-edge")
    lines.append("-" * 92)
    for metric in ["dice", "jaccard", "non_edge_high_corr_ratio", "overlap_count"]:
        values = overlap_df[metric].to_numpy()
        lines.append(f"{metric}: {format_mean_sd(values)}")

    lines.append("")
    lines.append("Per-seed mask metrics")
    lines.append("-" * 92)
    lines.append(metric_df.to_string(index=False))

    lines.append("")
    lines.append("Per-seed overlap metrics")
    lines.append("-" * 92)
    lines.append(overlap_df.to_string(index=False))

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"Output directory: {output_dir}")
    log("Stage 1/5: loading metadata and creating reproducible splits.")
    df = load_metadata(METADATA_XLSX)
    splits = create_splits(df)

    all_subjects = sorted(df["subject"].astype(str).tolist())
    log(f"Subjects: {len(all_subjects)}, AD: {int((df['label'] == 1).sum())}, MCI: {int((df['label'] == 0).sum())}.")

    log("Stage 2/5: verifying image geometry.")
    shape, reference_subject = verify_geometry(all_subjects)
    log(f"Reference subject: {reference_subject}, image shape: {shape}")

    metric_records: List[MaskMetrics] = []
    overlap_records: List[OverlapMetrics] = []

    log("Stage 3/5: computing seed-specific masks.")
    for seed in SEEDS:
        train_subjects = splits[int(seed)]["train"]
        train_labels = get_labels_for_subjects(df, train_subjects)

        log(f"Seed {seed}: train={len(train_subjects)}, val={len(splits[int(seed)]['val'])}, test={len(splits[int(seed)]['test'])}.")
        log(f"Seed {seed}: computing training mean image.")
        mean_img = compute_train_mean(train_subjects, shape)

        brain_mask = mean_img > float(GM_THRESHOLD)
        log(f"Seed {seed}: GM search voxels={int(brain_mask.sum())}.")

        log(f"Seed {seed}: computing Pearson correlation map.")
        corr_map = compute_corr_map_streaming(train_subjects, train_labels, brain_mask, shape)
        abs_corr = np.abs(corr_map).astype(np.float32)

        log(f"Seed {seed}: computing correlation-edge score.")
        corr_edge_score = sobel_magnitude(abs_corr)

        log(f"Seed {seed}: selecting top-k masks.")
        mask_c = topk_mask(corr_edge_score, brain_mask, FINAL_TOP_K)
        mask_e = topk_mask(abs_corr, brain_mask, FINAL_TOP_K)

        metric_records.append(compute_mask_metrics(mask_c, seed, "corr_edge"))
        metric_records.append(compute_mask_metrics(mask_e, seed, "corr_topk_no_edge"))
        overlap_records.append(compute_overlap_metrics(mask_c, mask_e, seed))

        log(f"Seed {seed}: saving NIfTI masks and PNG.")
        corr_edge_nii = output_dir / f"corr_edge_seed{seed}_topk{FINAL_TOP_K}.nii.gz"
        corr_topk_nii = output_dir / f"corr_topk_no_edge_seed{seed}_topk{FINAL_TOP_K}.nii.gz"
        png_path = output_dir / f"mask_3d_seed{seed}_topk{FINAL_TOP_K}.png"

        save_nifti_mask(mask_c, reference_subject, corr_edge_nii)
        save_nifti_mask(mask_e, reference_subject, corr_topk_nii)
        save_seed_png(mask_c, mask_e, seed, png_path)

        log(f"Seed {seed}: saved {corr_edge_nii.name}, {corr_topk_nii.name}, {png_path.name}.")

    log("Stage 4/5: writing statistics.")
    metric_df = pd.DataFrame([record.__dict__ for record in metric_records])
    overlap_df = pd.DataFrame([record.__dict__ for record in overlap_records])

    stats_path = output_dir / STATS_TXT
    write_stats_txt(stats_path, metric_df, overlap_df)
    log(f"Saved: {stats_path}")

    log("Stage 5/5: done.")


if __name__ == "__main__":
    main()
