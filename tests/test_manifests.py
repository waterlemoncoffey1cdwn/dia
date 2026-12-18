"""Tests for leak-free DeepDiabetic manifest generation and integrity."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import imagehash
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from src import config
from src.prepare_data import compute_phash_64, run_pipeline


def _create_distinct_fundus_image(path: Path, seed: int, size: int = 128) -> None:
    """Create a synthetic image with a distinct 64-bit pHash."""
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), dtype=np.uint8)

    # Low-frequency gradient + geometric shapes so pHash differs markedly per seed
    x = np.linspace(0, 255, size, dtype=np.float32)
    y = np.linspace(0, 255, size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    freq_x = 0.04 * (1 + (seed % 5))
    freq_y = 0.04 * (1 + ((seed // 5) % 5))
    phase = (seed * 0.7) % (2 * np.pi)

    base[..., 0] = np.clip(127 + 120 * np.sin(xx * freq_x + phase), 0, 255).astype(np.uint8)
    base[..., 1] = np.clip(127 + 120 * np.cos(yy * freq_y - phase), 0, 255).astype(np.uint8)
    base[..., 2] = np.clip(127 + 120 * np.sin((xx + yy) * 0.03 + phase), 0, 255).astype(np.uint8)

    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)
    for _ in range(4):
        x0, y0 = int(rng.integers(5, size // 2)), int(rng.integers(5, size // 2))
        x1, y1 = int(rng.integers(x0 + 15, size - 2)), int(rng.integers(y0 + 15, size - 2))
        color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        draw.ellipse([x0, y0, x1, y1], fill=color)
    img.save(path)


def _create_near_duplicate(src_path: Path, dst_path: Path) -> None:
    """Create a near-duplicate image by altering a single corner pixel."""
    with Image.open(src_path) as img:
        arr = np.array(img.convert("RGB"))
        arr[0, 0] = (arr[0, 0] + 5) % 255
        Image.fromarray(arr, mode="RGB").save(dst_path)


def _assert_manifest_invariants(
    master_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    project_root: Path,
    hamming_threshold: int = config.PHASH_HAMMING_THRESHOLD,
) -> None:
    """Assert core leak-free, schema, class coverage, and deduplication invariants."""
    expected_cols = config.MANIFEST_COLUMNS
    for df in (master_df, train_df, val_df, test_df):
        assert list(df.columns) == expected_cols

    assert len(master_df) == len(train_df) + len(val_df) + len(test_df)
    assert set(train_df["split"]) == {"train"}
    assert set(val_df["split"]) == {"val"}
    assert set(test_df["split"]) == {"test"}

    # 1. All configured classes must appear in train, val, and test
    expected_classes = set(config.CLASS_NAMES)
    assert set(train_df["label"]) == expected_classes
    assert set(val_df["label"]) == expected_classes
    assert set(test_df["label"]) == expected_classes

    # 2. Zero patient_id overlap across splits (for non-empty patient IDs)
    def _non_empty_pids(df: pd.DataFrame) -> set[str]:
        series = df["patient_id"].dropna().astype(str).str.strip()
        return {pid for pid in series if pid}

    train_pids = _non_empty_pids(train_df)
    val_pids = _non_empty_pids(val_df)
    test_pids = _non_empty_pids(test_df)

    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)

    # 3. Zero exact or near-duplicate 64-bit pHashes across splits
    split_hashes: Dict[str, List[Tuple[str, int]]] = {"train": [], "val": [], "test": []}
    all_exact_hashes: set[str] = set()

    for split_name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        for _, row in df.iterrows():
            img_path = Path(row["image_path"])
            if not img_path.is_absolute():
                img_path = project_root / img_path
            ph_hex, ph_int = compute_phash_64(img_path)
            assert ph_hex not in all_exact_hashes, f"Duplicate exact pHash found: {ph_hex}"
            all_exact_hashes.add(ph_hex)
            split_hashes[split_name].append((ph_hex, ph_int))

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for s1, s2 in pairs:
        for hex1, int1 in split_hashes[s1]:
            for hex2, int2 in split_hashes[s2]:
                dist = (int1 ^ int2).bit_count()
                assert dist > hamming_threshold, (
                    f"Near-duplicate pHash leak across {s1}/{s2}: "
                    f"{hex1} vs {hex2} (hamming={dist})"
                )


def test_prepare_data_end_to_end_synthetic(tmp_path: Path) -> None:
    """Verify unification, DR/DME exclusion, pHash dedup, patient grouping, and summary output."""
    raw_dir = tmp_path / "data" / "raw"
    manifests_dir = tmp_path / "data" / "manifests"
    logs_dir = tmp_path / "outputs" / "logs"

    # Dataset A: Folder-per-class covering all 7 classes with patient left/right eye pairs
    ds_a = raw_dir / "folder_dataset"
    seed_counter = 1
    for cls in config.CLASS_NAMES:
        cls_dir = ds_a / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        # 5 patients per class, each with left & right eye (10 images per class)
        for p_idx in range(5):
            pid = f"{cls.lower()}_p{p_idx}"
            for eye in ("left", "right"):
                img_path = cls_dir / f"{pid}_{eye}.png"
                _create_distinct_fundus_image(img_path, seed=seed_counter)
                seed_counter += 1

    # Add an exact duplicate and a near-duplicate across classes/folders to test pHash dedup
    sample_normal = ds_a / "Normal" / "normal_p0_left.png"
    _create_near_duplicate(sample_normal, ds_a / "Normal" / "dup_exact_like.png")

    # Add a DR image that is a near-duplicate of a DME image -> DR must be excluded
    sample_dme = ds_a / "DME" / "dme_p0_left.png"
    _create_near_duplicate(sample_dme, ds_a / "DR" / "dr_overlapping_with_dme.png")

    # Dataset B: CSV-annotated dataset with explicit DR+DME overlap and patient_id/eye columns
    ds_b = raw_dir / "csv_dataset"
    imgs_b = ds_b / "images"
    imgs_b.mkdir(parents=True, exist_ok=True)

    csv_rows = []
    # Overlap row: both DR=1 and DME=1 -> excluded from DR, assigned DME
    overlap_img = imgs_b / "csv_overlap_001.png"
    _create_distinct_fundus_image(overlap_img, seed=seed_counter)
    seed_counter += 1
    csv_rows.append(
        {
            "image_id": "csv_overlap_001.png",
            "patient_id": "shared_pat_900",
            "eye": "OS",
            "DR": 1,
            "DME": 1,
        }
    )

    # Pure DR row from same patient_id -> must land in the same split as csv_overlap_001
    pure_dr_img = imgs_b / "csv_dr_002.png"
    _create_distinct_fundus_image(pure_dr_img, seed=seed_counter)
    seed_counter += 1
    csv_rows.append(
        {
            "image_id": "images/csv_dr_002.png",
            "patient_id": "shared_pat_900",
            "eye": "OD",
            "DR": 1,
            "DME": 0,
        }
    )
    pd.DataFrame(csv_rows).to_csv(ds_b / "annotations.csv", index=False)

    # Snapshot raw files before running pipeline to verify zero modifications in raw_dir
    raw_snapshot_before = {
        p.relative_to(raw_dir).as_posix(): p.stat().st_size
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file()
    }

    master_df = run_pipeline(
        raw_dir=raw_dir,
        manifests_dir=manifests_dir,
        logs_dir=logs_dir,
        project_root=tmp_path,
        seed=config.SEED,
        hamming_threshold=config.PHASH_HAMMING_THRESHOLD,
    )

    raw_snapshot_after = {
        p.relative_to(raw_dir).as_posix(): p.stat().st_size
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file()
    }
    assert raw_snapshot_before == raw_snapshot_after

    train_df = pd.read_csv(manifests_dir / "train.csv", keep_default_na=False)
    val_df = pd.read_csv(manifests_dir / "val.csv", keep_default_na=False)
    test_df = pd.read_csv(manifests_dir / "test.csv", keep_default_na=False)
    master_disk_df = pd.read_csv(manifests_dir / "master.csv", keep_default_na=False)

    assert len(master_df) == len(master_disk_df)
    _assert_manifest_invariants(master_disk_df, train_df, val_df, test_df, project_root=tmp_path)

    # Verify overlapping DR+DME rows were logged and excluded from DR
    overlap_log = pd.read_csv(logs_dir / "dr_dme_overlap_excluded.csv")
    assert len(overlap_log) >= 2
    assert (overlap_log["assigned_label"] == "DME").all()

    overlap_manifest_row = master_disk_df[
        master_disk_df["original_image_id"] == "csv_overlap_001"
    ]
    assert len(overlap_manifest_row) == 1
    assert overlap_manifest_row.iloc[0]["label"] == "DME"

    # Verify dataset_summary.csv contains both summary sections matching master_df totals
    summary_df = pd.read_csv(logs_dir / "dataset_summary.csv")
    assert set(summary_df["summary_type"]) == {"class_by_split", "source_by_class"}
    class_summary = summary_df[summary_df["summary_type"] == "class_by_split"]
    assert int(class_summary["total"].sum()) == len(master_disk_df)
    source_summary = summary_df[summary_df["summary_type"] == "source_by_class"]
    assert int(source_summary["total"].sum()) == len(master_disk_df)


def test_real_manifests_if_populated() -> None:
    """Validate generated manifests in data/manifests/ whenever raw datasets are present."""
    if not config.MASTER_MANIFEST_PATH.exists():
        pytest.skip("data/manifests/master.csv does not exist yet (data/raw/ is empty).")

    master_df = pd.read_csv(config.MASTER_MANIFEST_PATH, keep_default_na=False)
    if master_df.empty:
        pytest.skip("data/manifests/master.csv is empty because data/raw/ contains no images yet.")

    train_df = pd.read_csv(config.TRAIN_MANIFEST_PATH, keep_default_na=False)
    val_df = pd.read_csv(config.VAL_MANIFEST_PATH, keep_default_na=False)
    test_df = pd.read_csv(config.TEST_MANIFEST_PATH, keep_default_na=False)

    _assert_manifest_invariants(
        master_df=master_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        project_root=config.PROJECT_ROOT,
    )
