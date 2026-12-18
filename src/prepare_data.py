"""Unify raw retinal datasets into leak-free, deduplicated CSV manifests.

Reads datasets from ``data/raw/`` without modifying or deleting any raw files,
enforces strict single-label separation between DR and DME, deduplicates images
using 64-bit perceptual hashing (pHash), and performs patient-grouped
stratified splitting (70% train / 15% val / 15% test).
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from src import config


logger = logging.getLogger("deepdiabetic.prepare_data")

_EYE_FILENAME_RE = re.compile(
    r"^(?P<pid>.+?)[_-](?P<eye>left|right|od|os|l|r)$",
    re.IGNORECASE,
)


@dataclass
class RawRecord:
    """Intermediate representation of a discovered raw fundus image."""

    original_image_id: str
    image_path: str
    label: str
    source_dataset: str
    patient_id: str
    eye: str
    has_dr_dme_overlap: bool = False
    overlap_reason: str = ""
    phash_hex: str = ""
    phash_int: int = 0


def setup_logging(log_path: Path) -> None:
    """Configure console and file logging."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def normalize_token(value: str) -> str:
    """Normalize a label or folder name for alias lookup."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
    return cleaned.strip("_")


def map_label(raw_label: str, source_dataset: str = "") -> Optional[str]:
    """Map a raw label or folder name to a canonical class in ``CLASS_NAMES``."""
    if not raw_label:
        return None

    dataset_overrides = config.SOURCE_DATASET_FOLDER_MAPPINGS.get(source_dataset, {})
    if raw_label in dataset_overrides:
        mapped = dataset_overrides[raw_label]
        return mapped if mapped in config.CLASS_NAMES else None

    norm = normalize_token(raw_label)
    if norm in dataset_overrides:
        mapped = dataset_overrides[norm]
        return mapped if mapped in config.CLASS_NAMES else None

    if norm in config.LABEL_ALIASES:
        mapped = config.LABEL_ALIASES[norm]
        return mapped if mapped in config.CLASS_NAMES else None

    for canonical in config.CLASS_NAMES:
        if normalize_token(canonical) == norm:
            return canonical
    return None


def normalize_eye(raw_eye: Optional[str]) -> str:
    """Normalize laterality strings to 'left', 'right', or ''."""
    if not raw_eye or pd.isna(raw_eye):
        return ""
    token = normalize_token(str(raw_eye))
    if token in {"l", "left", "os", "left_eye"}:
        return "left"
    if token in {"r", "right", "od", "right_eye"}:
        return "right"
    return ""


def infer_patient_and_eye_from_stem(stem: str) -> Tuple[str, str]:
    """Extract (patient_id, eye) when a filename ends in an explicit eye token."""
    match = _EYE_FILENAME_RE.match(stem)
    if not match:
        return "", ""
    pid = match.group("pid").strip()
    eye = normalize_eye(match.group("eye"))
    if not pid or not eye:
        return "", ""
    return pid, eye


def _is_truthy(value: object) -> bool:
    """Return True if a CSV indicator cell represents a positive finding."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer, float, np.floating)):
        return float(value) > 0
    text = str(value).strip().lower()
    if not text:
        return False
    if text in {"0", "false", "no", "none", "negative", "nan"}:
        return False
    if text in {"1", "true", "yes", "positive"}:
        return True
    try:
        return float(text) > 0
    except ValueError:
        return True


def _resolve_image_path(dataset_dir: Path, raw_ref: str) -> Optional[Path]:
    """Resolve an image reference from a CSV row inside ``dataset_dir``."""
    ref = str(raw_ref).strip()
    if not ref:
        return None

    direct = dataset_dir / ref
    if direct.is_file():
        return direct

    stem = Path(ref).stem
    for ext in config.SUPPORTED_IMAGE_EXTENSIONS:
        candidate = dataset_dir / f"{ref}{ext}"
        if candidate.is_file():
            return candidate
        candidate_stem = dataset_dir / f"{stem}{ext}"
        if candidate_stem.is_file():
            return candidate_stem

    # Fallback recursive search by filename or stem inside the dataset folder
    for path in dataset_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in config.SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if path.name == ref or path.stem == ref or path.stem == stem:
            return path
    return None


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    """Find the first matching column name using case-insensitive normalized names."""
    lookup = {normalize_token(col): col for col in columns}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    return None


def _discover_csv_records(
    dataset_dir: Path,
    source_dataset: str,
    project_root: Path,
) -> Tuple[List[RawRecord], List[Dict[str, str]]]:
    """Parse CSV metadata files inside a raw dataset directory."""
    records: List[RawRecord] = []
    overlap_logs: List[Dict[str, str]] = []

    csv_files = sorted(dataset_dir.rglob("*.csv"))
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        img_col = _pick_column(
            df.columns,
            ["image_id", "image", "image_name", "filename", "file_name", "id_code", "image_path"],
        )
        if img_col is None:
            continue

        pid_col = _pick_column(df.columns, ["patient_id", "patient", "subject_id", "pid"])
        eye_col = _pick_column(df.columns, ["eye", "laterality", "side"])
        label_col = _pick_column(df.columns, ["label", "diagnosis", "class", "dx"])
        dr_col = _pick_column(df.columns, ["dr", "retinopathy_grade", "dr_grade", "diabetic_retinopathy"])
        dme_col = _pick_column(df.columns, ["dme", "risk_of_macular_edema", "macular_edema", "dme_grade"])

        if label_col is None and dr_col is None and dme_col is None:
            continue

        for _, row in df.iterrows():
            raw_ref = str(row[img_col]).strip()
            resolved = _resolve_image_path(dataset_dir, raw_ref)
            if resolved is None:
                logger.warning("Skipping missing image '%s' referenced in %s", raw_ref, csv_path)
                continue

            dr_positive = _is_truthy(row[dr_col]) if dr_col else False
            dme_positive = _is_truthy(row[dme_col]) if dme_col else False

            raw_label_tokens: List[str] = []
            if label_col is not None and pd.notna(row[label_col]):
                raw_label_str = str(row[label_col]).strip()
                parts = [p.strip() for p in re.split(r"[,;|+]", raw_label_str) if p.strip()]
                raw_label_tokens.extend(parts)

            mapped_tokens = [
                mapped for tok in raw_label_tokens if (mapped := map_label(tok, source_dataset)) is not None
            ]
            if dr_positive and "DR" not in mapped_tokens:
                mapped_tokens.append("DR")
            if dme_positive and "DME" not in mapped_tokens:
                mapped_tokens.append("DME")

            has_overlap = False
            overlap_reason = ""
            canonical_label: Optional[str] = None

            if "DR" in mapped_tokens and "DME" in mapped_tokens:
                # Strictly exclude overlapping DR+DME samples from DR; retain as DME.
                has_overlap = True
                overlap_reason = "CSV annotation indicates both DR and DME; excluded from DR, kept as DME"
                canonical_label = "DME"
            elif mapped_tokens:
                canonical_label = mapped_tokens[0]
            elif dr_col is not None and not dr_positive and not dme_positive:
                canonical_label = "Normal"

            if canonical_label is None:
                continue

            patient_id = ""
            if pid_col is not None and pd.notna(row[pid_col]):
                patient_id = str(row[pid_col]).strip()
            eye = normalize_eye(row[eye_col]) if eye_col is not None else ""

            if not patient_id or not eye:
                inferred_pid, inferred_eye = infer_patient_and_eye_from_stem(resolved.stem)
                if not patient_id:
                    patient_id = inferred_pid
                if not eye:
                    eye = inferred_eye

            try:
                rel_path = resolved.relative_to(project_root).as_posix()
            except ValueError:
                rel_path = resolved.as_posix()

            if has_overlap:
                logger.warning(
                    "DR+DME overlap excluded from DR: source=%s image=%s (%s)",
                    source_dataset,
                    resolved.name,
                    overlap_reason,
                )
                overlap_logs.append(
                    {
                        "source_dataset": source_dataset,
                        "original_image_id": resolved.stem,
                        "image_path": rel_path,
                        "assigned_label": canonical_label,
                        "reason": overlap_reason,
                    }
                )

            records.append(
                RawRecord(
                    original_image_id=resolved.stem,
                    image_path=rel_path,
                    label=canonical_label,
                    source_dataset=source_dataset,
                    patient_id=patient_id,
                    eye=eye,
                    has_dr_dme_overlap=has_overlap,
                    overlap_reason=overlap_reason,
                )
            )

    return records, overlap_logs


def _infer_label_from_folder(image_path: Path, dataset_dir: Path, source_dataset: str) -> Optional[str]:
    """Walk parent directories inside ``dataset_dir`` to infer the canonical class label."""
    rel_parts = image_path.relative_to(dataset_dir).parts[:-1]
    for part in reversed(rel_parts):
        mapped = map_label(part, source_dataset)
        if mapped is not None:
            return mapped
    return None


def _discover_folder_records(
    dataset_dir: Path,
    source_dataset: str,
    project_root: Path,
    already_indexed_paths: set[str],
) -> List[RawRecord]:
    """Discover images arranged in class-named folders under ``dataset_dir``."""
    records: List[RawRecord] = []
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in config.SUPPORTED_IMAGE_EXTENSIONS:
            continue

        try:
            rel_path = path.relative_to(project_root).as_posix()
        except ValueError:
            rel_path = path.as_posix()

        if rel_path in already_indexed_paths:
            continue

        label = _infer_label_from_folder(path, dataset_dir, source_dataset)
        if label is None:
            continue

        patient_id, eye = infer_patient_and_eye_from_stem(path.stem)
        records.append(
            RawRecord(
                original_image_id=path.stem,
                image_path=rel_path,
                label=label,
                source_dataset=source_dataset,
                patient_id=patient_id,
                eye=eye,
            )
        )
    return records


def discover_raw_records(
    raw_dir: Path,
    project_root: Path,
) -> Tuple[List[RawRecord], List[Dict[str, str]]]:
    """Scan ``raw_dir`` (read-only) and return unified RawRecord entries."""
    if not raw_dir.exists():
        logger.warning("Raw data directory does not exist: %s", raw_dir)
        return [], []

    all_records: List[RawRecord] = []
    overlap_logs: List[Dict[str, str]] = []

    subdirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    for subdir in subdirs:
        # Support either data/raw/<source_dataset>/... or direct data/raw/<class_name>/...
        direct_class = map_label(subdir.name, subdir.name)
        if direct_class is not None and not any(subdir.rglob("*.csv")):
            source_dataset = "raw_root"
            for path in sorted(subdir.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in config.SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                try:
                    rel_path = path.relative_to(project_root).as_posix()
                except ValueError:
                    rel_path = path.as_posix()
                pid, eye = infer_patient_and_eye_from_stem(path.stem)
                all_records.append(
                    RawRecord(
                        original_image_id=path.stem,
                        image_path=rel_path,
                        label=direct_class,
                        source_dataset=source_dataset,
                        patient_id=pid,
                        eye=eye,
                    )
                )
            continue

        source_dataset = subdir.name
        csv_records, csv_overlaps = _discover_csv_records(subdir, source_dataset, project_root)
        all_records.extend(csv_records)
        overlap_logs.extend(csv_overlaps)

        indexed = {r.image_path for r in csv_records}
        folder_records = _discover_folder_records(subdir, source_dataset, project_root, indexed)
        all_records.extend(folder_records)

    return all_records, overlap_logs


def compute_phash_64(image_path: Path, hash_size: int = config.PHASH_SIZE) -> Tuple[str, int]:
    """Compute a 64-bit perceptual hash (hex string and integer) for an image."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        phash = imagehash.phash(rgb_img, hash_size=hash_size)
    hex_str = str(phash)
    return hex_str, int(hex_str, 16)


def resolve_path(path_str: str, project_root: Path) -> Path:
    """Resolve either an absolute path or a path relative to ``project_root``."""
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    return project_root / candidate


def deduplicate_and_resolve_dr_dme(
    records: List[RawRecord],
    project_root: Path,
    hamming_threshold: int = config.PHASH_HAMMING_THRESHOLD,
) -> Tuple[List[RawRecord], List[Dict[str, str]], int]:
    """Compute 64-bit pHashes, enforce DR/DME non-overlap across duplicates, and drop duplicates."""
    valid_records: List[RawRecord] = []
    for rec in records:
        abs_path = resolve_path(rec.image_path, project_root)
        try:
            ph_hex, ph_int = compute_phash_64(abs_path)
        except Exception as exc:
            logger.warning("Skipping unreadable image %s: %s", abs_path, exc)
            continue
        rec.phash_hex = ph_hex
        rec.phash_int = ph_int
        valid_records.append(rec)

    if not valid_records:
        return [], [], 0

    # Deterministic ordering: prefer DME over DR (for overlap handling), richer patient_id, then path
    valid_records.sort(
        key=lambda r: (
            0 if r.label == "DME" else (2 if r.label == "DR" else 1),
            0 if r.patient_id else 1,
            r.source_dataset,
            r.image_path,
        )
    )

    kept_records: List[RawRecord] = []
    kept_hashes: List[int] = []
    exact_seen: Dict[int, int] = {}
    overlap_logs: List[Dict[str, str]] = []
    dropped_duplicates = 0

    for rec in valid_records:
        matched_idx: Optional[int] = exact_seen.get(rec.phash_int)

        if matched_idx is None and hamming_threshold > 0 and kept_hashes:
            for idx, existing_hash in enumerate(kept_hashes):
                if (rec.phash_int ^ existing_hash).bit_count() <= hamming_threshold:
                    matched_idx = idx
                    break

        if matched_idx is None:
            exact_seen[rec.phash_int] = len(kept_records)
            kept_records.append(rec)
            kept_hashes.append(rec.phash_int)
            continue

        dropped_duplicates += 1
        kept = kept_records[matched_idx]

        # Flag DR/DME overlap when identical/near-identical images carry both DR and DME
        if {kept.label, rec.label} == {"DR", "DME"}:
            reason = (
                f"Near/exact duplicate pHash ({rec.phash_hex} vs {kept.phash_hex}) "
                f"labeled both DR and DME; excluded DR record {rec.image_path}"
            )
            logger.warning("DR+DME overlap excluded from DR: %s", reason)
            overlap_logs.append(
                {
                    "source_dataset": rec.source_dataset,
                    "original_image_id": rec.original_image_id,
                    "image_path": rec.image_path,
                    "assigned_label": kept.label,
                    "reason": reason,
                }
            )

    logger.info(
        "pHash deduplication complete: kept=%d, dropped_duplicates=%d (threshold<=%d bits)",
        len(kept_records),
        dropped_duplicates,
        hamming_threshold,
    )
    return kept_records, overlap_logs, dropped_duplicates


def stratified_group_split(
    records: List[RawRecord],
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
) -> Dict[str, str]:
    """Assign each record index/key to 'train', 'val', or 'test' without patient leakage."""
    if not records:
        return {}

    total_ratio = train_ratio + val_ratio + test_ratio
    ratios = {
        "train": train_ratio / total_ratio,
        "val": val_ratio / total_ratio,
        "test": test_ratio / total_ratio,
    }
    split_names = ("train", "val", "test")

    # Build patient-level groups so left/right eye pairs stay in the same split.
    groups: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        group_key = f"pid::{rec.patient_id}" if rec.patient_id else f"img::{idx}"
        groups.setdefault(group_key, []).append(idx)

    total_class_counts: Dict[str, int] = {}
    for rec in records:
        total_class_counts[rec.label] = total_class_counts.get(rec.label, 0) + 1

    # Order groups deterministically: shuffled, then prioritized by rarest class & largest group
    rng = np.random.default_rng(seed)
    group_items = list(groups.items())
    perm = rng.permutation(len(group_items))
    shuffled_groups = [group_items[i] for i in perm]

    def _group_priority(item: Tuple[str, List[int]]) -> Tuple[int, int]:
        _, idxs = item
        min_class_freq = min(total_class_counts[records[i].label] for i in idxs)
        return (min_class_freq, -len(idxs))

    shuffled_groups.sort(key=_group_priority)

    split_class_counts: Dict[str, Dict[str, int]] = {s: {} for s in split_names}
    split_totals: Dict[str, int] = {s: 0 for s in split_names}
    assignments: Dict[int, str] = {}

    total_images = len(records)

    for _, member_indices in shuffled_groups:
        group_class_counts: Dict[str, int] = {}
        for idx in member_indices:
            lbl = records[idx].label
            group_class_counts[lbl] = group_class_counts.get(lbl, 0) + 1

        # First guarantee every class appears in every split when enough groups exist
        best_split = None
        best_score = float("-inf")

        for split_name in split_names:
            target_ratio = ratios[split_name]
            missing_coverage_bonus = sum(
                1000.0
                for lbl in group_class_counts
                if split_class_counts[split_name].get(lbl, 0) == 0 and total_class_counts[lbl] >= 3
            )

            class_deficit_score = 0.0
            for lbl, cnt in group_class_counts.items():
                target_cls = total_class_counts[lbl] * target_ratio
                current_cls = split_class_counts[split_name].get(lbl, 0)
                deficit = (target_cls - current_cls) / max(target_cls, 1e-6)
                class_deficit_score += deficit * cnt

            global_target = total_images * target_ratio
            global_deficit = (global_target - split_totals[split_name]) / max(global_target, 1e-6)

            score = missing_coverage_bonus + class_deficit_score + 0.1 * global_deficit
            if score > best_score:
                best_score = score
                best_split = split_name

        assert best_split is not None
        for idx in member_indices:
            assignments[idx] = best_split
            lbl = records[idx].label
            split_class_counts[best_split][lbl] = split_class_counts[best_split].get(lbl, 0) + 1
            split_totals[best_split] += 1

    return {str(idx): split for idx, split in assignments.items()}


def build_manifest_dataframe(records: List[RawRecord], split_map: Dict[str, str]) -> pd.DataFrame:
    """Construct the master manifest DataFrame with the exact required columns."""
    if not records:
        return pd.DataFrame(columns=config.MANIFEST_COLUMNS)

    # Sort deterministically before assigning sequential image_id values
    indexed_records = [
        (idx, rec, split_map[str(idx)])
        for idx, rec in enumerate(records)
    ]
    split_order = {"train": 0, "val": 1, "test": 2}
    indexed_records.sort(
        key=lambda item: (
            split_order.get(item[2], 9),
            item[1].label,
            item[1].source_dataset,
            item[1].image_path,
        )
    )

    rows = []
    for seq_id, (_, rec, split_name) in enumerate(indexed_records, start=1):
        rows.append(
            {
                "image_id": f"dd_{seq_id:06d}",
                "original_image_id": rec.original_image_id,
                "image_path": rec.image_path,
                "label": rec.label,
                "source_dataset": rec.source_dataset,
                "patient_id": rec.patient_id,
                "eye": rec.eye,
                "split": split_name,
            }
        )

    df = pd.DataFrame(rows, columns=config.MANIFEST_COLUMNS)
    return df


def build_dataset_summary(master_df: pd.DataFrame) -> pd.DataFrame:
    """Create a class-by-split and source-by-class count summary table."""
    summary_cols = [
        "summary_type",
        "name",
        "train",
        "val",
        "test",
        *config.CLASS_NAMES,
        "total",
    ]
    if master_df.empty:
        return pd.DataFrame(columns=summary_cols)

    rows: List[Dict[str, object]] = []

    # 1. Class-by-split counts
    for cls in config.CLASS_NAMES:
        cls_df = master_df[master_df["label"] == cls]
        train_cnt = int((cls_df["split"] == "train").sum())
        val_cnt = int((cls_df["split"] == "val").sum())
        test_cnt = int((cls_df["split"] == "test").sum())
        total_cnt = len(cls_df)
        row: Dict[str, object] = {
            "summary_type": "class_by_split",
            "name": cls,
            "train": train_cnt,
            "val": val_cnt,
            "test": test_cnt,
            "total": total_cnt,
        }
        for c_name in config.CLASS_NAMES:
            row[c_name] = total_cnt if c_name == cls else 0
        rows.append(row)

    # 2. Source-by-class counts
    for source_name in sorted(master_df["source_dataset"].unique()):
        src_df = master_df[master_df["source_dataset"] == source_name]
        row = {
            "summary_type": "source_by_class",
            "name": source_name,
            "train": int((src_df["split"] == "train").sum()),
            "val": int((src_df["split"] == "val").sum()),
            "test": int((src_df["split"] == "test").sum()),
            "total": len(src_df),
        }
        for c_name in config.CLASS_NAMES:
            row[c_name] = int((src_df["label"] == c_name).sum())
        rows.append(row)

    return pd.DataFrame(rows, columns=summary_cols)


def run_pipeline(
    raw_dir: Path = config.RAW_DATA_DIR,
    manifests_dir: Path = config.MANIFESTS_DIR,
    logs_dir: Path = config.LOGS_DIR,
    project_root: Path = config.PROJECT_ROOT,
    seed: int = config.SEED,
    hamming_threshold: int = config.PHASH_HAMMING_THRESHOLD,
) -> pd.DataFrame:
    """Execute the end-to-end read-only manifest generation pipeline."""
    manifests_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(logs_dir / "prepare_data.log")

    logger.info("Scanning raw datasets in %s (read-only)", raw_dir)
    raw_records, csv_overlaps = discover_raw_records(raw_dir, project_root)
    logger.info("Discovered %d candidate images", len(raw_records))

    dedup_records, phash_overlaps, dropped_dups = deduplicate_and_resolve_dr_dme(
        raw_records,
        project_root=project_root,
        hamming_threshold=hamming_threshold,
    )

    all_overlaps = csv_overlaps + phash_overlaps
    overlap_log_path = logs_dir / "dr_dme_overlap_excluded.csv"
    overlap_cols = ["source_dataset", "original_image_id", "image_path", "assigned_label", "reason"]
    pd.DataFrame(all_overlaps, columns=overlap_cols).to_csv(overlap_log_path, index=False)
    logger.info(
        "DR+DME overlap exclusions logged: %d (%s)",
        len(all_overlaps),
        overlap_log_path,
    )

    split_map = stratified_group_split(
        dedup_records,
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
        seed=seed,
    )

    master_df = build_manifest_dataframe(dedup_records, split_map)

    master_path = manifests_dir / "master.csv"
    train_path = manifests_dir / "train.csv"
    val_path = manifests_dir / "val.csv"
    test_path = manifests_dir / "test.csv"

    master_df.to_csv(master_path, index=False)
    master_df[master_df["split"] == "train"].to_csv(train_path, index=False)
    master_df[master_df["split"] == "val"].to_csv(val_path, index=False)
    master_df[master_df["split"] == "test"].to_csv(test_path, index=False)

    summary_df = build_dataset_summary(master_df)
    summary_path = logs_dir / "dataset_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    logger.info(
        "Saved manifests (total=%d, train=%d, val=%d, test=%d, dropped_dups=%d) to %s",
        len(master_df),
        int((master_df["split"] == "train").sum()) if not master_df.empty else 0,
        int((master_df["split"] == "val").sum()) if not master_df.empty else 0,
        int((master_df["split"] == "test").sum()) if not master_df.empty else 0,
        dropped_dups,
        manifests_dir,
    )
    logger.info("Saved dataset summary to %s", summary_path)

    return master_df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for manifest preparation."""
    parser = argparse.ArgumentParser(description="Build leak-free DeepDiabetic CSV manifests.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DATA_DIR)
    parser.add_argument("--manifests-dir", type=Path, default=config.MANIFESTS_DIR)
    parser.add_argument("--logs-dir", type=Path, default=config.LOGS_DIR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--phash-threshold", type=int, default=config.PHASH_HAMMING_THRESHOLD)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    run_pipeline(
        raw_dir=args.raw_dir,
        manifests_dir=args.manifests_dir,
        logs_dir=args.logs_dir,
        seed=args.seed,
        hamming_threshold=args.phash_threshold,
    )


if __name__ == "__main__":
    main()
